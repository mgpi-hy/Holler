use std::fmt;
use std::path::Path;
use std::time::Duration;

use reqwest::Client;
use tracing::info;

use crate::digest::sha256_bytes;
use crate::types::{CreateFineTuneRequest, FileUploadResponse, FineTuneJob, ListFineTunesResponse};

#[derive(Debug)]
pub enum LoraError {
    Http(reqwest::Error),
    Api {
        status: u16,
        message: String,
    },
    Io(std::io::Error),
    Json(serde_json::Error),
    DigestMismatch {
        expected: String,
        actual: String,
    },
    FileProcessing {
        file_id: String,
        status: String,
        diagnostic: String,
    },
    Timeout(String),
}

impl fmt::Display for LoraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // reqwest errors can contain signed URLs. Do not render the source here.
            Self::Http(_) => write!(f, "HTTP request failed (details redacted)"),
            Self::Api { status, message } => write!(f, "API error {status}: {message}"),
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::Json(error) => write!(f, "JSON error: {error}"),
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "dataset file digest changed before upload: expected {expected}, got {actual}"
            ),
            Self::FileProcessing {
                file_id,
                status,
                diagnostic,
            } => write!(
                f,
                "file {file_id} preprocessing ended as {status}: {diagnostic}"
            ),
            Self::Timeout(message) => write!(f, "timeout: {message}"),
        }
    }
}

impl std::error::Error for LoraError {}

impl From<reqwest::Error> for LoraError {
    fn from(value: reqwest::Error) -> Self {
        Self::Http(value)
    }
}

impl From<std::io::Error> for LoraError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for LoraError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

pub struct LoraClient {
    http: Client,
    redirect_http: Client,
    api_key: String,
    base_url: String,
}

impl LoraClient {
    pub fn new(api_key: String) -> Self {
        let client = || {
            Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(600))
                .build()
                .expect("valid HTTP client configuration")
        };
        Self {
            http: client(),
            redirect_http: Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(600))
                .build()
                .expect("valid redirect HTTP client configuration"),
            api_key,
            base_url: "https://api.together.xyz".to_string(),
        }
    }

    /// Override the base URL. Intended for the hermetic provider-contract tests.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    fn auth_header(&self) -> String {
        format!("Bearer {}", self.api_key)
    }

    fn api_error(&self, status: u16, body: &str) -> LoraError {
        LoraError::Api {
            status,
            message: redact_sensitive(body, &self.api_key),
        }
    }

    async fn check_response(
        &self,
        response: reqwest::Response,
    ) -> Result<reqwest::Response, LoraError> {
        let status = response.status().as_u16();
        if status >= 400 {
            let body = response.text().await.unwrap_or_default();
            return Err(self.api_error(status, &body));
        }
        Ok(response)
    }

    /// Upload a JSONL file using Together's redirect/S3/preprocess contract.
    /// The content hash is rechecked immediately before the first network call.
    pub async fn upload_file(
        &self,
        path: &Path,
        expected_sha256: &str,
    ) -> Result<FileUploadResponse, LoraError> {
        let bytes = tokio::fs::read(path).await?;
        let actual_sha256 = sha256_bytes(&bytes);
        if actual_sha256 != expected_sha256 {
            return Err(LoraError::DigestMismatch {
                expected: expected_sha256.to_string(),
                actual: actual_sha256,
            });
        }
        let filename = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("training.jsonl")
            .to_string();
        let byte_len = bytes.len() as u64;
        let url = format!("{}/v1/files", self.base_url);
        info!(%url, path = %path.display(), "requesting Together upload URL");

        let form = reqwest::multipart::Form::new()
            .text("purpose", "fine-tune")
            .text("file_name", filename.clone())
            .text("file_type", "jsonl")
            .text("checksum", expected_sha256.to_string());
        let response = self
            .redirect_http
            .post(&url)
            .header("Authorization", self.auth_header())
            .multipart(form)
            .send()
            .await?;
        let status = response.status().as_u16();

        // Together content-deduplicates uploads. Reuse the returned file rather
        // than treating an existing provider file as a new training submission.
        if status == 409 {
            let body = response.text().await.unwrap_or_default();
            let file_id = serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|value| value.get("file_id")?.as_str().map(ToOwned::to_owned))
                .ok_or_else(|| self.api_error(status, &body))?;
            return self.get_file(&file_id).await;
        }
        if !response.status().is_redirection() {
            let body = response.text().await.unwrap_or_default();
            return Err(self.api_error(status, &body));
        }

        let signed_url = response
            .headers()
            .get("location")
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| self.api_error(status, "missing Location header"))?
            .to_string();
        let file_id = response
            .headers()
            .get("x-together-file-id")
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| self.api_error(status, "missing X-Together-File-Id header"))?
            .to_string();

        // Signed object-store URLs must never receive Together credentials.
        let object_response = self.http.put(&signed_url).body(bytes).send().await?;
        let object_status = object_response.status().as_u16();
        if object_status >= 400 {
            let body = object_response.text().await.unwrap_or_default();
            return Err(self.api_error(object_status, &body));
        }

        let preprocess_url = format!("{}/v1/files/{file_id}/preprocess", self.base_url);
        let preprocess_response = self
            .http
            .post(preprocess_url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;
        let preprocess_response = self.check_response(preprocess_response).await?;
        let body = preprocess_response.text().await?;
        let mut metadata = if body.trim().is_empty() {
            FileUploadResponse {
                id: file_id.clone(),
                bytes: byte_len,
                filename: filename.clone(),
                processed: false,
                processing_status: Some("PENDING".to_string()),
                validation_report: None,
            }
        } else {
            serde_json::from_str::<FileUploadResponse>(&body)?
        };
        if metadata.id.is_empty() {
            metadata.id = file_id;
        }
        if metadata.bytes == 0 {
            metadata.bytes = byte_len;
        }
        if metadata.filename.is_empty() {
            metadata.filename = filename;
        }
        Ok(metadata)
    }

    pub async fn get_file(&self, file_id: &str) -> Result<FileUploadResponse, LoraError> {
        let url = format!("{}/v1/files/{file_id}", self.base_url);
        let response = self
            .http
            .get(url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;
        let response = self.check_response(response).await?;
        Ok(response.json().await?)
    }

    pub async fn poll_file_until_ready(
        &self,
        file_id: &str,
        poll_interval: Duration,
        max_attempts: u32,
    ) -> Result<FileUploadResponse, LoraError> {
        for attempt in 0..max_attempts {
            let file = self.get_file(file_id).await?;
            if file.is_ready() {
                return Ok(file);
            }
            if file.is_terminal_failure() {
                return Err(LoraError::FileProcessing {
                    file_id: file_id.to_string(),
                    status: file
                        .processing_status
                        .clone()
                        .unwrap_or_else(|| "FAILED".to_string()),
                    diagnostic: redact_sensitive(
                        file.diagnostic()
                            .unwrap_or("provider supplied no diagnostic"),
                        &self.api_key,
                    ),
                });
            }
            if attempt + 1 < max_attempts {
                tokio::time::sleep(poll_interval).await;
            }
        }
        Err(LoraError::Timeout(format!(
            "file {file_id} did not finish preprocessing after {max_attempts} attempts"
        )))
    }

    pub async fn create_fine_tune(
        &self,
        request: &CreateFineTuneRequest,
    ) -> Result<FineTuneJob, LoraError> {
        let url = format!("{}/v1/fine-tunes", self.base_url);
        info!(%url, model = %request.model, "creating fine-tune job");
        let response = self
            .http
            .post(url)
            .header("Authorization", self.auth_header())
            .json(request)
            .send()
            .await?;
        let response = self.check_response(response).await?;
        let mut job: FineTuneJob = response.json().await?;
        self.redact_job(&mut job);
        Ok(job)
    }

    pub async fn get_status(&self, job_id: &str) -> Result<FineTuneJob, LoraError> {
        let url = format!("{}/v1/fine-tunes/{job_id}", self.base_url);
        let response = self
            .http
            .get(url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;
        let response = self.check_response(response).await?;
        let mut job: FineTuneJob = response.json().await?;
        self.redact_job(&mut job);
        Ok(job)
    }

    pub async fn list_jobs(&self) -> Result<Vec<FineTuneJob>, LoraError> {
        let url = format!("{}/v1/fine-tunes", self.base_url);
        let response = self
            .http
            .get(url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;
        let response = self.check_response(response).await?;
        let mut list: ListFineTunesResponse = response.json().await?;
        for job in &mut list.data {
            self.redact_job(job);
        }
        Ok(list.data)
    }

    pub async fn cancel(&self, job_id: &str) -> Result<FineTuneJob, LoraError> {
        let url = format!("{}/v1/fine-tunes/{job_id}/cancel", self.base_url);
        let response = self
            .http
            .post(url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;
        let response = self.check_response(response).await?;
        let mut job: FineTuneJob = response.json().await?;
        self.redact_job(&mut job);
        Ok(job)
    }

    pub async fn poll_until_done(
        &self,
        job_id: &str,
        poll_interval_secs: u64,
        max_attempts: Option<u32>,
    ) -> Result<FineTuneJob, LoraError> {
        let limit = max_attempts.unwrap_or(360);
        for attempt in 0..limit {
            let job = self.get_status(job_id).await?;
            if job.is_terminal() {
                return Ok(job);
            }
            if attempt + 1 < limit {
                tokio::time::sleep(Duration::from_secs(poll_interval_secs)).await;
            }
        }
        Err(LoraError::Timeout(format!(
            "job {job_id} did not reach a terminal state after {limit} attempts"
        )))
    }

    fn redact_job(&self, job: &mut FineTuneJob) {
        for event in &mut job.events {
            if let Some(message) = event.as_str() {
                *event = serde_json::Value::String(redact_sensitive(message, &self.api_key));
            } else if let Some(message) = event.get_mut("message")
                && let Some(raw) = message.as_str()
            {
                *message = serde_json::Value::String(redact_sensitive(raw, &self.api_key));
            }
        }
    }
}

fn redact_sensitive(input: &str, api_key: &str) -> String {
    let mut redacted = if api_key.is_empty() {
        input.to_string()
    } else {
        input.replace(api_key, "[REDACTED]")
    };
    while let Some(start) = redacted.find("Bearer ") {
        let token_start = start + "Bearer ".len();
        let token_len = redacted[token_start..]
            .find(|character: char| character.is_whitespace() || matches!(character, '\"' | '\''))
            .unwrap_or(redacted.len() - token_start);
        redacted.replace_range(token_start..token_start + token_len, "[REDACTED]");
        if token_len == "[REDACTED]".len() {
            break;
        }
    }
    const LIMIT: usize = 1024;
    if redacted.len() > LIMIT {
        redacted.truncate(LIMIT);
        redacted.push_str("…[truncated]");
    }
    redacted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_error_display_does_not_expose_credentials() {
        let client = LoraClient::new("secret-token".to_string());
        let error = client.api_error(401, "Bearer secret-token is invalid");
        let rendered = error.to_string();
        assert!(!rendered.contains("secret-token"));
        assert!(rendered.contains("[REDACTED]"));
    }
}
