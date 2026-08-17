use std::fmt;
use std::path::Path;

use reqwest::Client;
use tracing::info;

use crate::types::{CreateFineTuneRequest, FileUploadResponse, FineTuneJob, ListFineTunesResponse};

// --- Error ---

#[derive(Debug)]
pub enum LoraError {
    Http(reqwest::Error),
    Api { status: u16, body: String },
    Io(std::io::Error),
    Json(serde_json::Error),
    Timeout(String),
}

impl fmt::Display for LoraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(e) => write!(f, "HTTP error: {}", e),
            Self::Api { status, body } => write!(f, "API error {}: {}", status, body),
            Self::Io(e) => write!(f, "I/O error: {}", e),
            Self::Json(e) => write!(f, "JSON error: {}", e),
            Self::Timeout(msg) => write!(f, "Timeout: {}", msg),
        }
    }
}

impl std::error::Error for LoraError {}

impl From<reqwest::Error> for LoraError {
    fn from(e: reqwest::Error) -> Self {
        Self::Http(e)
    }
}

impl From<std::io::Error> for LoraError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for LoraError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

// --- Client ---

pub struct LoraClient {
    http: Client,
    api_key: String,
    base_url: String,
}

impl LoraClient {
    pub fn new(api_key: String) -> Self {
        Self {
            http: Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .timeout(std::time::Duration::from_secs(600))
                .build()
                .expect("valid HTTP client configuration"),
            api_key,
            base_url: "https://api.together.xyz".to_string(),
        }
    }

    /// Override the base URL (useful for testing).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    fn auth_header(&self) -> String {
        format!("Bearer {}", self.api_key)
    }

    async fn check_response(
        &self,
        resp: reqwest::Response,
    ) -> Result<reqwest::Response, LoraError> {
        let status = resp.status().as_u16();
        if status >= 400 {
            let body = resp.text().await.unwrap_or_default();
            return Err(LoraError::Api { status, body });
        }
        Ok(resp)
    }

    /// Upload a JSONL training file to Together AI.
    ///
    /// Three-step flow (new Together AI API):
    ///   1. POST /v1/files with JSON {purpose, file_name, file_type} → 302 with S3 URL
    ///   2. PUT file bytes to signed S3 URL
    ///   3. POST /v1/files/{file_id}/preprocess to finalize
    ///
    /// Returns the file ID assigned by the API.
    pub async fn upload_file(&self, path: &Path) -> Result<FileUploadResponse, LoraError> {
        let bytes = tokio::fs::read(path).await?;
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("training.jsonl")
            .to_string();
        let byte_len = bytes.len() as u64;

        // Step 1: Request signed upload URL (disable auto-redirect to capture Location)
        let url = format!("{}/v1/files", self.base_url);
        info!(%url, path = %path.display(), "requesting upload URL");

        let no_redirect = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(std::time::Duration::from_secs(600))
            .build()?;

        let body = serde_json::json!({
            "purpose": "fine-tune",
            "file_name": filename,
            "file_type": "jsonl",
        });

        let resp = no_redirect
            .post(&url)
            .header("Authorization", self.auth_header())
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await?;

        let status = resp.status().as_u16();
        if status != 302 && status >= 400 {
            let body = resp.text().await.unwrap_or_default();
            return Err(LoraError::Api { status, body });
        }

        let signed_url = resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| LoraError::Api {
                status,
                body: "Missing Location header in upload URL response".to_string(),
            })?
            .to_string();

        let file_id = resp
            .headers()
            .get("x-together-file-id")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| LoraError::Api {
                status,
                body: "Missing X-Together-File-Id header in upload URL response".to_string(),
            })?
            .to_string();

        info!(%file_id, "got signed URL, uploading to S3");

        // Step 2: PUT file bytes to signed S3 URL (no auth header — would clash with S3 signature)
        let s3_resp = self.http.put(&signed_url).body(bytes).send().await?;

        let s3_status = s3_resp.status().as_u16();
        if s3_status >= 400 {
            let body = s3_resp.text().await.unwrap_or_default();
            return Err(LoraError::Api {
                status: s3_status,
                body,
            });
        }

        info!(%file_id, "S3 upload complete, finalizing");

        // Step 3: POST /v1/files/{file_id}/preprocess to finalize
        let preprocess_url = format!("{}/v1/files/{}/preprocess", self.base_url, file_id);
        let preprocess_resp = self
            .http
            .post(&preprocess_url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;

        let preprocess_resp = self.check_response(preprocess_resp).await?;
        let _ = preprocess_resp.text().await?;

        info!(%file_id, bytes = byte_len, "file uploaded and finalized");

        Ok(FileUploadResponse {
            id: file_id,
            bytes: byte_len,
            filename,
        })
    }

    /// Submit a LoRA fine-tuning job.
    pub async fn create_fine_tune(
        &self,
        request: CreateFineTuneRequest,
    ) -> Result<FineTuneJob, LoraError> {
        let url = format!("{}/v1/fine-tunes", self.base_url);
        info!(%url, model = %request.model, "creating fine-tune job");

        let resp = self
            .http
            .post(&url)
            .header("Authorization", self.auth_header())
            .json(&request)
            .send()
            .await?;

        let resp = self.check_response(resp).await?;
        let job: FineTuneJob = resp.json().await?;
        info!(job_id = %job.id, status = %job.status, "fine-tune job created");
        Ok(job)
    }

    /// Get current status of a fine-tune job.
    pub async fn get_status(&self, job_id: &str) -> Result<FineTuneJob, LoraError> {
        let url = format!("{}/v1/fine-tunes/{}", self.base_url, job_id);

        let resp = self
            .http
            .get(&url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;

        let resp = self.check_response(resp).await?;
        let job: FineTuneJob = resp.json().await?;
        Ok(job)
    }

    /// List all fine-tune jobs on the account.
    pub async fn list_jobs(&self) -> Result<Vec<FineTuneJob>, LoraError> {
        let url = format!("{}/v1/fine-tunes", self.base_url);

        let resp = self
            .http
            .get(&url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;

        let resp = self.check_response(resp).await?;
        let list: ListFineTunesResponse = resp.json().await?;
        Ok(list.data)
    }

    /// Cancel a running fine-tune job.
    pub async fn cancel(&self, job_id: &str) -> Result<FineTuneJob, LoraError> {
        let url = format!("{}/v1/fine-tunes/{}/cancel", self.base_url, job_id);
        info!(job_id, "cancelling fine-tune job");

        let resp = self
            .http
            .post(&url)
            .header("Authorization", self.auth_header())
            .send()
            .await?;

        let resp = self.check_response(resp).await?;
        let job: FineTuneJob = resp.json().await?;
        info!(job_id, status = %job.status, "cancel response received");
        Ok(job)
    }

    /// Poll job status until it reaches a terminal state (completed, failed, cancelled).
    /// Defaults to 360 max attempts (~6 hours at 60s intervals).
    pub async fn poll_until_done(
        &self,
        job_id: &str,
        poll_interval_secs: u64,
        max_attempts: Option<u32>,
    ) -> Result<FineTuneJob, LoraError> {
        let limit = max_attempts.unwrap_or(360);
        for attempt in 0..limit {
            let job = self.get_status(job_id).await?;
            info!(job_id, status = %job.status, attempt = attempt + 1, max = limit, "polling fine-tune job");
            if job.is_terminal() {
                return Ok(job);
            }
            tokio::time::sleep(std::time::Duration::from_secs(poll_interval_secs)).await;
        }
        Err(LoraError::Timeout(format!(
            "job {} did not reach terminal state after {} attempts",
            job_id, limit
        )))
    }
}
