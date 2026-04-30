//! Claude rewriting clients: CLI (Max billing) and API (direct).

use std::fmt;
use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::warn;

// --- Wire types ---

#[derive(Serialize)]
struct Request {
    model: String,
    max_tokens: u32,
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

#[derive(Serialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct Response {
    content: Vec<ContentBlock>,
}

#[derive(Deserialize)]
struct ContentBlock {
    text: Option<String>,
}

// --- Error ---

#[derive(Debug)]
pub enum SynthError {
    Http(reqwest::Error),
    Api { status: u16, body: String },
    Io(std::io::Error),
    Json(serde_json::Error),
    Ron(String),
    EmptyResponse,
}

impl fmt::Display for SynthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(e) => write!(f, "HTTP error: {e}"),
            Self::Api { status, body } => write!(f, "API error {status}: {body}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON error: {e}"),
            Self::Ron(e) => write!(f, "RON error: {e}"),
            Self::EmptyResponse => write!(f, "Empty response from Claude"),
        }
    }
}

impl std::error::Error for SynthError {}

impl From<reqwest::Error> for SynthError {
    fn from(e: reqwest::Error) -> Self {
        Self::Http(e)
    }
}

impl From<std::io::Error> for SynthError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for SynthError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

// --- Client ---

pub struct RewriteClient {
    http: Client,
    api_key: String,
    model: String,
    base_url: String,
    max_retries: u32,
    style_context: Option<String>,
}

impl RewriteClient {
    pub fn new(api_key: String) -> Self {
        Self {
            http: Client::new(),
            api_key,
            model: "claude-sonnet-4-20250514".to_string(),
            base_url: "https://api.anthropic.com".to_string(),
            max_retries: 3,
            style_context: None,
        }
    }

    pub fn with_model(mut self, model: &str) -> Self {
        self.model = model.to_string();
        self
    }

    pub fn with_base_url(mut self, url: &str) -> Self {
        self.base_url = url.to_string();
        self
    }

    pub fn with_style_context(mut self, ctx: &str) -> Self {
        self.style_context = Some(ctx.to_string());
        self
    }

    /// Rewrite a paragraph as ambitious literary fiction.
    /// The literary rewrite becomes the training input; the original corpus text
    /// is the target output. This matches the distribution at inference time,
    /// where LoRAs receive Opus literary drafts.
    pub async fn rewrite_paragraph(
        &self,
        paragraph: &str,
        preceding: Option<&str>,
        following: Option<&str>,
    ) -> Result<String, SynthError> {
        let mut prompt = String::new();
        if let Some(ref ctx) = self.style_context {
            prompt.push_str(ctx);
            prompt.push('\n');
        }
        if let Some(pre) = preceding {
            prompt.push_str("Here is the preceding paragraph for context:\n");
            prompt.push_str(pre);
            prompt.push_str("\n\n");
        }
        prompt.push_str(
            "Rewrite the following paragraph as literary fiction at its most ambitious, \
             within the stylometric targets above. Deploy complex sentence architecture, \
             rich sensory detail, interior consciousness, and atmospheric layering, but \
             keep the measurable distribution (sentence length, punctuation density, \
             subordination, lexical density) inside the given ranges for this register. \
             Write as if drafting a novel, not explaining or paraphrasing. Keep the same \
             meaning and rough length. Output only the rewritten paragraph, nothing else.\n\n",
        );
        prompt.push_str(paragraph);
        if let Some(fol) = following {
            prompt.push_str("\n\nHere is the following paragraph for context:\n");
            prompt.push_str(fol);
        }

        let request = Request {
            model: self.model.clone(),
            max_tokens: 2048,
            messages: vec![Message {
                role: "user".to_string(),
                content: prompt,
            }],
            temperature: Some(0.7),
        };

        self.call_with_retry(&request).await
    }

    async fn call_with_retry(&self, request: &Request) -> Result<String, SynthError> {
        let mut last_error = None;

        for attempt in 0..=self.max_retries {
            match self.call_once(request).await {
                Ok(text) => return Ok(text),
                Err(e) => {
                    let retriable = matches!(
                        &e,
                        SynthError::Http(_)
                            | SynthError::Api {
                                status: 429 | 500 | 502 | 503,
                                ..
                            }
                    );

                    if !retriable || attempt == self.max_retries {
                        return Err(e);
                    }

                    let delay_ms = 1000 * 2u64.pow(attempt);
                    warn!(attempt = attempt + 1, delay_ms, error = %e, "retrying");
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    last_error = Some(e);
                }
            }
        }

        Err(last_error.unwrap_or(SynthError::EmptyResponse))
    }

    async fn call_once(&self, request: &Request) -> Result<String, SynthError> {
        let url = format!("{}/v1/messages", self.base_url);

        let response = self
            .http
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(request)
            .send()
            .await?;

        let status = response.status().as_u16();
        if status >= 400 {
            let body = response.text().await.unwrap_or_default();
            return Err(SynthError::Api { status, body });
        }

        let resp: Response = response.json().await?;
        let text = resp
            .content
            .iter()
            .filter_map(|b| b.text.as_deref())
            .collect::<Vec<_>>()
            .join("");

        if text.is_empty() {
            return Err(SynthError::EmptyResponse);
        }

        Ok(text)
    }
}

// --- CLI Client (Max billing) ---

/// Rewrites paragraphs via the `claude` CLI, using Max subscription billing.
/// This avoids API key costs entirely.
pub struct CliRewriteClient {
    claude_cmd: String,
    model: Option<String>,
    effort: Option<String>,
    max_retries: u32,
    style_context: Option<String>,
}

impl CliRewriteClient {
    pub fn new() -> Self {
        // On Windows, npm installs a .cmd shim; tokio::process::Command
        // can't execute bare shell scripts, so use claude.cmd.
        let cmd = if cfg!(windows) {
            "claude.cmd".to_string()
        } else {
            "claude".to_string()
        };
        Self {
            claude_cmd: cmd,
            model: None,
            effort: None,
            max_retries: 3,
            style_context: None,
        }
    }

    pub fn with_command(mut self, cmd: &str) -> Self {
        self.claude_cmd = cmd.to_string();
        self
    }

    pub fn with_model(mut self, model: &str) -> Self {
        self.model = Some(model.to_string());
        self
    }

    pub fn with_effort(mut self, effort: &str) -> Self {
        self.effort = Some(effort.to_string());
        self
    }

    pub fn with_style_context(mut self, ctx: &str) -> Self {
        self.style_context = Some(ctx.to_string());
        self
    }

    /// Rewrite a paragraph as ambitious literary fiction via Claude CLI.
    pub async fn rewrite_paragraph(
        &self,
        paragraph: &str,
        preceding: Option<&str>,
        following: Option<&str>,
    ) -> Result<String, SynthError> {
        let mut prompt = String::new();
        if let Some(ref ctx) = self.style_context {
            prompt.push_str(ctx);
            prompt.push('\n');
        }
        if let Some(pre) = preceding {
            prompt.push_str("Here is the preceding paragraph for context:\n");
            prompt.push_str(pre);
            prompt.push_str("\n\n");
        }
        prompt.push_str(
            "Rewrite the following paragraph as literary fiction at its most ambitious, \
             within the stylometric targets above. Deploy complex sentence architecture, \
             rich sensory detail, interior consciousness, and atmospheric layering, but \
             keep the measurable distribution (sentence length, punctuation density, \
             subordination, lexical density) inside the given ranges for this register. \
             Write as if drafting a novel, not explaining or paraphrasing. Keep the same \
             meaning and rough length. Output only the rewritten paragraph, nothing else.\n\n",
        );
        prompt.push_str(paragraph);
        if let Some(fol) = following {
            prompt.push_str("\n\nHere is the following paragraph for context:\n");
            prompt.push_str(fol);
        }

        let mut last_error = None;

        for attempt in 0..=self.max_retries {
            match self.call_cli(&prompt).await {
                Ok(text) => return Ok(text),
                Err(e) => {
                    if attempt == self.max_retries {
                        return Err(e);
                    }
                    let delay_ms = 1000 * 2u64.pow(attempt);
                    warn!(attempt = attempt + 1, delay_ms, error = %e, "retrying CLI call");
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    last_error = Some(e);
                }
            }
        }

        Err(last_error.unwrap_or(SynthError::EmptyResponse))
    }

    async fn call_cli(&self, prompt: &str) -> Result<String, SynthError> {
        // Pass prompt via stdin to avoid OS argument length limits on large paragraphs.
        // Remove ANTHROPIC_API_KEY so the CLI uses Max billing, not the API.
        // Set it to empty rather than removing it, to avoid stripping PATH on Windows.
        let mut args: Vec<String> = vec!["-p".into(), "--output-format".into(), "text".into()];
        if let Some(ref model) = self.model {
            args.push("--model".into());
            args.push(model.clone());
        }
        if let Some(ref effort) = self.effort {
            args.push("--effort".into());
            args.push(effort.clone());
        }

        let mut command = tokio::process::Command::new(&self.claude_cmd);
        command
            .args(&args)
            .env("ANTHROPIC_API_KEY", "")
            .env("GIT_TERMINAL_PROMPT", "0")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);

        let mut child = command.spawn()?;

        if let Some(mut stdin) = child.stdin.take() {
            use tokio::io::AsyncWriteExt;
            stdin.write_all(prompt.as_bytes()).await?;
            drop(stdin); // close stdin so claude reads EOF
        }

        let output = child.wait_with_output().await?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let body = match (stderr.is_empty(), stdout.is_empty()) {
                (false, false) => format!("stderr: {stderr}\nstdout: {stdout}"),
                (false, true) => stderr,
                (true, false) => format!("stdout: {stdout}"),
                (true, true) => "<no stdout/stderr from claude CLI>".to_string(),
            };
            return Err(SynthError::Api {
                status: output.status.code().unwrap_or(1).clamp(0, 255) as u16,
                body,
            });
        }

        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();

        if text.is_empty() {
            return Err(SynthError::EmptyResponse);
        }

        Ok(text)
    }
}

// --- Unified trait ---

/// Trait for any rewrite backend (CLI or API).
pub trait RewriteBackend: Send + Sync {
    fn rewrite_paragraph<'a>(
        &'a self,
        paragraph: &'a str,
        preceding: Option<&'a str>,
        following: Option<&'a str>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, SynthError>> + Send + 'a>>;
}

impl RewriteBackend for CliRewriteClient {
    fn rewrite_paragraph<'a>(
        &'a self,
        paragraph: &'a str,
        preceding: Option<&'a str>,
        following: Option<&'a str>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, SynthError>> + Send + 'a>>
    {
        Box::pin(CliRewriteClient::rewrite_paragraph(
            self, paragraph, preceding, following,
        ))
    }
}

impl RewriteBackend for RewriteClient {
    fn rewrite_paragraph<'a>(
        &'a self,
        paragraph: &'a str,
        preceding: Option<&'a str>,
        following: Option<&'a str>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, SynthError>> + Send + 'a>>
    {
        Box::pin(RewriteClient::rewrite_paragraph(
            self, paragraph, preceding, following,
        ))
    }
}
