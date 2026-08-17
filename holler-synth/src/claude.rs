//! Claude rewriting clients: CLI (Max billing) and API (direct).

use std::fmt;
use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::warn;

use holler_common::types::GenerationUsage;

use crate::content_mirror::{MirrorGeneration, parse_content_mirror, validate_rendered_input};
use crate::prompts;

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
    id: Option<String>,
    content: Vec<ContentBlock>,
    usage: Option<ApiUsage>,
}

#[derive(Deserialize)]
struct ApiUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct ContentBlock {
    text: Option<String>,
}

struct CallResult {
    text: String,
    request_id: Option<String>,
    usage: GenerationUsage,
}

fn combine_usage(first: &GenerationUsage, second: &GenerationUsage) -> GenerationUsage {
    fn add(left: Option<u64>, right: Option<u64>) -> Option<u64> {
        match (left, right) {
            (None, None) => None,
            (left, right) => Some(left.unwrap_or(0).saturating_add(right.unwrap_or(0))),
        }
    }
    GenerationUsage {
        input_tokens: add(first.input_tokens, second.input_tokens),
        output_tokens: add(first.output_tokens, second.output_tokens),
        cost_microusd: add(first.cost_microusd, second.cost_microusd),
    }
}

fn combine_request_ids(first: Option<String>, second: Option<String>) -> Option<String> {
    match (first, second) {
        (None, None) => None,
        (Some(value), None) | (None, Some(value)) => Some(value),
        (Some(first), Some(second)) => Some(format!("extract:{first};render:{second}")),
    }
}

// --- Error ---

#[derive(Debug)]
pub enum SynthError {
    Http(reqwest::Error),
    Api { status: u16, body: String },
    Io(std::io::Error),
    Json(serde_json::Error),
    Ron(String),
    Config(String),
    EmptyResponse,
    Timeout(Duration),
}

impl fmt::Display for SynthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(e) => write!(f, "HTTP error: {e}"),
            Self::Api { status, body } => write!(f, "API error {status}: {body}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON error: {e}"),
            Self::Ron(e) => write!(f, "RON error: {e}"),
            Self::Config(e) => write!(f, "configuration error: {e}"),
            Self::EmptyResponse => write!(f, "Empty response from Claude"),
            Self::Timeout(duration) => write!(f, "Claude call timed out after {duration:?}"),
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
}

impl RewriteClient {
    pub fn new(api_key: String) -> Self {
        Self {
            http: Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(300))
                .build()
                .expect("valid HTTP client configuration"),
            api_key,
            model: "claude-sonnet-4-20250514".to_string(),
            base_url: "https://api.anthropic.com".to_string(),
            max_retries: 3,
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

    /// Generate a neutral/current-drafter mirror in two isolated steps.
    pub async fn generate_mirror(
        &self,
        paragraph: &str,
        preceding: Option<&str>,
        following: Option<&str>,
    ) -> Result<MirrorGeneration, SynthError> {
        let extraction = Request {
            model: self.model.clone(),
            max_tokens: 2048,
            messages: vec![Message {
                role: "user".to_string(),
                content: prompts::extraction_prompt(paragraph, preceding, following),
            }],
            temperature: Some(0.0),
        };
        let extraction = self.call_with_retry(&extraction).await?;
        let content = parse_content_mirror(&extraction.text)?;
        let rendering = Request {
            model: self.model.clone(),
            max_tokens: 2048,
            messages: vec![Message {
                role: "user".to_string(),
                content: prompts::render_prompt(&content)?,
            }],
            temperature: Some(0.3),
        };
        let rendering = self.call_with_retry(&rendering).await?;
        let input_text = validate_rendered_input(&rendering.text)?;
        Ok(MirrorGeneration {
            content,
            input_text,
            request_id: combine_request_ids(extraction.request_id, rendering.request_id),
            usage: combine_usage(&extraction.usage, &rendering.usage),
        })
    }

    /// Compatibility adapter for callers not yet migrated to `MirrorBackend`.
    pub async fn rewrite_paragraph(
        &self,
        paragraph: &str,
        preceding: Option<&str>,
        following: Option<&str>,
    ) -> Result<String, SynthError> {
        Ok(self
            .generate_mirror(paragraph, preceding, following)
            .await?
            .input_text)
    }

    async fn call_with_retry(&self, request: &Request) -> Result<CallResult, SynthError> {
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

    async fn call_once(&self, request: &Request) -> Result<CallResult, SynthError> {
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

        Ok(CallResult {
            text,
            request_id: resp.id,
            usage: GenerationUsage {
                input_tokens: resp.usage.as_ref().and_then(|usage| usage.input_tokens),
                output_tokens: resp.usage.as_ref().and_then(|usage| usage.output_tokens),
                cost_microusd: None,
            },
        })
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
    timeout: Duration,
}

impl Default for CliRewriteClient {
    fn default() -> Self {
        Self::new()
    }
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
            timeout: Duration::from_secs(300),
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

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub async fn generate_mirror(
        &self,
        paragraph: &str,
        preceding: Option<&str>,
        following: Option<&str>,
    ) -> Result<MirrorGeneration, SynthError> {
        let extraction_prompt = prompts::extraction_prompt(paragraph, preceding, following);
        let extraction = self
            .call_with_retry(
                &extraction_prompt,
                Some(prompts::CONTENT_MIRROR_JSON_SCHEMA),
            )
            .await?;
        let content = parse_content_mirror(&extraction.text)?;
        let render_prompt = prompts::render_prompt(&content)?;
        let rendering = self.call_with_retry(&render_prompt, None).await?;
        let input_text = validate_rendered_input(&rendering.text)?;
        Ok(MirrorGeneration {
            content,
            input_text,
            request_id: combine_request_ids(extraction.request_id, rendering.request_id),
            usage: combine_usage(&extraction.usage, &rendering.usage),
        })
    }

    pub async fn rewrite_paragraph(
        &self,
        paragraph: &str,
        preceding: Option<&str>,
        following: Option<&str>,
    ) -> Result<String, SynthError> {
        Ok(self
            .generate_mirror(paragraph, preceding, following)
            .await?
            .input_text)
    }

    async fn call_with_retry(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
    ) -> Result<CallResult, SynthError> {
        let mut last_error = None;

        for attempt in 0..=self.max_retries {
            match self.call_cli(prompt, json_schema).await {
                Ok(text) => return Ok(text),
                Err(e) => {
                    let retriable = matches!(
                        &e,
                        SynthError::Timeout(_)
                            | SynthError::Api {
                                status: 75 | 124 | 137 | 143,
                                ..
                            }
                    );
                    if !retriable || attempt == self.max_retries {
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

    async fn call_cli(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
    ) -> Result<CallResult, SynthError> {
        // Pass prompt via stdin to avoid OS argument length limits on large paragraphs.
        // Remove ANTHROPIC_API_KEY so the CLI uses Max billing, not the API.
        // Set it to empty rather than removing it, to avoid stripping PATH on Windows.
        let mut args: Vec<String> = vec![
            "-p".into(),
            "--output-format".into(),
            "json".into(),
            "--no-session-persistence".into(),
            "--max-turns".into(),
            "1".into(),
            "--tools".into(),
            "".into(),
            "--disallowedTools".into(),
            "mcp__*".into(),
            "--disable-slash-commands".into(),
            "--safe-mode".into(),
            "--permission-mode".into(),
            "dontAsk".into(),
        ];
        if let Some(schema) = json_schema {
            args.push("--json-schema".into());
            args.push(schema.to_string());
        }
        if let Some(ref model) = self.model {
            args.push("--model".into());
            args.push(model.clone());
        }
        if let Some(ref effort) = self.effort {
            args.push("--effort".into());
            args.push(effort.clone());
        }

        let neutral_cwd = tempfile::tempdir()?;
        let mut command = tokio::process::Command::new(&self.claude_cmd);
        command
            .args(&args)
            .env("ANTHROPIC_API_KEY", "")
            .env("GIT_TERMINAL_PROMPT", "0")
            .current_dir(neutral_cwd.path())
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

        let output = match tokio::time::timeout(self.timeout, child.wait_with_output()).await {
            Ok(result) => result?,
            Err(_) => return Err(SynthError::Timeout(self.timeout)),
        };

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

        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let value: serde_json::Value = serde_json::from_str(&stdout)?;
        if value
            .get("is_error")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            return Err(SynthError::Config(
                "Claude CLI returned an error result".to_string(),
            ));
        }
        let text = value
            .get("result")
            .and_then(serde_json::Value::as_str)
            .or_else(|| value.get("text").and_then(serde_json::Value::as_str))
            .filter(|text| !text.trim().is_empty())
            .map(str::to_string)
            .or_else(|| {
                value
                    .get("structured_output")
                    .map(serde_json::Value::to_string)
            })
            .ok_or_else(|| {
                SynthError::Config(
                    "Claude JSON output did not contain result, text, or structured_output"
                        .to_string(),
                )
            })?
            .trim()
            .to_string();

        if text.is_empty() {
            return Err(SynthError::EmptyResponse);
        }

        let usage = value.get("usage").and_then(serde_json::Value::as_object);
        let token_count = |key: &str| usage.and_then(|object| object.get(key)?.as_u64());
        let cost_microusd = value
            .get("total_cost_usd")
            .and_then(serde_json::Value::as_f64)
            .filter(|cost| cost.is_finite() && *cost >= 0.0)
            .map(|cost| (cost * 1_000_000.0).round() as u64);
        Ok(CallResult {
            text,
            request_id: value
                .get("session_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string),
            usage: GenerationUsage {
                input_tokens: token_count("input_tokens"),
                output_tokens: token_count("output_tokens"),
                cost_microusd,
            },
        })
    }
}

// --- Unified trait ---

/// Two-step backend used by the canonical mirrored-data pipeline.
pub trait MirrorBackend: Send + Sync {
    fn generate_mirror<'a>(
        &'a self,
        paragraph: &'a str,
        preceding: Option<&'a str>,
        following: Option<&'a str>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<MirrorGeneration, SynthError>> + Send + 'a>,
    >;
}

impl MirrorBackend for CliRewriteClient {
    fn generate_mirror<'a>(
        &'a self,
        paragraph: &'a str,
        preceding: Option<&'a str>,
        following: Option<&'a str>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<MirrorGeneration, SynthError>> + Send + 'a>,
    > {
        Box::pin(CliRewriteClient::generate_mirror(
            self, paragraph, preceding, following,
        ))
    }
}

impl MirrorBackend for RewriteClient {
    fn generate_mirror<'a>(
        &'a self,
        paragraph: &'a str,
        preceding: Option<&'a str>,
        following: Option<&'a str>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<MirrorGeneration, SynthError>> + Send + 'a>,
    > {
        Box::pin(RewriteClient::generate_mirror(
            self, paragraph, preceding, following,
        ))
    }
}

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
