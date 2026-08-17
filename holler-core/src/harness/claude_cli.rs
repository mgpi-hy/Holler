use async_trait::async_trait;
use chrono::Utc;
use tokio::io::AsyncWriteExt;
use tracing::debug;

use super::client::ModelClient;
use super::error::HollerError;
use super::types::{CompletionRequest, CompletionResponse, Role, TokenCount};

/// ModelClient implementation that shells out to the Claude CLI.
///
/// For use with Claude Max subscription (no per-token cost).
/// The CLI is invoked with `-p` for single-prompt mode.
/// System prompts are passed via `--system-prompt`.
/// Model selection via `--model`.
pub struct ClaudeCliClient {
    command: String,
}

impl Default for ClaudeCliClient {
    fn default() -> Self {
        Self::new()
    }
}

impl ClaudeCliClient {
    pub fn new() -> Self {
        // On Windows, npm-installed CLIs are .cmd scripts.
        // tokio::process::Command won't find "claude" without the extension.
        let command = if cfg!(target_os = "windows") {
            "claude.cmd".to_string()
        } else {
            "claude".to_string()
        };
        Self { command }
    }

    pub fn with_command(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
        }
    }

    /// Flatten the messages array into a single prompt string.
    /// Multi-turn conversations are rare in HOLLER (most calls are
    /// single user message), but we handle them for completeness.
    fn build_user_prompt(&self, request: &CompletionRequest) -> String {
        let mut prompt = String::new();
        for msg in &request.messages {
            match msg.role {
                Role::User => {
                    prompt.push_str(&msg.content);
                    prompt.push('\n');
                }
                Role::Assistant => {
                    prompt.push_str("[Previous assistant response:\n");
                    prompt.push_str(&msg.content);
                    prompt.push_str("]\n\n");
                }
            }
        }
        prompt.trim().to_string()
    }
}

#[async_trait]
impl ModelClient for ClaudeCliClient {
    async fn complete(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError> {
        let user_prompt = self.build_user_prompt(request);

        // Use stdin piping instead of -p argument to avoid Windows .cmd
        // argument length limits and special character escaping issues.
        let mut cmd = tokio::process::Command::new(&self.command);
        // Use --no-session-persistence to avoid session overhead, but NOT --bare
        // which disables OAuth/Max subscription and falls back to API key billing.
        // The system prompt (via --system-prompt-file) overrides CLAUDE.md context.
        // Unset ANTHROPIC_API_KEY so the CLI uses Max subscription (OAuth) instead.
        cmd.args([
            "--print",
            "--output-format",
            "text",
            "--no-session-persistence",
            "--effort",
            request.effort.as_deref().unwrap_or("medium"),
        ]);
        cmd.env_remove("ANTHROPIC_API_KEY");
        cmd.stdin(std::process::Stdio::piped());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        cmd.kill_on_drop(true);

        // Write system prompt to a temp file to avoid Windows argument length limits.
        let _sys_prompt_file = if let Some(sys) = &request.system_prompt {
            let tmp = tempfile::NamedTempFile::new().map_err(|e| {
                HollerError::Pipeline(format!("failed to create temp file for system prompt: {e}"))
            })?;
            std::fs::write(tmp.path(), sys)?;
            cmd.args(["--system-prompt-file", &tmp.path().to_string_lossy()]);
            Some(tmp) // Keep alive until process completes
        } else {
            None
        };

        // Pass model if specified (CLI will use its default otherwise)
        if !request.model.0.is_empty() {
            cmd.args(["--model", &request.model.0]);
        }

        debug!(
            command = self.command.as_str(),
            model = request.model.0.as_str(),
            prompt_len = user_prompt.len(),
            "invoking claude CLI"
        );

        let mut child = cmd.spawn().map_err(|e| {
            HollerError::Pipeline(format!(
                "failed to spawn claude CLI '{}': {e}",
                self.command
            ))
        })?;

        // Write prompt to stdin
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(user_prompt.as_bytes()).await.map_err(|e| {
                HollerError::Pipeline(format!("failed to write to claude CLI stdin: {e}"))
            })?;
            // Drop stdin to signal EOF
        }

        let output = tokio::time::timeout(
            std::time::Duration::from_secs(300),
            child.wait_with_output(),
        )
        .await
        .map_err(|_| {
            HollerError::Pipeline(format!(
                "claude CLI '{}' timed out after 300 seconds",
                self.command
            ))
        })?
        .map_err(|e| {
            HollerError::Pipeline(format!(
                "failed to wait for claude CLI '{}': {e}",
                self.command
            ))
        })?;

        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();

        // Check for failure: non-zero exit with no stdout means a real error.
        // Non-zero exit WITH stdout usually means a hook failed after the
        // response was generated (e.g., session-end hook); treat as success.
        if !output.status.success() && text.is_empty() {
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            let code = output.status.code().unwrap_or(1) as u16;
            return Err(HollerError::ClientError {
                status: code,
                body: stderr,
            });
        }

        if text.is_empty() {
            return Err(HollerError::Pipeline(
                "claude CLI returned empty response".to_string(),
            ));
        }

        // The Claude CLI occasionally returns garbage error messages with
        // exit code 0 — usually transient (rate limit, network blip, hook
        // failure mid-stream). These are short, recognizable strings. Surface
        // them as ClientError so RetryClient retries with backoff rather than
        // letting downstream JSON parsers crash on "Execution error".
        let trimmed = text.trim();
        let is_cli_error_response = matches!(
            trimmed,
            "Execution error"
                | "Error"
                | "Something went wrong"
                | "Invalid API Response"
                | "API Error"
        ) || trimmed.starts_with("Error:")
            || trimmed.starts_with("API Error:");
        if is_cli_error_response {
            return Err(HollerError::ClientError {
                status: 503, // synthetic — treat as transient server issue
                body: format!("claude CLI returned error string: {trimmed}"),
            });
        }

        // CLI doesn't report token counts; estimate from character length.
        // Rough approximation: 1 token per 4 characters.
        let estimated_input = (user_prompt.len() / 4) as u32;
        let estimated_output = (text.len() / 4) as u32;

        Ok(CompletionResponse {
            text,
            token_count: TokenCount {
                input: estimated_input,
                output: estimated_output,
            },
            model: request.model.clone(),
            request_id: format!("cli-{}", uuid::Uuid::new_v4()),
            timestamp: Utc::now(),
        })
    }
}
