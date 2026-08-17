use async_trait::async_trait;
use chrono::Utc;
use tokio::io::AsyncWriteExt;

use super::client::ModelClient;
use super::error::HollerError;
use super::types::{CompletionRequest, CompletionResponse, Role, TokenCount};

pub struct CommandCliClient {
    command: String,
    args: Vec<String>,
}

impl CommandCliClient {
    pub fn new(command: String, args: Vec<String>) -> Self {
        Self { command, args }
    }

    fn build_prompt(&self, request: &CompletionRequest) -> String {
        let mut prompt = String::new();
        if let Some(system_prompt) = &request.system_prompt {
            prompt.push_str(system_prompt);
            prompt.push_str("\n\n");
        }
        for message in &request.messages {
            match message.role {
                Role::User => prompt.push_str(&message.content),
                Role::Assistant => {
                    prompt.push_str("[Previous assistant response]\n");
                    prompt.push_str(&message.content);
                }
            }
            prompt.push_str("\n\n");
        }
        prompt.trim().to_string()
    }
}

#[async_trait]
impl ModelClient for CommandCliClient {
    async fn complete(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError> {
        let prompt = self.build_prompt(request);
        let mut command = tokio::process::Command::new(&self.command);
        command
            .args(&self.args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        let mut child = command.spawn().map_err(|e| {
            HollerError::Pipeline(format!("failed to spawn CLI '{}': {e}", self.command))
        })?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(prompt.as_bytes()).await.map_err(|e| {
                HollerError::Pipeline(format!("failed to write prompt to '{}': {e}", self.command))
            })?;
        }

        let output = tokio::time::timeout(
            std::time::Duration::from_secs(300),
            child.wait_with_output(),
        )
        .await
        .map_err(|_| {
            HollerError::Pipeline(format!(
                "CLI '{}' timed out after 300 seconds",
                self.command
            ))
        })?
        .map_err(|e| {
            HollerError::Pipeline(format!("failed to wait for CLI '{}': {e}", self.command))
        })?;
        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !output.status.success() && text.is_empty() {
            return Err(HollerError::ClientError {
                status: output.status.code().unwrap_or(1) as u16,
                body: String::from_utf8_lossy(&output.stderr).to_string(),
            });
        }
        if text.is_empty() {
            return Err(HollerError::Pipeline(format!(
                "CLI '{}' returned empty response",
                self.command
            )));
        }

        Ok(CompletionResponse {
            token_count: TokenCount {
                input: (prompt.len() / 4) as u32,
                output: (text.len() / 4) as u32,
            },
            text,
            model: request.model.clone(),
            request_id: format!("cli-{}", uuid::Uuid::new_v4()),
            timestamp: Utc::now(),
        })
    }
}
