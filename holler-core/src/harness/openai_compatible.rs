use async_trait::async_trait;
use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::types::ModelId;

use super::client::ModelClient;
use super::error::HollerError;
use super::types::{CompletionRequest, CompletionResponse, Role, TokenCount};

#[derive(Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    max_tokens: u32,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
}

#[derive(Deserialize)]
struct ChatResponse {
    id: Option<String>,
    model: Option<String>,
    choices: Vec<ChatChoice>,
    usage: Option<ChatUsage>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

#[derive(Deserialize)]
struct ChatUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
}

pub struct OpenAiCompatibleClient {
    http: Client,
    base_url: String,
    api_key: Option<String>,
}

impl OpenAiCompatibleClient {
    pub fn new(base_url: String, api_key: Option<String>) -> Self {
        Self {
            http: Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .timeout(std::time::Duration::from_secs(300))
                .build()
                .expect("valid HTTP client configuration"),
            base_url,
            api_key,
        }
    }

    fn endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }

    fn translate_request(&self, request: &CompletionRequest) -> ChatRequest {
        let mut messages = Vec::new();

        if let Some(system_prompt) = &request.system_prompt {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: system_prompt.clone(),
            });
        }

        for message in &request.messages {
            messages.push(ChatMessage {
                role: match message.role {
                    Role::User => "user".to_string(),
                    Role::Assistant => "assistant".to_string(),
                },
                content: message.content.clone(),
            });
        }

        ChatRequest {
            model: request.model.0.clone(),
            messages,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            top_p: request.top_p,
        }
    }
}

#[async_trait]
impl ModelClient for OpenAiCompatibleClient {
    async fn complete(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError> {
        let mut builder = self
            .http
            .post(self.endpoint())
            .header("content-type", "application/json")
            .json(&self.translate_request(request));

        if let Some(api_key) = &self.api_key {
            builder = builder.header("Authorization", format!("Bearer {api_key}"));
        }

        let response = builder.send().await?;
        let status = response.status().as_u16();
        if status == 429 {
            let retry_after = response
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok())
                .map(std::time::Duration::from_secs);
            return Err(HollerError::RateLimited { retry_after });
        }
        if status >= 500 {
            let body = response.text().await.unwrap_or_default();
            return Err(HollerError::ServerError { status, body });
        }
        if status >= 400 {
            let body = response.text().await.unwrap_or_default();
            return Err(HollerError::ClientError { status, body });
        }

        let response: ChatResponse = response.json().await?;
        let text = response
            .choices
            .first()
            .map(|choice| choice.message.content.clone())
            .unwrap_or_default();
        if text.trim().is_empty() {
            return Err(HollerError::Pipeline(
                "OpenAI-compatible backend returned an empty completion".to_string(),
            ));
        }

        Ok(CompletionResponse {
            token_count: TokenCount {
                input: response
                    .usage
                    .as_ref()
                    .and_then(|usage| usage.prompt_tokens)
                    .unwrap_or(
                        (request
                            .messages
                            .iter()
                            .map(|m| m.content.len())
                            .sum::<usize>()
                            / 4) as u32,
                    ),
                output: response
                    .usage
                    .as_ref()
                    .and_then(|usage| usage.completion_tokens)
                    .unwrap_or((text.len() / 4) as u32),
            },
            text,
            model: ModelId(response.model.unwrap_or_else(|| request.model.0.clone())),
            request_id: response
                .id
                .unwrap_or_else(|| format!("openai-compatible-{}", uuid::Uuid::new_v4())),
            timestamp: Utc::now(),
        })
    }
}
