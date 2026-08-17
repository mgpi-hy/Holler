use async_trait::async_trait;
use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::types::ModelId;

use super::client::ModelClient;
use super::error::HollerError;
use super::types::{CompletionRequest, CompletionResponse, Role, TokenCount};

// --- Anthropic API types (wire format) ---

#[derive(Serialize)]
struct AnthropicRequest {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
}

#[derive(Serialize)]
struct AnthropicMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct AnthropicResponse {
    id: String,
    content: Vec<ContentBlock>,
    model: String,
    usage: AnthropicUsage,
}

#[derive(Deserialize)]
struct ContentBlock {
    #[serde(rename = "type")]
    _block_type: String,
    text: Option<String>,
}

#[derive(Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

// --- Client ---

pub struct ClaudeClient {
    http: Client,
    api_key: String,
}

impl ClaudeClient {
    pub fn new(api_key: String) -> Self {
        Self {
            http: Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .timeout(std::time::Duration::from_secs(300))
                .build()
                .expect("valid HTTP client configuration"),
            api_key,
        }
    }

    fn translate_request(&self, request: &CompletionRequest) -> AnthropicRequest {
        AnthropicRequest {
            model: request.model.0.clone(),
            max_tokens: request.max_tokens,
            system: request.system_prompt.clone(),
            messages: request
                .messages
                .iter()
                .map(|m| AnthropicMessage {
                    role: match m.role {
                        Role::User => "user".to_string(),
                        Role::Assistant => "assistant".to_string(),
                    },
                    content: m.content.clone(),
                })
                .collect(),
            temperature: Some(request.temperature),
            top_k: request.top_k,
            top_p: request.top_p,
        }
    }

    fn translate_response(
        &self,
        resp: AnthropicResponse,
    ) -> Result<CompletionResponse, HollerError> {
        let text = resp
            .content
            .iter()
            .filter_map(|b| b.text.as_deref())
            .collect::<Vec<_>>()
            .join("");

        if text.trim().is_empty() {
            return Err(HollerError::Pipeline(
                "Anthropic returned an empty completion".to_string(),
            ));
        }

        Ok(CompletionResponse {
            text,
            token_count: TokenCount {
                input: resp.usage.input_tokens,
                output: resp.usage.output_tokens,
            },
            model: ModelId(resp.model),
            request_id: resp.id,
            timestamp: Utc::now(),
        })
    }
}

#[async_trait]
impl ModelClient for ClaudeClient {
    async fn complete(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError> {
        let api_request = self.translate_request(request);

        let response = self
            .http
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&api_request)
            .send()
            .await?;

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

        let api_response: AnthropicResponse = response.json().await?;
        self.translate_response(api_response)
    }
}
