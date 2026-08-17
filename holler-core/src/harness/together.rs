use async_trait::async_trait;
use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::types::ModelId;

use super::client::ModelClient;
use super::error::HollerError;
use super::types::{CompletionRequest, CompletionResponse, Role, TokenCount};

// --- Together AI API types (wire format) ---

#[derive(Serialize)]
struct TogetherMessage {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

#[derive(Serialize)]
struct TogetherRequest {
    model: String,
    messages: Vec<TogetherMessage>,
    max_tokens: u32,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repetition_penalty: Option<f32>,
    /// Disable Qwen3.5's thinking mode for LoRA inference.
    /// Without this, the model burns all tokens on CoT reasoning
    /// and returns empty content.
    chat_template_kwargs: ChatTemplateKwargs,
}

#[derive(Deserialize)]
struct TogetherResponse {
    id: String,
    model: Option<String>,
    choices: Vec<TogetherChoice>,
    usage: TogetherUsage,
}

#[derive(Deserialize)]
struct TogetherChoiceMessage {
    content: String,
}

#[derive(Deserialize)]
struct TogetherChoice {
    message: TogetherChoiceMessage,
}

#[derive(Deserialize)]
struct TogetherUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
}

// --- Client ---

pub struct TogetherClient {
    http: Client,
    api_key: String,
}

impl TogetherClient {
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

    fn translate_request(&self, request: &CompletionRequest) -> TogetherRequest {
        // Build a messages array for the chat completions endpoint.
        // LoRA adapter is specified via the model field.
        let mut messages: Vec<TogetherMessage> = Vec::new();

        if let Some(sys) = &request.system_prompt {
            messages.push(TogetherMessage {
                role: "system".to_string(),
                content: sys.clone(),
            });
        }

        for msg in &request.messages {
            let role = match &msg.role {
                Role::User => "user",
                Role::Assistant => "assistant",
            };
            messages.push(TogetherMessage {
                role: role.to_string(),
                content: msg.content.clone(),
            });
        }

        // If a LoRA adapter is specified, use it as the model name.
        // Together's multi-LoRA serving: the adapter ID IS the model string.
        let model = request
            .lora_adapter
            .as_ref()
            .map(|lora| lora.0.clone())
            .unwrap_or_else(|| request.model.0.clone());

        TogetherRequest {
            model,
            messages,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            top_k: request.top_k,
            top_p: request.top_p,
            repetition_penalty: request.repetition_penalty,
            chat_template_kwargs: ChatTemplateKwargs {
                enable_thinking: false,
            },
        }
    }

    fn translate_response(
        &self,
        resp: TogetherResponse,
    ) -> Result<CompletionResponse, HollerError> {
        let text = resp
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .unwrap_or_default();

        if text.trim().is_empty() {
            return Err(HollerError::Pipeline(
                "Together returned an empty completion".to_string(),
            ));
        }

        Ok(CompletionResponse {
            text,
            token_count: TokenCount {
                input: resp.usage.prompt_tokens,
                output: resp.usage.completion_tokens,
            },
            model: ModelId(resp.model.unwrap_or_else(|| resp.id.clone())),
            request_id: resp.id,
            timestamp: Utc::now(),
        })
    }
}

#[async_trait]
impl ModelClient for TogetherClient {
    async fn complete(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError> {
        let api_request = self.translate_request(request);

        let response = self
            .http
            .post("https://api.together.xyz/v1/chat/completions")
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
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

        let api_response: TogetherResponse = response.json().await?;
        self.translate_response(api_response)
    }
}
