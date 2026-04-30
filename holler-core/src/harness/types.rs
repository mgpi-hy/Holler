use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::types::{LoraId, ModelId};

/// A message in a conversation (user or assistant turn).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    User,
    Assistant,
}

/// A completion request that works for both Claude and Together.
/// Each client translates this into its API's native format.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompletionRequest {
    pub model: ModelId,
    pub system_prompt: Option<String>,
    pub messages: Vec<Message>,
    pub temperature: f32,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub max_tokens: u32,
    pub lora_adapter: Option<LoraId>,
    /// Claude CLI effort level. Defaults to "medium" for drafting;
    /// set to "high" for planning, selection, and revision calls.
    #[serde(default)]
    pub effort: Option<String>,
}

/// The response from any model, normalized into a common format.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub text: String,
    pub token_count: TokenCount,
    pub model: ModelId,
    pub request_id: String,
    pub timestamp: DateTime<Utc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenCount {
    pub input: u32,
    pub output: u32,
}

/// Which pipeline stage and module made this call. Attached to every log entry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CallContext {
    pub stage: String,
    pub module: String,
}
