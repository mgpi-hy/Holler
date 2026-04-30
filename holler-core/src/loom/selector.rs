use std::sync::Arc;

use async_trait::async_trait;
use tracing::warn;

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::prompts::selection as prompts;
use crate::types::ModelId;

/// The outcome of a selection: which candidate index and why.
#[derive(Clone, Debug)]
pub struct Selection {
    pub index: usize,
    pub rationale: String,
}

/// Trait for selecting the best candidate from a set of options.
/// OpusSelector is the production impl; tests can provide a mock.
#[async_trait]
pub trait Selector: Send + Sync {
    async fn select(&self, candidates: &[String], context: &str) -> Result<Selection, HollerError>;
}

/// Production selector: sends all candidates to Claude Opus and asks
/// it to return the best index + rationale as JSON.
pub struct OpusSelector {
    harness: Arc<Harness>,
    model: ModelId,
}

impl OpusSelector {
    pub fn new(harness: Arc<Harness>, model: ModelId) -> Self {
        Self { harness, model }
    }
}

#[async_trait]
impl Selector for OpusSelector {
    async fn select(&self, candidates: &[String], context: &str) -> Result<Selection, HollerError> {
        let mut candidate_text = String::new();
        for (i, candidate) in candidates.iter().enumerate() {
            candidate_text.push_str(&format!("--- Candidate {} ---\n{}\n\n", i, candidate));
        }

        let request = CompletionRequest {
            model: self.model.clone(),
            system_prompt: Some(prompts::SELECTOR_SYSTEM.to_string()),
            messages: vec![Message {
                role: Role::User,
                content: prompts::selector_user_message(context, &candidate_text),
            }],
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 256,
            lora_adapter: None,
            effort: Some("high".into()),
        };

        let call_context = CallContext {
            stage: "selection".to_string(),
            module: "opus_selector".to_string(),
        };

        let response = self.harness.complete(&request, &call_context).await?;
        parse_selection(&response.text, candidates.len())
    }
}

/// Parse Opus's JSON response into a Selection.
/// Tries strict JSON first, then extracts embedded JSON from surrounding text.
pub(crate) fn parse_selection(text: &str, num_candidates: usize) -> Result<Selection, HollerError> {
    // Try full-text JSON parse
    if let Some(sel) = try_parse_json(text, num_candidates) {
        return Ok(sel);
    }

    // Try to find JSON embedded in surrounding text
    warn!("strict JSON parse failed for selection, attempting embedded extraction");
    if let Some(json_str) = crate::json_utils::extract_json_object(text) {
        if let Some(sel) = try_parse_json(json_str, num_candidates) {
            return Ok(sel);
        }
    }

    Err(HollerError::Pipeline(format!(
        "could not parse selection from model response: {}",
        crate::text::byte_prefix(text, 200)
    )))
}

fn try_parse_json(text: &str, num_candidates: usize) -> Option<Selection> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    let index = value.get("index").and_then(|v| v.as_u64())? as usize;
    let rationale = value
        .get("rationale")
        .and_then(|v| v.as_str())
        .unwrap_or("no rationale given")
        .to_string();

    if index < num_candidates {
        Some(Selection { index, rationale })
    } else {
        None
    }
}
