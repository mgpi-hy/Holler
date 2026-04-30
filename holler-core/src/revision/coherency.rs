use std::sync::Arc;

use tracing::{info, warn};

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::ledger::Ledger;
use crate::prompts::revision as prompts;
use crate::types::{ModelId, ParagraphId};

/// Checks coherency across a block of recently revised paragraphs.
/// If issues are found, rolls back the offending paragraphs to their
/// pre-revision versions so they can be re-revised.
pub struct CoherencyChecker {
    harness: Arc<Harness>,
    author_model: ModelId,
}

/// The result of a coherency check on a block of paragraphs.
#[derive(Debug, Clone)]
pub struct CoherencyResult {
    pub passed: bool,
    pub issues: Vec<CoherencyIssue>,
}

#[derive(Debug, Clone)]
pub struct CoherencyIssue {
    pub paragraph_id: ParagraphId,
    pub description: String,
}

impl CoherencyChecker {
    pub fn new(harness: Arc<Harness>, author_model: ModelId) -> Self {
        Self {
            harness,
            author_model,
        }
    }

    /// Check coherency across a block of paragraphs.
    /// Reads the current text of each paragraph and asks Opus to evaluate
    /// flow, coherency, foreshadowing preservation, and register consistency.
    ///
    /// Returns a CoherencyResult with pass/fail and specific issues.
    pub async fn check_block(
        &self,
        paragraph_ids: &[ParagraphId],
        ledger: &Ledger,
        block_index: usize,
    ) -> Result<CoherencyResult, HollerError> {
        if paragraph_ids.is_empty() {
            return Ok(CoherencyResult {
                passed: true,
                issues: Vec::new(),
            });
        }

        // Collect paragraph texts
        let mut block_text = String::with_capacity(4096);
        let mut id_labels = Vec::with_capacity(paragraph_ids.len());

        for (i, pid) in paragraph_ids.iter().enumerate() {
            let text = ledger.get_paragraph_text(pid).await?.unwrap_or_default();
            let label = format!("[P{}]", i + 1);
            block_text.push_str(&format!("{} {}\n\n", label, text));
            id_labels.push((label, pid.clone()));
        }

        let system_prompt = prompts::COHERENCY_BLOCK_SYSTEM.to_string();

        let request = CompletionRequest {
            model: self.author_model.clone(),
            system_prompt: Some(system_prompt),
            messages: vec![Message {
                role: Role::User,
                content: block_text,
            }],
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 1024,
            lora_adapter: None,
            effort: Some("high".into()),
        };

        let call_context = CallContext {
            stage: "Revision".to_string(),
            module: format!("coherency_check[block_{}]", block_index),
        };

        let response = self.harness.complete(&request, &call_context).await?;

        parse_coherency_response(&response.text, &id_labels)
    }

    /// Full-story coherency pass. Runs AFTER per-block checks.
    /// Sends ALL paragraphs and specifically looks for cross-story
    /// duplication, repeated scenes, and recycled imagery that the
    /// per-block checks can't catch (because the duplicates land
    /// in different blocks).
    pub async fn check_full_story(
        &self,
        paragraph_ids: &[ParagraphId],
        ledger: &Ledger,
    ) -> Result<CoherencyResult, HollerError> {
        if paragraph_ids.len() < 2 {
            return Ok(CoherencyResult {
                passed: true,
                issues: Vec::new(),
            });
        }

        let mut story_text = String::with_capacity(16384);
        let mut id_labels = Vec::with_capacity(paragraph_ids.len());

        for (i, pid) in paragraph_ids.iter().enumerate() {
            let text = ledger.get_paragraph_text(pid).await?.unwrap_or_default();
            let label = format!("[P{}]", i + 1);
            story_text.push_str(&format!("{} {}\n\n", label, text));
            id_labels.push((label, pid.clone()));
        }

        let system_prompt = prompts::COHERENCY_FULL_STORY_SYSTEM.to_string();

        let request = CompletionRequest {
            model: self.author_model.clone(),
            system_prompt: Some(system_prompt),
            messages: vec![Message {
                role: Role::User,
                content: story_text,
            }],
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 2048,
            lora_adapter: None,
            effort: Some("high".into()),
        };

        let call_context = CallContext {
            stage: "Revision".to_string(),
            module: "coherency_full_story".to_string(),
        };

        let response = self.harness.complete(&request, &call_context).await?;
        parse_coherency_response(&response.text, &id_labels)
    }

    /// Roll back paragraphs that failed coherency and return their IDs
    /// so they can be re-revised.
    pub async fn rollback_failed(
        &self,
        issues: &[CoherencyIssue],
        ledger: &Ledger,
    ) -> Result<Vec<ParagraphId>, HollerError> {
        let mut rolled_back = Vec::new();

        for issue in issues {
            let record = ledger.get_paragraph(&issue.paragraph_id).await?;
            if let Some(record) = record {
                if record.current_version > 1 {
                    // Roll back to the version before the current one
                    let target_version = record.current_version - 1;
                    ledger
                        .rollback_paragraph(&issue.paragraph_id, target_version)
                        .await?;
                    rolled_back.push(issue.paragraph_id.clone());

                    info!(
                        paragraph = %issue.paragraph_id,
                        from_version = record.current_version,
                        to_version = target_version,
                        reason = %issue.description,
                        "rolled back paragraph"
                    );
                }
            }
        }

        Ok(rolled_back)
    }
}

/// Parse Opus's JSON coherency response.
fn parse_coherency_response(
    text: &str,
    id_labels: &[(String, ParagraphId)],
) -> Result<CoherencyResult, HollerError> {
    // Try to extract JSON from the response
    let json_text = extract_json_object(text).unwrap_or(text);

    if let Ok(value) = serde_json::from_str::<serde_json::Value>(json_text) {
        let passed = value
            .get("passed")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        if passed {
            return Ok(CoherencyResult {
                passed: true,
                issues: Vec::new(),
            });
        }

        let issues = value
            .get("issues")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let label = item.get("paragraph").and_then(|v| v.as_str())?;
                        let description = item
                            .get("description")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unspecified issue")
                            .to_string();

                        // Match label to paragraph ID
                        let pid = id_labels
                            .iter()
                            .find(|(l, _)| l == label)
                            .map(|(_, pid)| pid.clone())?;

                        Some(CoherencyIssue {
                            paragraph_id: pid,
                            description,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(CoherencyResult {
            passed: false,
            issues,
        })
    } else {
        // Can't parse response; assume it passed (conservative: don't roll back
        // on a parsing failure)
        warn!(
            response = %crate::text::byte_prefix(text, 200),
            "could not parse coherency response, assuming pass"
        );
        Ok(CoherencyResult {
            passed: true,
            issues: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::parse_coherency_response;

    #[test]
    fn parse_coherency_response_fallback_handles_utf8_boundary() {
        let response = "a".to_string() + &"\u{00e9}".repeat(100);

        let result = parse_coherency_response(&response, &[]).unwrap();

        assert!(result.passed);
        assert!(result.issues.is_empty());
    }
}
