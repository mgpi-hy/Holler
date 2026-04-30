use std::sync::Arc;

use tracing::{info, warn};

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::ledger::Ledger;
use crate::prompts::editing as prompts;
use crate::types::{ModelId, ParagraphId, VersionSource};

use super::aggregator::AggregatedIssue;

/// Targeted editor: reviews flagged passages and either rewrites them
/// (structural issues) or routes them back through revision (prose issues).
pub struct TargetedEditor {
    harness: Arc<Harness>,
    author_model: ModelId,
    _max_loops: u32,
}

/// The result of editing a single issue.
#[derive(Debug, Clone)]
pub enum EditOutcome {
    /// Opus rewrote the paragraph(s) directly.
    Rewritten { paragraph_ids: Vec<ParagraphId> },
    /// Flagged for re-revision (prose issue routed back to Revisor).
    FlaggedForReRevision { paragraph_ids: Vec<ParagraphId> },
    /// Issue was minor enough to skip.
    Skipped,
}

impl TargetedEditor {
    pub fn new(harness: Arc<Harness>, author_model: ModelId, max_loops: u32) -> Self {
        Self {
            harness,
            author_model,
            _max_loops: max_loops,
        }
    }

    /// Process a list of aggregated issues. Structural issues get rewritten
    /// by Opus; prose issues get flagged for re-revision.
    /// Returns a list of paragraph IDs that were modified.
    pub async fn process_issues(
        &self,
        issues: &[AggregatedIssue],
        ledger: &Ledger,
    ) -> Result<Vec<EditOutcome>, HollerError> {
        let mut outcomes = Vec::new();

        for issue in issues {
            if issue.paragraphs.is_empty() {
                outcomes.push(EditOutcome::Skipped);
                continue;
            }

            let outcome = if issue.is_structural {
                self.rewrite_structural(issue, ledger).await?
            } else {
                // Prose issues: flag for re-revision rather than rewriting
                EditOutcome::FlaggedForReRevision {
                    paragraph_ids: issue.paragraphs.clone(),
                }
            };

            outcomes.push(outcome);
        }

        info!(
            issues_processed = outcomes.len(),
            "targeted editor pass complete"
        );

        Ok(outcomes)
    }

    /// Rewrite paragraphs for a structural issue using Opus.
    async fn rewrite_structural(
        &self,
        issue: &AggregatedIssue,
        ledger: &Ledger,
    ) -> Result<EditOutcome, HollerError> {
        // Collect the current text of affected paragraphs
        let mut context_parts = Vec::new();
        for pid in &issue.paragraphs {
            if let Some(text) = ledger.get_paragraph_text(pid).await? {
                context_parts.push((pid.clone(), text));
            }
        }

        if context_parts.is_empty() {
            return Ok(EditOutcome::Skipped);
        }

        // Build the rewrite prompt
        let mut paragraph_block = String::new();
        for (i, (_pid, text)) in context_parts.iter().enumerate() {
            paragraph_block.push_str(&format!("[P{}] {}\n\n", i + 1, text));
        }

        let system_prompt =
            prompts::structural_editor_system(&issue.description, &format!("{:?}", issue.severity));

        let request = CompletionRequest {
            model: self.author_model.clone(),
            system_prompt: Some(system_prompt),
            messages: vec![Message {
                role: Role::User,
                content: paragraph_block,
            }],
            temperature: 0.3,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 2048,
            lora_adapter: None,
            effort: Some("high".into()),
        };

        let call_context = CallContext {
            stage: "TargetedRevision".to_string(),
            module: format!("structural_rewrite[{}]", issue.id),
        };

        let response = self.harness.complete(&request, &call_context).await?;

        // Parse rewrites and apply them
        let mut rewritten_ids = Vec::new();

        if let Some(rewrites) = parse_rewrites(&response.text) {
            for (index_1based, new_text) in rewrites {
                let idx = index_1based.saturating_sub(1);
                if let Some((pid, _)) = context_parts.get(idx) {
                    ledger
                        .update_paragraph(pid, new_text, VersionSource::EditorRewrite)
                        .await?;
                    rewritten_ids.push(pid.clone());

                    info!(
                        paragraph = %pid,
                        issue = %issue.id,
                        "structural rewrite applied"
                    );
                }
            }
        } else {
            warn!(
                issue = %issue.id,
                "could not parse structural rewrite response"
            );
        }

        if rewritten_ids.is_empty() {
            Ok(EditOutcome::Skipped)
        } else {
            Ok(EditOutcome::Rewritten {
                paragraph_ids: rewritten_ids,
            })
        }
    }
}

/// Parse Opus's JSON rewrite response.
fn parse_rewrites(text: &str) -> Option<Vec<(usize, String)>> {
    let json_text = extract_json_object(text)?;
    let value: serde_json::Value = serde_json::from_str(json_text).ok()?;

    let rewrites = value.get("rewrites")?.as_array()?;

    let results: Vec<(usize, String)> = rewrites
        .iter()
        .filter_map(|item| {
            let index = item.get("index").and_then(|v| v.as_u64())? as usize;
            let text = item.get("text").and_then(|v| v.as_str())?.to_string();
            Some((index, text))
        })
        .collect();

    if results.is_empty() {
        None
    } else {
        Some(results)
    }
}
