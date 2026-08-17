use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::integration::structural_validator::{self, StructuralIssue};
use crate::orchestrator::Orchestrator;
use crate::types::{ChunkState, ModelId, StoryMap};

/// Default approval rate required for a story to pass blind review.
/// Approval rate = approvals / (approvals + rejections). 0.5 = strict majority.
pub const DEFAULT_REQUIRED_APPROVAL_RATE: f64 = 0.5;

/// Outcome of a blind review pass. `approved` reflects the stage-level decision
/// derived from reviewer votes against `required_approval_rate`. Individual
/// reviewer votes already incorporate SPEC's 5.0 dimensional-score threshold
/// via `parse_approval` (catches the polite-pass bias).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlindReviewOutcome {
    pub approved: bool,
    pub approvals: u32,
    pub rejections: u32,
    pub required_approval_rate: f64,
}

impl BlindReviewOutcome {
    pub fn approval_rate(&self) -> f64 {
        let total = self.approvals + self.rejections;
        if total == 0 {
            0.0
        } else {
            self.approvals as f64 / total as f64
        }
    }
}

/// Stage 7: Blind review with disposable ending cut.
/// Multiple reviewers read the full story (including disposable endings)
/// and determine if each paragraph is final-quality. Then disposable
/// endings are cut and all surviving paragraphs marked Final.
pub struct BlindReview {
    harness: Arc<Harness>,
    reviewer_models: Vec<ModelId>,
    required_approval_rate: f64,
}

impl BlindReview {
    pub fn new(harness: Arc<Harness>, reviewer_models: Vec<ModelId>) -> Self {
        Self {
            harness,
            reviewer_models,
            required_approval_rate: DEFAULT_REQUIRED_APPROVAL_RATE,
        }
    }

    /// Override the default approval rate required to pass.
    pub fn with_required_approval_rate(mut self, rate: f64) -> Self {
        self.required_approval_rate = rate.clamp(0.0, 1.0);
        self
    }

    /// Run the deterministic structural pre-flight check against the story map.
    ///
    /// This is a zero-cost lint pass that fires before any LLM call. Issues are
    /// logged as warnings and returned so callers can surface them alongside the
    /// LLM-based review findings. A non-empty list does NOT block execution —
    /// the pipeline continues so that LLM reviewers can also weigh in — but the
    /// issues are prepended to the review output for the caller to act on.
    pub fn validate_pre_review(&self, story_map: &StoryMap) -> Vec<StructuralIssue> {
        let issues = structural_validator::validate_story_map(story_map);
        if !issues.is_empty() {
            warn!(
                issue_count = issues.len(),
                issues = ?issues,
                "structural pre-review found scaffold issues"
            );
        }
        issues
    }

    /// Execute the blind review stage.
    /// 1. Cut disposable endings via Orchestrator
    /// 2. Have reviewers read the story (without disposable paragraphs)
    /// 3. Derive a stage-level approve/reject from reviewer votes
    /// 4. Mark remaining paragraphs as Final and return the outcome
    pub async fn execute(
        &self,
        orchestrator: &mut Orchestrator,
    ) -> Result<BlindReviewOutcome, HollerError> {
        if let Some(story_map) = orchestrator.ledger().load_story_map().await? {
            self.validate_pre_review(&story_map);
        }

        // Step 1: Mark disposable endings
        let cut_count = orchestrator.mark_disposable_endings().await?;
        info!(cut = cut_count, "disposable endings marked");

        // Step 2: Blind review (reviewers read the trimmed story)
        let story_text = orchestrator.ledger().export_plain_text().await?;

        if story_text.is_empty() {
            return Err(HollerError::Pipeline(
                "no story text for blind review".to_string(),
            ));
        }

        // Each reviewer reads and provides a pass/fail for the whole story
        let mut approvals = 0;
        let mut rejections = 0;

        let mut join_set = tokio::task::JoinSet::new();

        for (i, model) in self.reviewer_models.iter().enumerate() {
            let harness = Arc::clone(&self.harness);
            let model = model.clone();
            let story = story_text.clone();
            let idx = i;

            join_set.spawn(async move {
                let request = CompletionRequest {
                    model,
                    system_prompt: Some(
                        "You are a blind reviewer for a fiction manuscript. \
                         You have no knowledge of its origin. Read it as you would \
                         read a submission to a literary magazine.\n\n\
                         This is not a rubber stamp. Your job is to catch what earlier \
                         editing rounds missed.\n\n\
                         EVALUATION AXES (rate each 1-10):\n\
                         - VOICE: Does this story sound like itself, or could these sentences \
                           belong to any story? Are there passages where sentence length becomes \
                           uniform, emotional states are named rather than rendered, every paragraph \
                           resolves its own tension, or the diction could belong to anyone?\n\
                         - COHERENCE: Does the story hold together? Does every scene earn its place?\n\
                         - DESIRE: Is someone pursuing something? Can you name it?\n\
                         - LANDING: Does the ending arrive from inside the story?\n\
                         - MEMORABILITY: If you read this in a literary magazine without knowing \
                           its origin, would you finish it? Would you remember it a week later? \
                           What would you remember?\n\n\
                         AI-SIGNAL CHECK: Flag any passages that feel machine-generated. \
                         Specific markers: uniform sentence rhythm, emotional states told not \
                         shown, paragraphs that each resolve their own tension (no sustained \
                         build), diction that is competent but anonymous.\n\n\
                         THE DROP TEST: If this appeared in a magazine you trust, would you \
                         finish reading it?\n\n\
                         Respond with ONLY a JSON object:\n\
                         {\"approved\": <bool>, \
                          \"voice\": <1-10>, \
                          \"coherence\": <1-10>, \
                          \"desire\": <1-10>, \
                          \"landing\": <1-10>, \
                          \"memorability\": <1-10>, \
                          \"ai_flags\": \"<specific passages or 'none'>\", \
                          \"drop_test\": \"<would you finish it? what would you remember?>\", \
                          \"notes\": \"<what earlier rounds missed>\"}"
                            .to_string(),
                    ),
                    messages: vec![Message {
                        role: Role::User,
                        content: story,
                    }],
                    temperature: 0.2,
                    top_k: None,
                    top_p: None,
                    repetition_penalty: None,
                    max_tokens: 2048,
                    lora_adapter: None,
                    effort: Some("high".into()),
                };

                let call_context = CallContext {
                    stage: "BlindReview".to_string(),
                    module: format!("reviewer[{}]", idx),
                };

                let response = harness.complete(&request, &call_context).await?;
                parse_approval(&response.text)
            });
        }

        while let Some(result) = join_set.join_next().await {
            match result {
                Ok(Ok(approved)) => {
                    if approved {
                        approvals += 1;
                    } else {
                        rejections += 1;
                    }
                }
                Ok(Err(e)) => {
                    rejections += 1;
                    tracing::warn!(error = %e, "blind reviewer failed; counting as rejection");
                }
                Err(e) => {
                    rejections += 1;
                    tracing::warn!(error = %e, "blind reviewer task panicked; counting as rejection");
                }
            }
        }

        let total = approvals + rejections;
        let approval_rate = if total == 0 {
            0.0
        } else {
            approvals as f64 / total as f64
        };
        let approved = total > 0 && approval_rate >= self.required_approval_rate;

        let outcome = BlindReviewOutcome {
            approved,
            approvals,
            rejections,
            required_approval_rate: self.required_approval_rate,
        };

        if approved {
            info!(
                approvals,
                rejections,
                approval_rate = format!("{:.2}", approval_rate),
                "blind review passed"
            );
        } else {
            warn!(
                approvals,
                rejections,
                approval_rate = format!("{:.2}", approval_rate),
                required = format!("{:.2}", self.required_approval_rate),
                "blind review REJECTED story (approval rate below threshold)"
            );
        }

        // Final is a quality gate: rejected stories remain in their current
        // states so the caller can revise and retry rather than exporting them.
        if approved {
            let all_ids = orchestrator.ledger().paragraph_ids_in_order().await?;
            for pid in &all_ids {
                if let Some(cs) = orchestrator.chunk_state(pid)
                    && !matches!(cs, ChunkState::Disposable)
                {
                    orchestrator.update_chunk(pid, ChunkState::Final)?;
                }
            }
            orchestrator.save_state().await?;
        }
        Ok(outcome)
    }
}

fn parse_approval(text: &str) -> Result<bool, HollerError> {
    // Try JSON parse
    if let Some(json_str) = crate::json_utils::extract_json_object(text)
        && let Ok(value) = serde_json::from_str::<serde_json::Value>(json_str)
    {
        // Explicit approved field is the primary signal
        let explicit = value.get("approved").and_then(|v| v.as_bool());

        // Secondary signal: if dimensional scores average below 5, treat as rejection
        // even if "approved" is missing or true (catches polite-pass bias)
        let dims = ["voice", "coherence", "desire", "landing", "memorability"];
        let scores: Vec<u64> = dims
            .iter()
            .filter_map(|k| value.get(*k).and_then(|v| v.as_u64()))
            .collect();
        let dim_reject = if scores.len() >= 3 {
            let avg = scores.iter().sum::<u64>() as f64 / scores.len() as f64;
            avg < 5.0
        } else {
            false
        };

        return match explicit {
            Some(false) => Ok(false),
            _ if dim_reject => Ok(false),
            Some(true) => Ok(true),
            None => Err(HollerError::Pipeline(
                "blind reviewer response omitted boolean approved field".to_string(),
            )),
        };
    }
    Err(HollerError::Pipeline(
        "blind reviewer returned malformed JSON".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambiguous_or_malformed_review_never_approves() {
        assert!(parse_approval(r#"{"notes":"looks good"}"#).is_err());
        assert!(parse_approval("not json").is_err());
        assert!(!parse_approval(r#"{"approved":false}"#).unwrap());
        assert!(parse_approval(r#"{"approved":true}"#).unwrap());
    }
}
