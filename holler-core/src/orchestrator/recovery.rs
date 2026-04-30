use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::types::{ChunkState, ParagraphId, PipelineStage};

/// Tracks retry attempts and failures per chunk.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RecoveryState {
    /// Number of failed attempts per chunk in the current stage.
    pub attempts: HashMap<ParagraphId, u32>,
    /// Chunks that have been skipped after exceeding max retries.
    pub skipped: Vec<ParagraphId>,
    /// Error messages from failed attempts (last error per chunk).
    pub errors: HashMap<ParagraphId, String>,
}

impl RecoveryState {
    /// Record a failed attempt for a chunk. Returns true if the chunk
    /// should be skipped (exceeded max retries).
    pub fn record_failure(&mut self, id: &ParagraphId, error: &str, max_retries: u32) -> bool {
        let count = self.attempts.entry(id.clone()).or_insert(0);
        *count += 1;
        self.errors.insert(id.clone(), error.to_string());

        if *count >= max_retries {
            if !self.skipped.contains(id) {
                self.skipped.push(id.clone());
            }
            true
        } else {
            false
        }
    }

    /// Record a successful attempt: clear the failure counter.
    pub fn record_success(&mut self, id: &ParagraphId) {
        self.attempts.remove(id);
        self.errors.remove(id);
    }

    /// Whether a chunk has been skipped.
    pub fn is_skipped(&self, id: &ParagraphId) -> bool {
        self.skipped.contains(id)
    }

    /// Reset recovery state (e.g., when advancing to a new stage).
    pub fn reset(&mut self) {
        self.attempts.clear();
        self.skipped.clear();
        self.errors.clear();
    }

    /// How many times a chunk has failed in the current stage.
    pub fn failure_count(&self, id: &ParagraphId) -> u32 {
        self.attempts.get(id).copied().unwrap_or(0)
    }
}

/// Detect the current pipeline stage by examining chunk states.
/// Used for resume: reads what state the chunks are in and infers
/// which stage the pipeline should be in.
///
/// Logic (checked in order):
/// - Any `Drafted` chunk → back to `Revision` (highest priority bottleneck)
/// - Any `EditorFlagged` chunk → `TargetedRevision` (flagged chunks need work)
/// - Any `ReRevised` chunk → `BlindReview` (targeted revision is done)
/// - Any `Revised` chunk → `TestReader` (all revised, test reader hasn't run)
/// - Otherwise (all `Final`/`Disposable`) → `Complete`
pub fn detect_stage_from_chunks(chunk_states: &HashMap<ParagraphId, ChunkState>) -> PipelineStage {
    if chunk_states.is_empty() {
        return PipelineStage::Outlining;
    }

    let has_drafted = chunk_states
        .values()
        .any(|cs| matches!(cs, ChunkState::Drafted));
    let has_flagged = chunk_states
        .values()
        .any(|cs| matches!(cs, ChunkState::EditorFlagged { .. }));
    let has_rerevised = chunk_states
        .values()
        .any(|cs| matches!(cs, ChunkState::ReRevised { .. }));
    let has_revised = chunk_states
        .values()
        .any(|cs| matches!(cs, ChunkState::Revised { .. }));

    if has_drafted {
        // Some chunks haven't been revised yet — resume Revision
        PipelineStage::Revision
    } else if has_flagged {
        // No Drafted, but some flagged — resume TargetedRevision
        PipelineStage::TargetedRevision
    } else if has_rerevised {
        // All chunks are ReRevised, Revised, Final, or Disposable — past targeted revision
        PipelineStage::BlindReview
    } else if has_revised {
        // All chunks are Revised, Final, or Disposable — test reader hasn't run
        PipelineStage::TestReader
    } else {
        // All Final/Disposable
        PipelineStage::Complete
    }
}
