use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::harness::HollerError;
use crate::types::{ChunkState, ParagraphId, PipelineStage};

/// Persistent pipeline state: current stage + per-chunk state tracking.
/// Serialized to pipeline_state.ron in the project directory.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineState {
    pub stage: PipelineStage,
    pub chunk_states: HashMap<ParagraphId, ChunkState>,
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            stage: PipelineStage::Outlining,
            chunk_states: HashMap::new(),
        }
    }
}

impl PipelineStage {
    /// The next stage in the pipeline, or None if already Complete.
    pub fn next(&self) -> Option<PipelineStage> {
        match self {
            PipelineStage::Outlining => Some(PipelineStage::StoryMapConstruction),
            PipelineStage::StoryMapConstruction => Some(PipelineStage::Drafting),
            PipelineStage::Drafting => Some(PipelineStage::Revision),
            PipelineStage::Revision => Some(PipelineStage::TestReader),
            PipelineStage::TestReader => Some(PipelineStage::TargetedRevision),
            PipelineStage::TargetedRevision => Some(PipelineStage::BlindReview),
            PipelineStage::BlindReview => Some(PipelineStage::Complete),
            PipelineStage::Complete => None,
        }
    }

    /// The numeric index of this stage (0-7), useful for ordering.
    pub fn index(&self) -> u32 {
        match self {
            PipelineStage::Outlining => 0,
            PipelineStage::StoryMapConstruction => 1,
            PipelineStage::Drafting => 2,
            PipelineStage::Revision => 3,
            PipelineStage::TestReader => 4,
            PipelineStage::TargetedRevision => 5,
            PipelineStage::BlindReview => 6,
            PipelineStage::Complete => 7,
        }
    }
}

/// Check whether a chunk's current state satisfies the exit criteria for a given stage.
/// A stage can only advance when ALL chunks pass this check.
pub fn chunk_meets_exit_criteria(stage: &PipelineStage, chunk: &ChunkState) -> bool {
    match stage {
        // Pre-drafting stages: no chunk-level criteria (checked via story map existence)
        PipelineStage::Outlining | PipelineStage::StoryMapConstruction => true,

        // After Drafting: everything must be at least Drafted.
        // All ChunkState variants imply the chunk exists and was drafted.
        PipelineStage::Drafting => true,

        // After Revision: must be Revised or beyond
        PipelineStage::Revision => matches!(
            chunk,
            ChunkState::Revised { .. }
                | ChunkState::EditorFlagged { .. }
                | ChunkState::ReRevised { .. }
                | ChunkState::Final
                | ChunkState::Disposable
        ),

        // After TestReader: chunks are either still Revised (no issues) or EditorFlagged
        // Both are valid exit states
        PipelineStage::TestReader => matches!(
            chunk,
            ChunkState::Revised { .. }
                | ChunkState::EditorFlagged { .. }
                | ChunkState::ReRevised { .. }
                | ChunkState::Final
                | ChunkState::Disposable
        ),

        // After TargetedRevision: flagged chunks must be ReRevised or Final
        PipelineStage::TargetedRevision => matches!(
            chunk,
            ChunkState::Revised { .. }
                | ChunkState::ReRevised { .. }
                | ChunkState::Final
                | ChunkState::Disposable
        ),

        // After BlindReview: everything must be Final or Disposable
        PipelineStage::BlindReview | PipelineStage::Complete => {
            matches!(chunk, ChunkState::Final | ChunkState::Disposable)
        }
    }
}

/// Check whether all chunks meet exit criteria for the current stage.
pub fn can_advance(state: &PipelineState) -> bool {
    if state.stage == PipelineStage::Complete {
        return false;
    }

    // Pre-drafting stages have no chunks to check
    if state.chunk_states.is_empty() {
        return matches!(
            state.stage,
            PipelineStage::Outlining | PipelineStage::StoryMapConstruction
        );
    }

    state
        .chunk_states
        .values()
        .all(|cs| chunk_meets_exit_criteria(&state.stage, cs))
}

/// Advance the pipeline to the next stage. Returns error if guard fails.
pub fn advance(state: &mut PipelineState) -> Result<(), HollerError> {
    if !can_advance(state) {
        return Err(HollerError::Pipeline(format!(
            "cannot advance from {:?}: not all chunks meet exit criteria",
            state.stage
        )));
    }

    match state.stage.next() {
        Some(next) => {
            state.stage = next;
            Ok(())
        }
        None => Err(HollerError::Pipeline(
            "pipeline is already complete".to_string(),
        )),
    }
}

/// Get all paragraph IDs that still need processing in the current stage.
/// Returns chunks that DON'T yet meet exit criteria.
pub fn chunks_needing_work(state: &PipelineState) -> Vec<ParagraphId> {
    state
        .chunk_states
        .iter()
        .filter(|(_, cs)| !chunk_meets_exit_criteria(&state.stage, cs))
        .map(|(id, _)| id.clone())
        .collect()
}
