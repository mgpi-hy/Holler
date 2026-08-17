//! Wiring helpers for the frame-classifier sub-stage.
//!
//! The classifier runs **before** outlining begins. The entry point is
//! [`resolve_frame_for_run`], which is a thin re-export of
//! [`crate::frames::classifier::resolve_frame_for_run`] combined with a
//! helper that extracts the pitch and model from the types the runner
//! already has in scope.
//!
//! # Where to wire this in
//!
//! Inside `integration/runner.rs`, at the top of `PipelineRunner::run_outlining`,
//! add:
//!
//! ```ignore
//! use crate::integration::orchestrator::classify_and_resolve_frame;
//!
//! // … existing code …
//! async fn run_outlining(
//!     &self,
//!     orchestrator: &mut Orchestrator,
//!     run_config: &RunConfig,
//! ) -> Result<(), HollerError> {
//!     let config = orchestrator.config().clone();
//!
//!     // --- Frame classification (new sub-stage) --------------------------
//!     let _frame = classify_and_resolve_frame(
//!         run_config,
//!         orchestrator.project_dir(),
//!         Arc::clone(&self.harness),
//!         &config.models.author,
//!     )
//!     .await?;
//!     // TODO(task 22): pass `_frame` into the Outliner / downstream stages
//!     //   once RunConfig.frame field and FrameId-aware prompts land.
//!     // -------------------------------------------------------------------
//!
//!     let mut outliner = Outliner::new(…);
//!     // … rest of existing run_outlining body unchanged …
//! }
//! ```

use std::path::Path;
use std::sync::Arc;

use crate::frames::FrameId;
use crate::frames::classifier::resolve_frame_for_run;
use crate::harness::{Harness, HollerError};
use crate::integration::runner::RunConfig;
use crate::types::ModelId;

/// Classify the pitch in `run_config` and return the resolved [`FrameId`].
///
/// Reads `run_config.pitch` if that field exists (added by the other agent),
/// otherwise falls back to `run_config.premise_prompt` as the pitch text.
///
/// The `frame_override` comes from `run_config.frame` (added by the other
/// agent's `--frame` CLI flag). When the field does not yet exist this
/// function always runs classification. Once the field lands, pass it as
/// `run_config.frame` here.
///
/// See [`resolve_frame_for_run`] for the full resume / persist logic.
pub async fn classify_and_resolve_frame(
    run_config: &RunConfig,
    project_dir: &Path,
    harness: Arc<Harness>,
    model: &ModelId,
) -> Result<FrameId, HollerError> {
    // Use the dedicated pitch field if set; fall back to premise_prompt for
    // backward-compat with runs that were started before --pitch existed.
    let pitch: &str = if !run_config.pitch.is_empty() {
        &run_config.pitch
    } else {
        &run_config.premise_prompt
    };

    // frame_override comes from --frame CLI flag (bypasses classifier).
    let frame_override: Option<FrameId> = run_config.frame_override;

    resolve_frame_for_run(pitch, project_dir, frame_override, harness, model).await
}
