use std::sync::Arc;

use tracing::{info, warn};

use crate::harness::{Harness, HollerError};
use crate::loom::{Loom, Selector};
use crate::orchestrator::Orchestrator;
use crate::types::{ChunkState, ModelId, ParagraphId, RegisterMap};

use super::coherency::CoherencyChecker;
use super::revisor::{RevisionOutcome, Revisor};
use super::stylometric::{RegisterProfiles, StylometricConfig, StylometricRevisor};

/// Configuration for the revision pipeline.
#[derive(Clone, Debug)]
pub struct RevisionPipelineConfig {
    pub coherency_check_interval: usize,
    pub max_retries: u32,
    pub author_model: ModelId,
    /// Python command for stylometric analysis. Defaults to "python".
    pub python_command: String,
    /// Max stylometric revision iterations per paragraph.
    pub stylometric_max_iterations: u32,
    /// Fraction of features in bounds to accept (0.0-1.0).
    pub stylometric_convergence: f64,
}

/// The top-level entry point for Stage 4 (Revision).
/// Processes all drafted paragraphs in story order, revising each one
/// through the appropriate LoRA, with periodic coherency checks.
///
/// When no LoRA exists for a register but a stylometric profile does,
/// falls back to measure-compare-revise loop using Claude with
/// specific stylometric feedback.
pub struct RevisionPipeline {
    revisor: Revisor,
    stylometric_revisor: Option<StylometricRevisor>,
    coherency_checker: CoherencyChecker,
    config: RevisionPipelineConfig,
}

impl RevisionPipeline {
    pub fn new(
        harness: Arc<Harness>,
        selector: Arc<dyn Selector>,
        register_map: RegisterMap,
        config: RevisionPipelineConfig,
    ) -> Self {
        let loom = Arc::new(Loom::new(Arc::clone(&harness), selector));
        let revisor = Revisor::new(loom, register_map);
        let coherency_checker =
            CoherencyChecker::new(Arc::clone(&harness), config.author_model.clone());

        Self {
            revisor,
            stylometric_revisor: None,
            coherency_checker,
            config,
        }
    }

    /// Enable stylometric revision for registers without LoRAs.
    /// Call this after construction if register profiles are available.
    pub fn with_stylometric_profiles(
        mut self,
        harness: Arc<Harness>,
        profiles: RegisterProfiles,
    ) -> Self {
        let stylo_config = StylometricConfig {
            max_iterations: self.config.stylometric_max_iterations,
            convergence_threshold: self.config.stylometric_convergence,
            python_command: self.config.python_command.clone(),
            author_model: self.config.author_model.clone(),
        };
        self.stylometric_revisor = Some(StylometricRevisor::new(harness, profiles, stylo_config));
        self
    }

    /// Execute the full revision stage in two phases:
    /// Phase 1: Generate all LoRA candidates in parallel (endpoints must be running).
    /// Phase 2: Run Opus selection in batches of 4 (local, no endpoints needed).
    /// This prevents OOM from too many concurrent Claude CLI processes.
    pub async fn execute(&self, orchestrator: &mut Orchestrator) -> Result<(), HollerError> {
        use super::revisor::CandidateSet;

        if self.config.coherency_check_interval == 0 {
            return Err(HollerError::Pipeline(
                "revision coherency_check_interval must be greater than zero".to_string(),
            ));
        }

        let all_ids = orchestrator.ledger().paragraph_ids_in_order().await?;
        let total = all_ids.len();

        info!(total_paragraphs = total, "starting revision stage");

        // Collect pending paragraphs
        let mut pending: Vec<(usize, ParagraphId)> = Vec::new();
        for (position, pid) in all_ids.iter().enumerate() {
            if let Some(cs) = orchestrator.chunk_state(pid)
                && matches!(
                    cs,
                    ChunkState::Revised { .. }
                        | ChunkState::ReRevised { .. }
                        | ChunkState::Final
                        | ChunkState::Disposable
                )
            {
                continue;
            }
            if orchestrator.is_skipped(pid) {
                continue;
            }
            pending.push((position, pid.clone()));
        }

        // === PHASE 1: Generate LoRA candidates in parallel ===
        info!(
            pending = pending.len(),
            "phase 1: generating LoRA candidates in parallel"
        );

        let mut gen_handles = Vec::new();
        for (position, pid) in &pending {
            let revisor = &self.revisor;
            let pid = pid.clone();
            let position = *position;
            let ledger = orchestrator.ledger();
            let max_retries = self.config.max_retries;

            gen_handles.push(async move {
                let mut attempts = 0u32;
                let result = loop {
                    match revisor
                        .generate_candidates(&pid, ledger, position, total)
                        .await
                    {
                        Ok(result) => break Ok(result),
                        Err(e) => {
                            attempts += 1;
                            if attempts > max_retries {
                                warn!(paragraph = %pid, error = %e,
                                    "candidate generation failed after max retries");
                                break Err(e);
                            }
                            warn!(paragraph = %pid, error = %e, attempts,
                                "candidate generation failed, retrying");
                        }
                    }
                };
                (pid, result)
            });
        }

        let gen_results = futures::future::join_all(gen_handles).await;
        let mut candidate_sets: Vec<CandidateSet> = Vec::new();
        let mut no_lora_ids: Vec<ParagraphId> = Vec::new();
        for (pid, result) in gen_results {
            match result? {
                Some(candidates) => candidate_sets.push(candidates),
                None => no_lora_ids.push(pid),
            }
        }

        info!(
            generated = candidate_sets.len(),
            skipped = pending.len() - candidate_sets.len(),
            "phase 1 complete, candidates generated"
        );

        // === PHASE 2: Opus selection in batches of 4 ===
        const SELECTION_BATCH_SIZE: usize = 4;
        info!(
            total = candidate_sets.len(),
            batch_size = SELECTION_BATCH_SIZE,
            "phase 2: running Opus selection in batches"
        );

        let mut revised_count = 0;
        let mut kept_count = 0;

        for batch in candidate_sets.chunks(SELECTION_BATCH_SIZE) {
            // Run this batch of selections concurrently
            let mut sel_handles = Vec::new();
            for cs in batch {
                let revisor = &self.revisor;
                let ledger = orchestrator.ledger();
                sel_handles.push(async move {
                    revisor
                        .select_candidate(cs, ledger)
                        .await
                        .map(|outcome| (cs.paragraph_id.clone(), outcome))
                });
            }

            let batch_results = futures::future::join_all(sel_handles).await;

            // Apply results
            for result in batch_results {
                let (pid, outcome) = result?;
                match outcome {
                    RevisionOutcome::Revised { version } => {
                        orchestrator.update_chunk(&pid, ChunkState::Revised { version })?;
                        orchestrator.record_success(&pid);
                        revised_count += 1;
                    }
                    RevisionOutcome::KeptOriginal => {
                        orchestrator.update_chunk(&pid, ChunkState::Revised { version: 1 })?;
                        orchestrator.record_success(&pid);
                        kept_count += 1;
                    }
                }
            }
        }

        // Only paragraphs explicitly reported as having no LoRA are no-op revised.
        // Backend failures above return an error and remain pending for resume.
        for pid in &no_lora_ids {
            orchestrator.update_chunk(pid, ChunkState::Revised { version: 1 })?;
            orchestrator.record_success(pid);
            kept_count += 1;
        }

        // Coherency checks
        let all_revised: Vec<ParagraphId> = pending.iter().map(|(_, pid)| pid.clone()).collect();
        for (block_index, chunk) in all_revised
            .chunks(self.config.coherency_check_interval)
            .enumerate()
        {
            self.run_coherency_check(chunk, orchestrator, block_index)
                .await?;
        }

        // Full-story coherency pass: catches duplication and repetition
        // across blocks that per-block checks can't see.
        let all_ids = orchestrator.ledger().paragraph_ids_in_order().await?;
        if all_ids.len() > 1 {
            info!("running full-story coherency check");
            let full_result = self
                .coherency_checker
                .check_full_story(&all_ids, orchestrator.ledger())
                .await?;

            if full_result.passed {
                info!("full-story coherency check passed");
            } else {
                warn!(
                    issues = full_result.issues.len(),
                    "full-story coherency check found issues, rolling back"
                );

                let rolled_back = self
                    .coherency_checker
                    .rollback_failed(&full_result.issues, orchestrator.ledger())
                    .await?;

                // Re-revise rolled-back paragraphs
                let total = all_ids.len();
                for pid in &rolled_back {
                    let position = all_ids.iter().position(|id| id == pid).unwrap_or(0);
                    match self
                        .revisor
                        .revise_paragraph(pid, orchestrator.ledger(), position, total)
                        .await
                    {
                        Ok(RevisionOutcome::Revised { version }) => {
                            orchestrator.update_chunk(pid, ChunkState::Revised { version })?;
                            info!(paragraph = %pid, "re-revised after full-story coherency failure");
                        }
                        Ok(RevisionOutcome::KeptOriginal) => {
                            orchestrator.update_chunk(pid, ChunkState::Revised { version: 1 })?;
                        }
                        Err(e) => {
                            warn!(paragraph = %pid, error = %e, "re-revision failed after full-story rollback");
                        }
                    }
                }
            }
        }

        // Save state
        orchestrator.save_state().await?;

        info!(
            revised = revised_count,
            kept = kept_count,
            "revision stage complete"
        );

        Ok(())
    }

    /// Run a coherency check on a block of paragraphs.
    /// If issues are found, roll back offending paragraphs and re-revise them.
    async fn run_coherency_check(
        &self,
        paragraph_ids: &[ParagraphId],
        orchestrator: &mut Orchestrator,
        block_index: usize,
    ) -> Result<(), HollerError> {
        let result = self
            .coherency_checker
            .check_block(paragraph_ids, orchestrator.ledger(), block_index)
            .await?;

        if result.passed {
            info!(block = block_index, "coherency check passed");
            return Ok(());
        }

        warn!(
            block = block_index,
            issues = result.issues.len(),
            "coherency check failed, rolling back"
        );

        // Roll back failed paragraphs
        let rolled_back = self
            .coherency_checker
            .rollback_failed(&result.issues, orchestrator.ledger())
            .await?;

        // Get total paragraph count for re-revision
        let all_ids = orchestrator.ledger().paragraph_ids_in_order().await?;
        let total = all_ids.len();

        // Re-revise rolled-back paragraphs
        for pid in &rolled_back {
            let position = all_ids.iter().position(|id| id == pid).unwrap_or(0);

            match self
                .revisor
                .revise_paragraph(pid, orchestrator.ledger(), position, total)
                .await
            {
                Ok(RevisionOutcome::Revised { version }) => {
                    orchestrator.update_chunk(pid, ChunkState::Revised { version })?;
                    info!(paragraph = %pid, "re-revised after coherency failure");
                }
                Ok(RevisionOutcome::KeptOriginal) => {
                    orchestrator.update_chunk(pid, ChunkState::Revised { version: 1 })?;
                    info!(paragraph = %pid, "kept original after coherency re-check");
                }
                Err(e) => {
                    warn!(
                        paragraph = %pid,
                        error = %e,
                        "re-revision failed after coherency rollback"
                    );
                    // Don't fail the whole pipeline for a re-revision failure
                }
            }
        }

        // One-shot re-check on rolled-back paragraphs
        if !rolled_back.is_empty() {
            let recheck = self
                .coherency_checker
                .check_block(&rolled_back, orchestrator.ledger(), block_index)
                .await?;

            if recheck.passed {
                info!(
                    block = block_index,
                    "coherency re-check passed after rollback"
                );
            } else {
                warn!(
                    block = block_index,
                    issues = recheck.issues.len(),
                    "coherency re-check failed after rollback; continuing without further correction"
                );
            }
        }

        Ok(())
    }
}
