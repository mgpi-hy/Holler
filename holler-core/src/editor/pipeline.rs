use std::sync::Arc;

use tracing::{info, warn};

use crate::harness::{Harness, HollerError};
use crate::orchestrator::Orchestrator;
use crate::types::{ChunkState, IssueId, ModelId, ParagraphId, ReaderFeedback};

use crate::frames::ClimaxMode;

use super::aggregator::{AggregatedIssue, aggregate_feedback};
use super::artifacts::run_artifact_check;
use super::ending_reviewer::run_ending_review;
use super::lexical::run_lexical_audit;
use super::plot_coherence::run_plot_coherence;
use super::targeted::{EditOutcome, TargetedEditor};
use super::test_reader::TestReaderPass;

/// Configuration for the editor pipeline.
#[derive(Clone, Debug)]
pub struct EditorPipelineConfig {
    pub reader_models: Vec<ModelId>,
    pub author_model: ModelId,
    pub max_targeted_loops: u32,
}

/// The top-level entry point for Stages 5+6 (TestReader + TargetedRevision).
pub struct EditorPipeline {
    harness: Arc<Harness>,
    test_reader: TestReaderPass,
    targeted_editor: TargetedEditor,
    config: EditorPipelineConfig,
}

impl EditorPipeline {
    pub fn new(harness: Arc<Harness>, config: EditorPipelineConfig) -> Self {
        let test_reader = TestReaderPass::new(Arc::clone(&harness), config.reader_models.clone());
        let targeted_editor = TargetedEditor::new(
            Arc::clone(&harness),
            config.author_model.clone(),
            config.max_targeted_loops,
        );

        Self {
            harness,
            test_reader,
            targeted_editor,
            config,
        }
    }

    /// Execute Stage 5 (Test Reader + auxiliary editor passes).
    ///
    /// Runs four editor-equivalent passes whose findings all flow through
    /// the same aggregator and TargetedRevision path:
    ///   - Test readers (standard Sonnet prose review)
    ///   - Ending reviewer (Sonnet, scoped to the final passage)
    ///   - Artifact checker (regex/diff; catches drafter bugs)
    ///   - Lexical audit (n-gram / phrase-template / dropped-plant detection)
    pub async fn run_test_reader(
        &self,
        orchestrator: &mut Orchestrator,
    ) -> Result<Vec<AggregatedIssue>, HollerError> {
        info!("starting test reader pass (Stage 5)");

        // Run all four passes concurrently where possible. API-bound
        // (test readers, ending reviewer) overlap with CPU-bound
        // (artifact check, lexical audit).
        let ledger = orchestrator.ledger();

        let readers_fut = self.test_reader.run(ledger);
        let artifacts_fut = run_artifact_check(ledger);
        let lexical_fut = run_lexical_audit(ledger);

        // Ending reviewer uses first reader model if available, else author model.
        let ending_model = self
            .config
            .reader_models
            .first()
            .cloned()
            .unwrap_or_else(|| self.config.author_model.clone());
        let ending_fut = run_ending_review(ledger, Arc::clone(&self.harness), &ending_model);

        // Plot coherence reuses the same judge model. Skips cleanly if
        // the story map has no plot_scaffold (pre-rework runs).
        // Frame-specific climax_mode is threaded in by the orchestrator
        // layer; the pipeline defaults to PhysicalAction (Bebop) here.
        let coherence_fut = run_plot_coherence(
            ledger,
            Arc::clone(&self.harness),
            &ending_model,
            ClimaxMode::PhysicalAction,
        );

        let (readers_res, artifacts_res, lexical_res, ending_res, coherence_res) = tokio::join!(
            readers_fut,
            artifacts_fut,
            lexical_fut,
            ending_fut,
            coherence_fut
        );

        let mut feedbacks: Vec<ReaderFeedback> = Vec::new();

        match readers_res {
            Ok(fb) => {
                info!(count = fb.len(), "test reader feedback collected");
                feedbacks.extend(fb);
            }
            Err(e) => warn!(error = %e, "test reader pass failed; continuing"),
        }

        match artifacts_res {
            Ok(fb) => {
                info!(
                    issues = fb.structural_issues.len(),
                    "artifact check complete"
                );
                feedbacks.push(fb);
            }
            Err(e) => warn!(error = %e, "artifact check failed; continuing"),
        }

        match lexical_res {
            Ok(fb) => {
                info!(
                    issues = fb.structural_issues.len(),
                    "lexical audit complete"
                );
                feedbacks.push(fb);
            }
            Err(e) => warn!(error = %e, "lexical audit failed; continuing"),
        }

        match ending_res {
            Ok(fb) => {
                info!(
                    issues = fb.structural_issues.len(),
                    rating = fb.overall_rating,
                    "ending review complete"
                );
                feedbacks.push(fb);
            }
            Err(e) => warn!(error = %e, "ending reviewer failed; continuing"),
        }

        match coherence_res {
            Ok(fb) => {
                info!(
                    issues = fb.structural_issues.len(),
                    rating = fb.overall_rating,
                    "plot coherence complete"
                );
                feedbacks.push(fb);
            }
            Err(e) => warn!(error = %e, "plot coherence failed; continuing"),
        }

        if feedbacks.is_empty() {
            warn!("no editor feedback received from any pass");
            return Ok(Vec::new());
        }

        let aggregated = aggregate_feedback(&feedbacks);
        orchestrator.save_aggregated_issues(&aggregated).await?;

        info!(
            readers = feedbacks.len(),
            issues = aggregated.len(),
            "test reader feedback aggregated"
        );

        // Flag paragraphs with issues. Multiple issues may target the same
        // paragraph (e.g., ending reviewer + lexical audit both flagging a
        // trailing paragraph); merge issue IDs instead of overwriting.
        for issue in &aggregated {
            for pid in &issue.paragraphs {
                let Some(cs) = orchestrator.chunk_state(pid) else {
                    continue;
                };
                let flagged_ids: Vec<IssueId> = match &cs {
                    ChunkState::Revised { .. } => vec![issue.id.clone()],
                    ChunkState::EditorFlagged { issues } => {
                        let mut merged = issues.clone();
                        if !merged.iter().any(|id| id.0 == issue.id.0) {
                            merged.push(issue.id.clone());
                        }
                        merged
                    }
                    _ => continue,
                };
                orchestrator.update_chunk(
                    pid,
                    ChunkState::EditorFlagged {
                        issues: flagged_ids,
                    },
                )?;
            }
        }

        orchestrator.save_state().await?;
        Ok(aggregated)
    }

    /// Execute Stage 6 (Targeted Revision): process aggregated issues,
    /// rewrite structural problems, flag prose issues for re-revision.
    /// Max 2 loops (configurable), then ship.
    pub async fn run_targeted_revision(
        &self,
        issues: &[AggregatedIssue],
        orchestrator: &mut Orchestrator,
    ) -> Result<(), HollerError> {
        info!(
            issues = issues.len(),
            max_loops = self.config.max_targeted_loops,
            "starting targeted revision (Stage 6)"
        );

        let mut current_issues = issues.to_vec();

        for loop_num in 0..self.config.max_targeted_loops {
            if current_issues.is_empty() {
                info!("no remaining issues, targeted revision complete");
                break;
            }

            info!(
                loop_num = loop_num + 1,
                issues = current_issues.len(),
                "targeted revision loop"
            );

            let outcomes = self
                .targeted_editor
                .process_issues(&current_issues, orchestrator.ledger())
                .await?;

            // Update chunk states based on outcomes
            let mut re_revision_ids: Vec<ParagraphId> = Vec::new();

            for outcome in &outcomes {
                match outcome {
                    EditOutcome::Rewritten { paragraph_ids } => {
                        for pid in paragraph_ids {
                            // Mark as ReRevised
                            let record = orchestrator.ledger().get_paragraph(pid).await?;
                            let version = record.map(|r| r.current_version).unwrap_or(1);
                            orchestrator.update_chunk(
                                pid,
                                ChunkState::ReRevised {
                                    version,
                                    loop_count: (loop_num + 1) as u8,
                                },
                            )?;
                        }
                    }
                    EditOutcome::FlaggedForReRevision { paragraph_ids } => {
                        re_revision_ids.extend(paragraph_ids.clone());
                    }
                    EditOutcome::Skipped => {}
                }
            }

            // For prose issues flagged for re-revision, mark them as ReRevised
            // (they'd go back through the Revisor in a full pipeline run,
            // but for now we mark them as handled after max loops)
            for pid in &re_revision_ids {
                let record = orchestrator.ledger().get_paragraph(pid).await?;
                let version = record.map(|r| r.current_version).unwrap_or(1);
                orchestrator.update_chunk(
                    pid,
                    ChunkState::ReRevised {
                        version,
                        loop_count: (loop_num + 1) as u8,
                    },
                )?;
            }

            // For the next loop, only keep issues that weren't resolved
            // (In practice, all issues get one pass. A second loop would
            // re-run the test reader, which we don't do here. The max_loops
            // config is for future use.)
            current_issues.clear();
        }

        // Promote any remaining EditorFlagged chunks to ReRevised.
        // These weren't successfully rewritten but we gave them a shot;
        // keeping them EditorFlagged blocks the pipeline from advancing.
        for (pid, cs) in orchestrator.chunk_states_snapshot() {
            if matches!(cs, ChunkState::EditorFlagged { .. }) {
                let record = orchestrator.ledger().get_paragraph(&pid).await?;
                let version = record.map(|r| r.current_version).unwrap_or(1);
                orchestrator.update_chunk(
                    &pid,
                    ChunkState::ReRevised {
                        version,
                        loop_count: self.config.max_targeted_loops as u8,
                    },
                )?;
                warn!(
                    paragraph = %pid,
                    "promoted unresolved EditorFlagged to ReRevised"
                );
            }
        }

        orchestrator.save_state().await?;

        info!("targeted revision complete");
        Ok(())
    }
}
