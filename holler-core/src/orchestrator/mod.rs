pub mod config;
pub mod recovery;
pub mod state_machine;
#[cfg(test)]
mod tests;

use std::fs;
use std::path::{Path, PathBuf};

use crate::harness::HollerError;
use crate::ledger::Ledger;
use crate::types::{ChunkState, ParagraphId, PipelineConfig, PipelineStage};

pub use config::{load_config, save_config};
pub use recovery::{RecoveryState, detect_stage_from_chunks};
pub use state_machine::{PipelineState, advance, can_advance, chunks_needing_work};

/// The pipeline controller. Manages stage transitions, chunk state,
/// disposable endings, and error recovery.
///
/// The Orchestrator doesn't execute stages itself (that's Phases 5-7).
/// It tracks state and enforces transition guards.
pub struct Orchestrator {
    ledger: Ledger,
    config: PipelineConfig,
    state: PipelineState,
    recovery: RecoveryState,
    project_dir: PathBuf,
}

impl Orchestrator {
    /// Create a new Orchestrator for a project directory.
    pub fn new(project_dir: impl Into<PathBuf>, config: PipelineConfig) -> Self {
        let project_dir = project_dir.into();
        let ledger = Ledger::new(project_dir.clone());
        Self {
            ledger,
            config,
            state: PipelineState::default(),
            recovery: RecoveryState::default(),
            project_dir,
        }
    }

    /// Initialize a new project: create directories and save initial state.
    pub async fn init_project(&mut self) -> Result<(), HollerError> {
        self.ledger.init().await?;
        self.save_state().await?;
        save_config(&self.config, &self.config_path())?;
        Ok(())
    }

    /// Resume an existing project from disk.
    pub fn resume(project_dir: impl Into<PathBuf>) -> Result<Self, HollerError> {
        let project_dir = project_dir.into();
        let config = load_config(&project_dir.join("config.ron"))?;
        let ledger = Ledger::new(project_dir.clone());

        let state = Self::load_state_from(&project_dir)?;
        let recovery = Self::load_recovery_from(&project_dir)?;

        Ok(Self {
            ledger,
            config,
            state,
            recovery,
            project_dir,
        })
    }

    /// Resume by detecting stage from chunk states in the Ledger.
    /// Use when pipeline_state.ron is missing or corrupt.
    pub async fn resume_from_ledger(project_dir: impl Into<PathBuf>) -> Result<Self, HollerError> {
        let project_dir = project_dir.into();
        let config = load_config(&project_dir.join("config.ron"))?;
        let ledger = Ledger::new(project_dir.clone());

        // Read all paragraph records and build chunk state map
        let ids = ledger.paragraph_ids_in_order().await?;
        let mut chunk_states = std::collections::HashMap::new();
        for id in &ids {
            if let Some(record) = ledger.get_paragraph(id).await? {
                // Infer ChunkState from version count and source
                let cs = infer_chunk_state(&record);
                chunk_states.insert(id.clone(), cs);
            }
        }

        let stage = detect_stage_from_chunks(&chunk_states);
        let state = PipelineState {
            stage,
            chunk_states,
        };

        Ok(Self {
            ledger,
            config,
            state,
            recovery: Self::load_recovery_from(&project_dir)?,
            project_dir,
        })
    }

    // ------- State access -------

    pub fn stage(&self) -> &PipelineStage {
        &self.state.stage
    }

    pub fn state(&self) -> &PipelineState {
        &self.state
    }

    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    pub fn project_dir(&self) -> &std::path::Path {
        &self.project_dir
    }

    pub fn recovery(&self) -> &RecoveryState {
        &self.recovery
    }

    // ------- Chunk state management -------

    /// Register a paragraph in the chunk state tracker.
    pub fn register_chunk(&mut self, id: ParagraphId, state: ChunkState) {
        self.state.chunk_states.insert(id, state);
    }

    /// Update a chunk's state.
    pub fn update_chunk(
        &mut self,
        id: &ParagraphId,
        new_state: ChunkState,
    ) -> Result<(), HollerError> {
        if !self.state.chunk_states.contains_key(id) {
            return Err(HollerError::Pipeline(format!(
                "chunk {} not registered",
                id
            )));
        }
        self.state.chunk_states.insert(id.clone(), new_state);
        Ok(())
    }

    /// Get the state of a specific chunk.
    pub fn chunk_state(&self, id: &ParagraphId) -> Option<&ChunkState> {
        self.state.chunk_states.get(id)
    }

    /// Get a snapshot of all chunk states for iteration.
    /// Returns owned data so the caller can mutate the Orchestrator during iteration.
    pub fn chunk_states_snapshot(&self) -> Vec<(ParagraphId, ChunkState)> {
        self.state
            .chunk_states
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Get all chunk IDs that still need work in the current stage.
    pub fn pending_chunks(&self) -> Vec<ParagraphId> {
        chunks_needing_work(&self.state)
    }

    // ------- Stage transitions -------

    /// Check if the pipeline can advance to the next stage.
    pub fn can_advance(&self) -> bool {
        can_advance(&self.state)
    }

    /// Advance to the next stage. Fails if guard check doesn't pass.
    pub async fn advance_stage(&mut self) -> Result<(), HollerError> {
        advance(&mut self.state)?;
        self.recovery.reset();
        self.save_state().await?;
        Ok(())
    }

    // ------- Disposable endings -------

    /// Mark the last N paragraphs as disposable before BlindReview.
    /// N comes from config.ending.disposable_paragraphs.
    pub async fn mark_disposable_endings(&mut self) -> Result<usize, HollerError> {
        let count = self.config.ending.disposable_paragraphs as usize;
        if count == 0 {
            return Ok(0);
        }

        let ids = self.ledger.paragraph_ids_in_order().await?;
        let total = ids.len();
        if total == 0 {
            return Ok(0);
        }

        let start = total.saturating_sub(count);
        let mut marked = 0;

        for id in &ids[start..] {
            if let Some(mut record) = self.ledger.get_paragraph(id).await? {
                record.is_disposable = true;
                self.ledger.save_paragraph(&record).await?;
                self.state
                    .chunk_states
                    .insert(id.clone(), ChunkState::Disposable);
                marked += 1;
            }
        }

        self.save_state().await?;
        Ok(marked)
    }

    // ------- Error recovery -------

    /// Record a chunk failure. Returns true if chunk was skipped (exceeded retries).
    pub fn record_failure(&mut self, id: &ParagraphId, error: &str, max_retries: u32) -> bool {
        self.recovery.record_failure(id, error, max_retries)
    }

    /// Record and durably checkpoint a failure before returning control.
    pub async fn record_failure_and_save(
        &mut self,
        id: &ParagraphId,
        error: &str,
        max_retries: u32,
    ) -> Result<bool, HollerError> {
        let skipped = self.record_failure(id, error, max_retries);
        self.save_state().await?;
        Ok(skipped)
    }

    /// Record a chunk success.
    pub fn record_success(&mut self, id: &ParagraphId) {
        self.recovery.record_success(id);
    }

    /// Reconcile paragraph records written before an interrupted state checkpoint.
    /// Returns the number of ledger paragraphs added to pipeline state.
    pub async fn reconcile_chunks_from_ledger(&mut self) -> Result<usize, HollerError> {
        let ids = self.ledger.paragraph_ids_in_order().await?;
        let mut added = 0;
        for id in ids {
            if self.state.chunk_states.contains_key(&id) {
                continue;
            }
            if let Some(record) = self.ledger.get_paragraph(&id).await? {
                self.state
                    .chunk_states
                    .insert(id, infer_chunk_state(&record));
                added += 1;
            }
        }
        if added > 0 {
            self.save_state().await?;
        }
        Ok(added)
    }

    /// Whether a chunk has been skipped due to repeated failures.
    pub fn is_skipped(&self, id: &ParagraphId) -> bool {
        self.recovery.is_skipped(id)
    }

    // ------- Issue reconstruction -------

    /// Reconstruct aggregated issues from EditorFlagged chunk states.
    /// Used by the runner to pass issues to targeted revision.
    pub fn collect_flagged_issues(&self) -> Vec<crate::editor::aggregator::AggregatedIssue> {
        use crate::editor::aggregator::AggregatedIssue;
        use crate::types::{ChunkState, Severity};

        match self.load_aggregated_issues() {
            Ok(issues) if !issues.is_empty() => return issues,
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "failed to load persisted editor issues; falling back to chunk-state reconstruction"
                );
            }
        }

        let mut issue_map: std::collections::HashMap<
            crate::types::IssueId,
            Vec<crate::types::ParagraphId>,
        > = std::collections::HashMap::new();

        for (pid, cs) in &self.state.chunk_states {
            if let ChunkState::EditorFlagged { issues } = cs {
                for issue_id in issues {
                    issue_map
                        .entry(issue_id.clone())
                        .or_default()
                        .push(pid.clone());
                }
            }
        }

        issue_map
            .into_iter()
            .map(|(id, paragraphs)| AggregatedIssue {
                id,
                paragraphs,
                description: "reconstructed from chunk state".to_string(),
                severity: Severity::Major,
                is_structural: true,
                agreement_count: 1,
            })
            .collect()
    }

    // ------- Status -------

    /// Summary of the current pipeline status.
    pub fn status_summary(&self) -> PipelineStatus {
        let total = self.state.chunk_states.len();
        let pending = self.pending_chunks().len();
        let skipped = self.recovery.skipped.len();

        PipelineStatus {
            stage: self.state.stage.clone(),
            total_chunks: total,
            pending_chunks: pending,
            skipped_chunks: skipped,
            complete: self.state.stage == PipelineStage::Complete,
        }
    }

    // ------- Persistence -------

    fn state_path(&self) -> PathBuf {
        self.project_dir.join("pipeline_state.ron")
    }

    fn recovery_path(&self) -> PathBuf {
        self.project_dir.join("recovery_state.ron")
    }

    fn editor_issues_path(&self) -> PathBuf {
        self.project_dir.join("editor_issues.ron")
    }

    fn config_path(&self) -> PathBuf {
        self.project_dir.join("config.ron")
    }

    pub async fn save_state(&self) -> Result<(), HollerError> {
        let pretty = ron::ser::PrettyConfig::default()
            .struct_names(true)
            .enumerate_arrays(true);

        let state_ron = ron::ser::to_string_pretty(&self.state, pretty.clone())?;
        crate::ledger::atomic_write(&self.state_path(), &state_ron).await?;

        let recovery_ron = ron::ser::to_string_pretty(&self.recovery, pretty)?;
        crate::ledger::atomic_write(&self.recovery_path(), &recovery_ron).await?;

        Ok(())
    }

    pub async fn save_aggregated_issues(
        &self,
        issues: &[crate::editor::aggregator::AggregatedIssue],
    ) -> Result<(), HollerError> {
        let pretty = ron::ser::PrettyConfig::default()
            .struct_names(true)
            .enumerate_arrays(true);
        let issues_ron = ron::ser::to_string_pretty(issues, pretty)?;
        crate::ledger::atomic_write(&self.editor_issues_path(), &issues_ron).await?;

        // Also write a human-readable markdown report alongside the .ron
        // so the editor can scan findings without parsing RON.
        let paragraph_ids = self.ledger.paragraph_ids_in_order().await.ok();
        let report = crate::editor::report::render_report(issues, paragraph_ids.as_deref());
        crate::ledger::atomic_write(&self.editor_report_path(), &report).await?;
        Ok(())
    }

    /// Load the most recent aggregated issues from disk. Returns an empty
    /// vec if none have been written yet. Public so `holler export
    /// --with-issues` can surface them.
    pub fn load_aggregated_issues(
        &self,
    ) -> Result<Vec<crate::editor::aggregator::AggregatedIssue>, HollerError> {
        let path = self.editor_issues_path();
        if !path.exists() {
            return Ok(Vec::new());
        }

        let raw = fs::read_to_string(&path)?;
        let issues = ron::from_str(&raw)?;
        Ok(issues)
    }

    fn editor_report_path(&self) -> PathBuf {
        self.project_dir.join("editor_report.md")
    }

    fn load_state_from(project_dir: &Path) -> Result<PipelineState, HollerError> {
        let path = project_dir.join("pipeline_state.ron");
        if !path.exists() {
            return Ok(PipelineState::default());
        }
        let raw = fs::read_to_string(&path)?;
        let state: PipelineState = ron::from_str(&raw)?;
        Ok(state)
    }

    fn load_recovery_from(project_dir: &Path) -> Result<RecoveryState, HollerError> {
        let path = project_dir.join("recovery_state.ron");
        if !path.exists() {
            return Ok(RecoveryState::default());
        }
        let raw = fs::read_to_string(&path)?;
        let recovery: RecoveryState = ron::from_str(&raw)?;
        Ok(recovery)
    }
}

/// Summary of pipeline status for display.
#[derive(Clone, Debug)]
pub struct PipelineStatus {
    pub stage: PipelineStage,
    pub total_chunks: usize,
    pub pending_chunks: usize,
    pub skipped_chunks: usize,
    pub complete: bool,
}

/// Infer a ChunkState from a ParagraphRecord's version history.
fn infer_chunk_state(record: &crate::types::ParagraphRecord) -> ChunkState {
    use crate::types::VersionSource;

    if record.is_disposable {
        return ChunkState::Disposable;
    }

    // Look at the latest version's source
    if let Some(latest) = record.versions.iter().max_by_key(|v| v.number) {
        match &latest.source {
            VersionSource::Drafted => ChunkState::Drafted,
            VersionSource::Revised { .. } => ChunkState::Revised {
                version: latest.number,
            },
            VersionSource::EditorRewrite => ChunkState::Revised {
                version: latest.number,
            },
            VersionSource::Rollback { from_version } => {
                // Look up the target version to determine its origin
                if let Some(target) = record.versions.iter().find(|v| v.number == *from_version) {
                    match &target.source {
                        VersionSource::Drafted => ChunkState::Drafted,
                        _ => ChunkState::Revised {
                            version: *from_version,
                        },
                    }
                } else {
                    // from_version not found — defensive fallback
                    ChunkState::Drafted
                }
            }
        }
    } else {
        ChunkState::Drafted
    }
}
