use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::harness::{Harness, HollerError};
use crate::loom::Selector;
use crate::orchestrator::Orchestrator;
use crate::types::{BeatTemplate, PacingProfile, PipelineStage, RegisterMap};

use crate::drafting::pipeline::DraftingPipeline;
use crate::drafting::types::DraftingConfig;
use crate::editor::pipeline::{EditorPipeline, EditorPipelineConfig};
use crate::integration::blind_review::BlindReview;
use crate::integration::outliner::Outliner;
use crate::revision::pipeline::{RevisionPipeline, RevisionPipelineConfig};
use crate::revision::stylometric::RegisterProfiles;

/// Full pipeline runner. Wires all stages into the Orchestrator state machine
/// and runs them in sequence, respecting the current stage for resume.
pub struct PipelineRunner {
    harness: Arc<Harness>,
    selector: Arc<dyn Selector>,
    register_map: RegisterMap,
}

/// Configuration for a full pipeline run.
/// Persisted to the project directory so resume works without
/// re-specifying the premise.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunConfig {
    pub premise_prompt: String,
    pub target_length: u32,
    pub registers: Vec<String>,
    /// Path to a pacing profile JSON (from holler_ml pacing clustering).
    /// When set, the outliner constrains scene planning to match this pacing shape.
    #[serde(default)]
    pub pacing_profile_path: Option<String>,
    /// Path to a beat template JSON (from holler_ml beat extraction).
    /// When set, the outliner plans scenes to hit specific narrative beats at target positions.
    #[serde(default)]
    pub beat_template_path: Option<String>,
    /// When true, the Revision stage (LoRA pass) is skipped and the orchestrator
    /// advances without running it. Paragraphs remain in Drafted state.
    #[serde(default)]
    pub skip_revision: bool,
    /// When true, the TargetedRevision stage is skipped.
    #[serde(default)]
    pub skip_targeted_revision: bool,
    /// Single-sentence Twilight-Zone-style pitch the genre classifier will route to a frame.
    #[serde(default)]
    pub pitch: String,
    /// If Some, classifier is skipped and this frame is used directly.
    /// If None, classifier runs at outlining-startup time.
    #[serde(default)]
    pub frame_override: Option<crate::frames::FrameId>,
    /// Resolved frame after classifier (or override). Persisted across resume.
    #[serde(default)]
    pub frame: crate::frames::FrameId,
}

impl RunConfig {
    pub fn save(&self, project_dir: &Path) -> Result<(), HollerError> {
        let path = project_dir.join("run_config.ron");
        let pretty = ron::ser::PrettyConfig::default()
            .struct_names(true)
            .enumerate_arrays(true);
        let serialized = ron::ser::to_string_pretty(self, pretty)?;
        std::fs::write(&path, serialized)?;
        info!(path = %path.display(), "saved run config");
        Ok(())
    }

    pub fn load(project_dir: &Path) -> Result<Self, HollerError> {
        let path = project_dir.join("run_config.ron");
        let raw = std::fs::read_to_string(&path)?;
        let config: Self = ron::from_str(&raw)?;
        Ok(config)
    }
}

impl PipelineRunner {
    pub fn new(
        harness: Arc<Harness>,
        selector: Arc<dyn Selector>,
        register_map: RegisterMap,
    ) -> Self {
        Self {
            harness,
            selector,
            register_map,
        }
    }

    /// Run the full pipeline from the current stage to completion.
    /// Resumes from wherever the Orchestrator left off.
    pub async fn run(
        &self,
        orchestrator: &mut Orchestrator,
        run_config: &RunConfig,
    ) -> Result<(), HollerError> {
        loop {
            let stage = orchestrator.stage().clone();
            info!(stage = ?stage, "executing stage");

            match stage {
                PipelineStage::Outlining => {
                    self.run_outlining(orchestrator, run_config).await?;
                    orchestrator.advance_stage().await?;
                }
                PipelineStage::StoryMapConstruction => {
                    // Story map is constructed as part of outlining.
                    // This stage just validates the map exists.
                    let has_map = orchestrator.ledger().load_story_map().await?.is_some();
                    if !has_map {
                        return Err(HollerError::Pipeline(
                            "no story map found after outlining".to_string(),
                        ));
                    }
                    orchestrator.advance_stage().await?;
                }
                PipelineStage::Drafting => {
                    self.run_drafting(orchestrator).await?;
                    orchestrator.advance_stage().await?;
                }
                PipelineStage::Revision => {
                    if run_config.skip_revision {
                        info!("skip_revision=true; promoting Drafted chunks to Revised and advancing");
                        Self::promote_drafted_to_revised(orchestrator)?;
                        orchestrator.advance_stage().await?;
                    } else {
                        self.run_revision(orchestrator).await?;
                        orchestrator.advance_stage().await?;
                    }
                }
                PipelineStage::TestReader => {
                    let _issues = self.run_test_reader(orchestrator).await?;
                    orchestrator.advance_stage().await?;
                    // Carry issues forward into targeted revision
                    // (stored in chunk states as EditorFlagged)
                }
                PipelineStage::TargetedRevision => {
                    if run_config.skip_targeted_revision {
                        info!("skip_targeted_revision=true; clearing EditorFlagged and advancing");
                        Self::clear_editor_flagged(orchestrator)?;
                        orchestrator.advance_stage().await?;
                    } else {
                        self.run_targeted_revision(orchestrator).await?;
                        orchestrator.advance_stage().await?;
                    }
                }
                PipelineStage::BlindReview => {
                    self.run_blind_review(orchestrator).await?;
                    orchestrator.advance_stage().await?;
                }
                PipelineStage::Complete => {
                    // Build and write the full submission packet:
                    // story.txt (scene-break-aware), system_card.md, and
                    // submission.md (story + card together). Pulls from
                    // story_map, frame_decision.json, and blind_review.json.
                    match crate::integration::submission::SubmissionPacket::build(orchestrator).await {
                        Ok(packet) => {
                            if let Err(e) = packet.write_all(orchestrator.project_dir()).await {
                                warn!(error = %e, "failed to write submission packet");
                            }
                        }
                        Err(e) => warn!(error = %e, "failed to build submission packet"),
                    }
                    info!("pipeline complete");
                    break;
                }
            }
        }

        Ok(())
    }

    /// Run a single stage and stop. For `holler run-stage <stage>`.
    /// Validates that the orchestrator is at the requested stage.
    pub async fn run_single_stage(
        &self,
        orchestrator: &mut Orchestrator,
        run_config: &RunConfig,
        target_stage: &PipelineStage,
    ) -> Result<(), HollerError> {
        let current = orchestrator.stage().clone();
        if &current != target_stage {
            return Err(HollerError::Pipeline(format!(
                "requested stage {:?} but orchestrator is at {:?}",
                target_stage, current
            )));
        }

        info!(stage = ?current, "executing single stage");

        match current {
            PipelineStage::Outlining => {
                self.run_outlining(orchestrator, run_config).await?;
                orchestrator.advance_stage().await?;
            }
            PipelineStage::StoryMapConstruction => {
                let has_map = orchestrator.ledger().load_story_map().await?.is_some();
                if !has_map {
                    return Err(HollerError::Pipeline(
                        "no story map found after outlining".to_string(),
                    ));
                }
                orchestrator.advance_stage().await?;
            }
            PipelineStage::Drafting => {
                self.run_drafting(orchestrator).await?;
                orchestrator.advance_stage().await?;
            }
            PipelineStage::Revision => {
                if run_config.skip_revision {
                    info!("skip_revision=true; promoting Drafted chunks to Revised and advancing");
                    Self::promote_drafted_to_revised(orchestrator)?;
                    orchestrator.advance_stage().await?;
                } else {
                    self.run_revision(orchestrator).await?;
                    orchestrator.advance_stage().await?;
                }
            }
            PipelineStage::TestReader => {
                let _issues = self.run_test_reader(orchestrator).await?;
                orchestrator.advance_stage().await?;
            }
            PipelineStage::TargetedRevision => {
                if run_config.skip_targeted_revision {
                    info!("skip_targeted_revision=true; clearing EditorFlagged and advancing");
                    Self::clear_editor_flagged(orchestrator)?;
                    orchestrator.advance_stage().await?;
                } else {
                    self.run_targeted_revision(orchestrator).await?;
                    orchestrator.advance_stage().await?;
                }
            }
            PipelineStage::BlindReview => {
                self.run_blind_review(orchestrator).await?;
                orchestrator.advance_stage().await?;
            }
            PipelineStage::Complete => {
                info!("pipeline already complete");
            }
        }

        Ok(())
    }

    async fn run_outlining(
        &self,
        orchestrator: &mut Orchestrator,
        run_config: &RunConfig,
    ) -> Result<(), HollerError> {
        use crate::integration::orchestrator::classify_and_resolve_frame;

        let config = orchestrator.config().clone();

        // --- Frame classification (pre-outlining sub-stage) ------------------
        let frame = classify_and_resolve_frame(
            run_config,
            orchestrator.project_dir(),
            Arc::clone(&self.harness),
            &config.models.author,
        )
        .await?;
        // ---------------------------------------------------------------------

        let mut outliner = Outliner::new(
            Arc::clone(&self.harness),
            Arc::clone(&self.selector),
            config.models.author.clone(),
            config.loom.outline_candidates as usize,
        )
        .with_frame(frame);

        // Load optional pacing profile
        if let Some(ref path) = run_config.pacing_profile_path {
            match Self::load_json_file::<PacingProfile>(path) {
                Ok(profile) => {
                    Self::check_schema_version(
                        profile.schema_version,
                        path,
                        "pacing profile",
                    );
                    info!(source = %profile.source_cluster, targets = profile.targets.len(), "loaded pacing profile");
                    outliner = outliner.with_pacing_profile(profile);
                }
                Err(e) => {
                    warn!(error = %e, path = %path, "failed to load pacing profile, proceeding without");
                }
            }
        }

        // Load optional beat template
        if let Some(ref path) = run_config.beat_template_path {
            match Self::load_json_file::<BeatTemplate>(path) {
                Ok(template) => {
                    Self::check_schema_version(
                        template.schema_version,
                        path,
                        "beat template",
                    );
                    info!(source = %template.source_cluster, beats = template.beats.len(), "loaded beat template");
                    outliner = outliner.with_beat_template(template);
                }
                Err(e) => {
                    warn!(error = %e, path = %path, "failed to load beat template, proceeding without");
                }
            }
        }

        let story_map = outliner
            .generate_outline(
                &run_config.premise_prompt,
                run_config.target_length,
                &run_config.registers,
            )
            .await?;

        orchestrator.ledger().save_story_map(&story_map).await?;
        orchestrator.save_state().await?;

        info!(
            scenes = story_map.scenes.len(),
            characters = story_map.characters.len(),
            "outlining complete"
        );

        Ok(())
    }

    /// Load a JSON file and deserialize it. Used for pacing profiles and beat templates.
    fn load_json_file<T: serde::de::DeserializeOwned>(path: &str) -> Result<T, HollerError> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| HollerError::Pipeline(format!("reading {}: {}", path, e)))?;
        let value: T = serde_json::from_str(&raw)
            .map_err(|e| HollerError::Pipeline(format!("parsing {}: {}", path, e)))?;
        Ok(value)
    }

    /// For skip_revision: transition every Drafted chunk to Revised{version:1}
    /// (a no-op "revision" so the stage's exit criteria pass). Leaves
    /// non-Drafted chunks alone.
    fn promote_drafted_to_revised(orchestrator: &mut Orchestrator) -> Result<(), HollerError> {
        use crate::types::ChunkState;
        let snapshot = orchestrator.chunk_states_snapshot();
        for (id, cs) in snapshot {
            if matches!(cs, ChunkState::Drafted) {
                orchestrator.update_chunk(&id, ChunkState::Revised { version: 1 })?;
            }
        }
        Ok(())
    }

    /// For skip_targeted_revision: transition any EditorFlagged chunks to
    /// ReRevised{version:1, loop_count:0} so the stage's exit criteria pass.
    /// Leaves already-valid chunks (Revised/ReRevised/Final/Disposable) alone.
    fn clear_editor_flagged(orchestrator: &mut Orchestrator) -> Result<(), HollerError> {
        use crate::types::ChunkState;
        let snapshot = orchestrator.chunk_states_snapshot();
        for (id, cs) in snapshot {
            if matches!(cs, ChunkState::EditorFlagged { .. }) {
                orchestrator.update_chunk(
                    &id,
                    ChunkState::ReRevised {
                        version: 1,
                        loop_count: 0,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Compare a loaded file's schema_version against the current expected
    /// version. Warns on mismatch but does not fail: loading proceeds so the
    /// pipeline keeps moving, and the warning surfaces the drift.
    fn check_schema_version(loaded: u32, path: &str, kind: &str) {
        use crate::types::HOLLER_ML_SCHEMA_VERSION;
        if loaded == 0 {
            warn!(
                path = %path,
                kind,
                expected = HOLLER_ML_SCHEMA_VERSION,
                "loaded {} has no schema_version field (pre-versioning); regenerate via holler_ml for version checking",
                kind
            );
        } else if loaded != HOLLER_ML_SCHEMA_VERSION {
            warn!(
                path = %path,
                kind,
                loaded,
                expected = HOLLER_ML_SCHEMA_VERSION,
                "schema_version mismatch; holler_ml output was generated by a different pipeline version"
            );
        }
    }

    async fn run_drafting(&self, orchestrator: &mut Orchestrator) -> Result<(), HollerError> {
        let config = orchestrator.config().clone();
        let mut drafting_config = DraftingConfig::from_pipeline_config(&config);

        // Load stylometric register profiles. Tries project-local first
        // (so a project can override globally) then falls back to CWD
        // (where the repo-root register_profiles.ron lives when holler is
        // invoked from the repo root). Gives the drafter concrete
        // per-register feature targets rather than just a register name.
        let profiles_path = {
            let project_local = orchestrator.project_dir().join("register_profiles.ron");
            if project_local.exists() {
                Some(project_local)
            } else {
                let cwd_local = std::env::current_dir()
                    .ok()
                    .map(|p| p.join("register_profiles.ron"));
                match cwd_local {
                    Some(p) if p.exists() => Some(p),
                    _ => None,
                }
            }
        };
        if let Some(path) = profiles_path {
            match RegisterProfiles::load(&path) {
                Ok(profiles) if !profiles.is_empty() => {
                    info!(
                        path = %path.display(),
                        registers = profiles.profiles.len(),
                        "loaded stylometric profiles for drafter"
                    );
                    drafting_config = drafting_config.with_register_profiles(Arc::new(profiles));
                }
                Ok(_) => {
                    info!(path = %path.display(), "register_profiles.ron empty; drafter running without stylometric targets");
                }
                Err(e) => {
                    warn!(path = %path.display(), error = %e, "failed to load register_profiles.ron for drafter; continuing without");
                }
            }
        } else {
            info!("no register_profiles.ron found in project dir or CWD; drafter running without stylometric targets");
        }

        let pipeline = DraftingPipeline::new(
            Arc::clone(&self.harness),
            Arc::clone(&self.selector),
            drafting_config,
        );

        pipeline.execute(orchestrator).await
    }

    async fn run_revision(&self, orchestrator: &mut Orchestrator) -> Result<(), HollerError> {
        let config = orchestrator.config().clone();

        let revision_config = RevisionPipelineConfig {
            coherency_check_interval: config.revision.coherency_check_interval as usize,
            max_retries: 3,
            author_model: config.models.author.clone(),
            python_command: if cfg!(target_os = "windows") {
                "python".to_string()
            } else {
                "python3".to_string()
            },
            stylometric_max_iterations: 3,
            stylometric_convergence: 0.8,
        };

        let mut pipeline = RevisionPipeline::new(
            Arc::clone(&self.harness),
            Arc::clone(&self.selector),
            self.register_map.clone(),
            revision_config,
        );

        // Load stylometric profiles if available — try project-local
        // first, then CWD (where the repo-root register_profiles.ron
        // lives when holler is invoked from the repo root).
        let profiles_path = {
            let project_local = orchestrator.project_dir().join("register_profiles.ron");
            if project_local.exists() {
                Some(project_local)
            } else {
                let cwd_local = std::env::current_dir()
                    .ok()
                    .map(|p| p.join("register_profiles.ron"));
                match cwd_local {
                    Some(p) if p.exists() => Some(p),
                    _ => None,
                }
            }
        };
        if let Some(path) = profiles_path {
            match RegisterProfiles::load(&path) {
                Ok(profiles) if !profiles.is_empty() => {
                    info!(
                        path = %path.display(),
                        registers = profiles.profiles.len(),
                        "loaded stylometric profiles for revision"
                    );
                    pipeline =
                        pipeline.with_stylometric_profiles(Arc::clone(&self.harness), profiles);
                }
                Ok(_) => {
                    info!(
                        path = %path.display(),
                        "register_profiles.ron is empty, \
                           skipping stylometric revision"
                    );
                }
                Err(e) => {
                    warn!(
                        error = %e,
                        "failed to load register_profiles.ron, \
                         skipping stylometric revision"
                    );
                }
            }
        }

        pipeline.execute(orchestrator).await
    }

    async fn run_test_reader(
        &self,
        orchestrator: &mut Orchestrator,
    ) -> Result<Vec<crate::editor::aggregator::AggregatedIssue>, HollerError> {
        let config = orchestrator.config().clone();

        let editor_config = EditorPipelineConfig {
            reader_models: config.models.readers.clone(),
            author_model: config.models.author.clone(),
            max_targeted_loops: config.revision.max_targeted_loops,
        };

        let editor = EditorPipeline::new(Arc::clone(&self.harness), editor_config);
        editor.run_test_reader(orchestrator).await
    }

    async fn run_targeted_revision(
        &self,
        orchestrator: &mut Orchestrator,
    ) -> Result<(), HollerError> {
        let config = orchestrator.config().clone();

        let editor_config = EditorPipelineConfig {
            reader_models: config.models.readers.clone(),
            author_model: config.models.author.clone(),
            max_targeted_loops: config.revision.max_targeted_loops,
        };

        let editor = EditorPipeline::new(Arc::clone(&self.harness), editor_config);

        // Re-aggregate issues from EditorFlagged chunk states so targeted revision
        // actually has something to work on.
        let issues = orchestrator.collect_flagged_issues();
        editor.run_targeted_revision(&issues, orchestrator).await
    }

    async fn run_blind_review(&self, orchestrator: &mut Orchestrator) -> Result<(), HollerError> {
        let config = orchestrator.config().clone();
        let blind_review = BlindReview::new(
            Arc::clone(&self.harness),
            config.models.blind_reviewers.clone(),
        );
        let outcome = blind_review.execute(orchestrator).await?;
        if !outcome.approved {
            tracing::warn!(
                approvals = outcome.approvals,
                rejections = outcome.rejections,
                approval_rate = format!("{:.2}", outcome.approval_rate()),
                required = format!("{:.2}", outcome.required_approval_rate),
                "STORY REJECTED by blind review; pipeline will complete but result is flagged"
            );
        }
        let path = orchestrator.project_dir().join("blind_review.json");
        match serde_json::to_string_pretty(&outcome) {
            Ok(json) => {
                if let Err(e) = tokio::fs::write(&path, json).await {
                    warn!(error = %e, "failed to persist blind_review.json");
                }
            }
            Err(e) => warn!(error = %e, "failed to serialize blind review outcome"),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{CompletionRequest, CompletionResponse, Logger, ModelClient, TokenCount};
    use crate::loom::OpusSelector;
    use crate::types::{
        EndingConfig, LoomConfig, ModelAssignments, ModelId, PipelineConfig, RevisionConfig,
    };
    use async_trait::async_trait;
    use std::collections::HashMap;

    /// Mock model client that returns stage-appropriate responses.
    /// Inspects system prompt and user message to determine what
    /// the pipeline stage needs back.
    struct PipelineMockClient;

    #[async_trait]
    impl ModelClient for PipelineMockClient {
        async fn complete(
            &self,
            request: &CompletionRequest,
        ) -> Result<CompletionResponse, HollerError> {
            let sys = request
                .system_prompt
                .as_deref()
                .unwrap_or("")
                .to_lowercase();
            let _user_text = request
                .messages
                .first()
                .map(|m| m.content.as_str())
                .unwrap_or("")
                .to_lowercase();

            let text = if sys.contains("classify") && sys.contains("pitch") && sys.contains("genre frame") {
                // Frame classifier: return a valid bebop_ratfic decision
                serde_json::json!({
                    "primary_frame": "bebop_ratfic",
                    "tonal_target": "noir",
                    "plot_engine": "red_harvest",
                    "setting_specificity": "unspecified urban future",
                    "confidence": 0.85,
                    "fallback_frame": "bebop_ratfic"
                })
                .to_string()
            } else if sys.contains("selection agent") || sys.contains("literary selection") {
                // Opus selector: pick first candidate
                r#"{"index": 0, "rationale": "best candidate"}"#.to_string()
            } else if sys.contains("designing the antagonist") {
                // PlotDesign: antagonist sheet
                r#"{
                    "antagonist_name": "Villager",
                    "desire_surface": "keep the language to themselves",
                    "plan": "refuse to speak to outsiders",
                    "collision": "Elena asks to record",
                    "incompatibility": "the language cannot be both preserved and kept",
                    "belief_about_protagonist": "she is here to extract, not to learn"
                }"#.to_string()
            } else if sys.contains("designing the protagonist's structure") {
                // PlotDesign: protagonist sheet
                r#"{
                    "protagonist_name": "Elena",
                    "desire_surface": "record the last speaker",
                    "need_buried": "acknowledge that preservation itself is a form of loss",
                    "misbelief": "Because field methods worked before, recording preserves meaning, therefore I must record.",
                    "ghost": "her dissertation adviser's lost corpus",
                    "antagonist_exploits": "they use her professionalism against her"
                }"#.to_string()
            } else if sys.contains("designing the causal spine") {
                // PlotDesign: causal spine
                r#"{
                    "causal_spine": [
                        {"role": "Inciting", "summary": "Elena arrives.", "causal_connector_to_next": "therefore"},
                        {"role": "Complication", "summary": "The elders refuse.", "causal_connector_to_next": "but"},
                        {"role": "Midpoint", "summary": "She records secretly, betraying her stated methods (caused by her misbelief).", "causal_connector_to_next": "therefore"},
                        {"role": "Crisis", "summary": "A speaker asks her to destroy the recording.", "causal_connector_to_next": "therefore"},
                        {"role": "Climax", "summary": "She erases the tape in front of him.", "causal_connector_to_next": "therefore"},
                        {"role": "Resolution", "summary": "She leaves without the corpus.", "causal_connector_to_next": null}
                    ]
                }"#.to_string()
            } else if sys.contains("naming the controlling idea") {
                // PlotDesign: controlling idea
                r#"{
                    "controlling_idea": "Respect is preserved through relinquishment.",
                    "forced_choice": "preserve the recording vs honor the speaker's request",
                    "irreversibility_test": "she erases the tape in front of him"
                }"#.to_string()
            } else if sys.contains("plot-structure validator") {
                // PlotCheck LLM judges
                r#"{"verdict": "PASS", "reason": "mock pass"}"#.to_string()
            } else if sys.contains("outline") || sys.contains("fiction architect") {
                // Outliner: full story map JSON matching
                // parse_story_map's expected field names
                serde_json::json!({
                    "desire": "To document the dying language before its last speaker dies",
                    "obstacle": "The village elders refuse to let outsiders hear their sacred words",
                    "stakes": "The language and its encoded knowledge will vanish forever",
                    "desire_type": "Knowledge",
                    "structural_authors": ["labyrinthine"],
                    "characters": [{
                        "name": "Elena",
                        "history": "A field linguist.",
                        "personality": "Curious and driven.",
                        "speech_patterns": "Precise, academic.",
                        "mentions": ["notebooks"],
                        "avoids": ["small talk"],
                        "relationships": {}
                    }],
                    "scenes": [{
                        "summary": "Elena arrives at the village.",
                        "purpose": "Introduce setting.",
                        "register": "default",
                        "characters_present": ["Elena"],
                        "emotional_target": "wonder",
                        "estimated_paragraphs": 3
                    }],
                    "threads": [{
                        "description": "Elena's search.",
                        "planted_in_scene": 0,
                        "echoed_in_scenes": [],
                        "paid_off_in_scene": 0
                    }],
                    "motifs": [{
                        "description": "language as living thing",
                        "appears_in_scenes": [0]
                    }]
                })
                .to_string()
            } else if sys.contains("planning")
                || (sys.contains("plan") && sys.contains("paragraph"))
            {
                // Scene planning: paragraph plan array matching
                // parse_scene_plan's expected structure
                serde_json::json!([
                    {
                        "index": 0,
                        "purpose": "Introduce Elena arriving.",
                        "is_dialogue": false,
                        "active_threads": [],
                        "active_motifs": [],
                        "instruction": "Describe Elena arriving."
                    },
                    {
                        "index": 1,
                        "purpose": "Elena observes the village.",
                        "is_dialogue": false,
                        "active_threads": [],
                        "active_motifs": [],
                        "instruction": "Elena observes."
                    },
                    {
                        "index": 2,
                        "purpose": "Elena hears the language.",
                        "is_dialogue": false,
                        "active_threads": [],
                        "active_motifs": [],
                        "instruction": "Elena hears it."
                    }
                ])
                .to_string()
            } else if sys.contains("blind")
                || (sys.contains("review") && sys.contains("third-party"))
            {
                // Blind review: approve
                r#"{"approved": true}"#.to_string()
            } else if sys.contains("test reader")
                || (sys.contains("reader") && sys.contains("feedback"))
            {
                // Test reader: no issues found
                serde_json::json!({
                    "reader_id": "mock-reader",
                    "overall_rating": 8,
                    "structural_issues": [],
                    "prose_issues": [],
                    "strengths": ["Vivid setting"],
                    "emotional_response": "Engaged throughout."
                })
                .to_string()
            } else {
                // Default: prose paragraph (drafting, revision, etc.)
                "The village sat at the base of the mountain, \
                 its stone houses half-swallowed by moss and \
                 shadow. Elena stepped off the trail and into \
                 the clearing, her field notebook already open, \
                 the pencil between her teeth."
                    .to_string()
            };

            Ok(CompletionResponse {
                text,
                token_count: TokenCount {
                    input: 0,
                    output: 0,
                },
                model: ModelId("mock".to_string()),
                request_id: "mock-id".to_string(),
                timestamp: chrono::Utc::now(),
            })
        }
    }

    fn test_config() -> PipelineConfig {
        PipelineConfig {
            models: ModelAssignments {
                author: ModelId("mock-author".to_string()),
                agent_team: vec![ModelId("mock-agent".to_string())],
                dialogue: ModelId("mock-dialogue".to_string()),
                revision_simple: ModelId("mock-rev".to_string()),
                revision_complex: ModelId("mock-rev".to_string()),
                readers: vec![ModelId("mock-reader".to_string())],
                blind_reviewers: vec![ModelId("mock-reviewer".to_string())],
            },
            loom: LoomConfig {
                dialogue_candidates: 2,
                revision_2b_candidates: 2,
                revision_4b_candidates: 2,
                revision_9b_candidates: 2,
                outline_candidates: 2,
            },
            revision: RevisionConfig {
                coherency_check_interval: 5,
                max_targeted_loops: 1,
            },
            ending: EndingConfig {
                disposable_paragraphs: 1,
            },
        }
    }

    #[tokio::test]
    async fn pipeline_runs_with_mock() {
        let tmp = tempfile::tempdir().unwrap();
        let project_dir = tmp.path();

        // Initialize project
        let config = test_config();
        let mut orch = Orchestrator::new(project_dir, config);
        orch.init_project().await.unwrap();

        // Build infrastructure
        let client: Arc<dyn ModelClient> = Arc::new(PipelineMockClient);
        let logger = Logger::new(project_dir.join("test.jsonl"));
        let harness = Arc::new(Harness::new(client, logger, 10));
        let selector: Arc<dyn Selector> = Arc::new(OpusSelector::new(
            Arc::clone(&harness),
            ModelId("mock-author".to_string()),
        ));
        let register_map = RegisterMap {
            registers: HashMap::new(),
        };

        let runner = PipelineRunner::new(harness, selector, register_map);

        let run_config = RunConfig {
            premise_prompt: "A story about a linguist who discovers \
                            that an ancient language is still spoken \
                            in a remote village."
                .to_string(),
            target_length: 2000,
            registers: Vec::new(),
            pacing_profile_path: None,
            beat_template_path: None,
            skip_revision: false,
            skip_targeted_revision: false,
            pitch: String::new(),
            frame_override: None,
            frame: crate::frames::FrameId::default(),
        };

        let result = runner.run(&mut orch, &run_config).await;

        assert!(result.is_ok(), "pipeline failed: {:?}", result.err());
        assert_eq!(orch.stage(), &PipelineStage::Complete);
    }
}
