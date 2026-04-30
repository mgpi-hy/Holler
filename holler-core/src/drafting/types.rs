use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::revision::stylometric::RegisterProfiles;
use crate::types::{
    CharacterId, ModelId, MotifId, ParagraphRecord, PipelineConfig, SceneId, ThreadId,
};

/// The plan for a single scene, produced by Opus before drafting begins.
/// Each entry describes what one paragraph accomplishes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScenePlan {
    pub scene_id: SceneId,
    pub paragraph_plans: Vec<ParagraphPlan>,
    pub dialogue_segments: Vec<DialogueSegment>,
}

/// What a single paragraph should accomplish.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParagraphPlan {
    pub index: usize,
    pub purpose: String,
    pub register: String,
    pub is_dialogue: bool,
    pub active_threads: Vec<ThreadId>,
    pub active_motifs: Vec<MotifId>,
    pub instruction: String,
    /// What changes by the end of this paragraph. Not what it's about; what's different after.
    #[serde(default)]
    pub delta: String,
}

/// A contiguous run of dialogue paragraphs within a scene.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DialogueSegment {
    pub start_index: usize,
    pub end_index: usize,
    pub characters: Vec<CharacterId>,
    pub context_note: String,
}

/// Result of drafting a single paragraph.
pub struct DraftedParagraph {
    pub record: ParagraphRecord,
    pub plan: ParagraphPlan,
}

/// Configuration for the drafting stage, extracted from PipelineConfig.
#[derive(Clone, Debug)]
pub struct DraftingConfig {
    pub author_model: ModelId,
    pub dialogue_model: ModelId,
    pub dialogue_candidates: usize,
    pub max_retries: u32,
    pub continuity_bridge_paragraphs: usize,
    /// Per-register stylometric target bounds loaded from
    /// `register_profiles.ron`. When present, the drafter prompt injects
    /// concrete feature ranges (sentence length, vocab richness, punctuation
    /// density) for the scene's register so Opus writes toward the corpus
    /// statistics rather than to a register name alone.
    pub register_profiles: Option<Arc<RegisterProfiles>>,
}

impl DraftingConfig {
    /// Extract drafting configuration from the pipeline config.
    /// Defaults: 3 retries, 2 continuity bridge paragraphs, no profiles.
    pub fn from_pipeline_config(config: &PipelineConfig) -> Self {
        Self {
            author_model: config.models.author.clone(),
            dialogue_model: config.models.dialogue.clone(),
            dialogue_candidates: config.loom.dialogue_candidates as usize,
            max_retries: 3,
            continuity_bridge_paragraphs: 2,
            register_profiles: None,
        }
    }

    pub fn with_register_profiles(mut self, profiles: Arc<RegisterProfiles>) -> Self {
        self.register_profiles = Some(profiles);
        self
    }
}
