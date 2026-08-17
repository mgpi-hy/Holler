use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::{IssueId, LoraId, ModelId, ParagraphId};

// --- Pipeline state ---

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PipelineStage {
    Outlining,
    StoryMapConstruction,
    Drafting,
    Revision,
    TestReader,
    TargetedRevision,
    BlindReview,
    Complete,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ChunkState {
    Drafted,
    Revised { version: u32 },
    EditorFlagged { issues: Vec<IssueId> },
    ReRevised { version: u32, loop_count: u8 },
    Final,
    Disposable,
}

// --- Configuration ---

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub models: ModelAssignments,
    pub loom: LoomConfig,
    pub revision: RevisionConfig,
    pub ending: EndingConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelAssignments {
    pub author: ModelId,
    pub agent_team: Vec<ModelId>,
    pub dialogue: ModelId,
    pub revision_simple: ModelId,
    pub revision_complex: ModelId,
    pub readers: Vec<ModelId>,
    pub blind_reviewers: Vec<ModelId>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoomConfig {
    pub dialogue_candidates: u32,
    pub revision_2b_candidates: u32,
    pub revision_4b_candidates: u32,
    pub revision_9b_candidates: u32,
    pub outline_candidates: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RevisionConfig {
    pub coherency_check_interval: u32,
    pub max_targeted_loops: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EndingConfig {
    pub disposable_paragraphs: u32,
}

// --- Register routing ---

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegisterMap {
    pub registers: HashMap<String, RegisterConfig>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegisterConfig {
    #[serde(default)]
    pub description: Option<String>,
    pub model: ModelId,
    pub lora: LoraId,
    pub candidates: u32,
    pub temperature: f32,
    pub repetition_penalty: f32,
}

// --- Editor feedback ---

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReaderFeedback {
    pub reader_id: String,
    pub overall_rating: u8,
    pub structural_issues: Vec<Issue>,
    pub prose_issues: Vec<Issue>,
    pub strengths: Vec<String>,
    pub emotional_response: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Issue {
    pub id: IssueId,
    pub paragraphs: Vec<ParagraphId>,
    pub severity: Severity,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Severity {
    Minor,
    Major,
    Critical,
}
