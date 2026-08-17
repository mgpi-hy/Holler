use serde::{Deserialize, Serialize};

use chrono::{DateTime, Utc};

use super::{CorpusId, CorpusParagraphId, RegisterId, RightsMetadata};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingPair {
    pub input_text: String,
    pub target_text: String,
    pub register: RegisterId,
    pub preceding_context: Option<String>,
    pub following_context: Option<String>,
}

pub const MIRROR_RECORD_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    Train,
    Validation,
    Test,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirrorSourceRef {
    pub corpus_id: CorpusId,
    pub paragraph_id: CorpusParagraphId,
    pub author: String,
    pub work: String,
    pub work_id: String,
    pub index: u32,
    pub target_sha256: String,
    pub preceding_id: Option<CorpusParagraphId>,
    pub following_id: Option<CorpusParagraphId>,
    pub rights: RightsMetadata,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirrorRegisterRef {
    pub id: RegisterId,
    pub name: String,
    pub description: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentMirror {
    pub point_of_view: String,
    pub tense: String,
    pub facts: Vec<String>,
    pub actions: Vec<String>,
    pub entities: Vec<String>,
    pub dialogue: Vec<String>,
    pub numerals: Vec<String>,
    pub sensory_details: Vec<String>,
    pub approximate_word_count: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cost_microusd: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerationProvenance {
    pub backend: String,
    pub backend_version: Option<String>,
    pub model: String,
    pub model_revision: Option<String>,
    pub prompt_id: String,
    pub prompt_sha256: String,
    pub generator_contract_sha256: String,
    pub run_config_sha256: String,
    pub temperature: Option<f32>,
    pub seed: Option<u64>,
    pub attempt: u32,
    pub request_id: Option<String>,
    pub generated_at: DateTime<Utc>,
    pub response_sha256: String,
    pub usage: GenerationUsage,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PairQuality {
    pub semantic_similarity: Option<f64>,
    pub lexical_overlap: Option<f64>,
    pub length_ratio: Option<f64>,
    pub stylometric_delta: Option<f64>,
    pub dialogue_preserved: Option<bool>,
    pub numerals_preserved: Option<bool>,
    pub entities_preserved: Option<bool>,
    pub passed: bool,
    pub reasons: Vec<String>,
    pub calibration_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairDisposition {
    PendingQuality,
    NeedsReview,
    Accepted,
    Rejected,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanReview {
    pub reviewer: String,
    pub reviewed_at: DateTime<Utc>,
    pub rubric_version: String,
    pub accepted: bool,
    pub issue_codes: Vec<String>,
    pub notes: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MirrorRecord {
    pub schema_version: u32,
    pub pair_id: String,
    pub source: MirrorSourceRef,
    pub register: MirrorRegisterRef,
    pub split: DatasetSplit,
    pub variant: u16,
    pub content_mirror: ContentMirror,
    pub input_text: String,
    pub input_sha256: String,
    pub target_text: String,
    pub target_sha256: String,
    pub generation: GenerationProvenance,
    pub quality: PairQuality,
    pub disposition: PairDisposition,
    pub reviews: Vec<HumanReview>,
}
