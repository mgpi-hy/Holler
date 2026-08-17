use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

pub const MIRROR_RUN_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MirrorGenerationSettings {
    pub variant: u16,
    pub lexical_copy_ceiling: f64,
    pub min_length_ratio: f64,
    pub max_length_ratio: f64,
    pub concurrency: usize,
    pub max_items: Option<usize>,
    pub max_failures: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MirrorRunManifest {
    pub schema_version: u32,
    pub run_id: String,
    pub corpus_sha256: String,
    pub register_map_sha256: String,
    pub split_manifest_sha256: String,
    pub extraction_prompt_sha256: String,
    pub extraction_prompt_id: String,
    pub drafter_prompt_sha256: String,
    pub drafter_prompt_id: String,
    pub generator_config_sha256: String,
    pub generator_contract_sha256: String,
    pub backend: String,
    pub backend_version: Option<String>,
    pub model: String,
    pub model_revision: Option<String>,
    pub generation: MirrorGenerationSettings,
    pub created_at: DateTime<Utc>,
}

impl MirrorRunManifest {
    pub fn compatible_with(&self, requested: &Self) -> bool {
        self.schema_version == requested.schema_version
            && self.run_id == requested.run_id
            && self.corpus_sha256 == requested.corpus_sha256
            && self.register_map_sha256 == requested.register_map_sha256
            && self.split_manifest_sha256 == requested.split_manifest_sha256
            && self.extraction_prompt_sha256 == requested.extraction_prompt_sha256
            && self.extraction_prompt_id == requested.extraction_prompt_id
            && self.drafter_prompt_sha256 == requested.drafter_prompt_sha256
            && self.drafter_prompt_id == requested.drafter_prompt_id
            && self.generator_config_sha256 == requested.generator_config_sha256
            && self.generator_contract_sha256 == requested.generator_contract_sha256
            && self.backend == requested.backend
            && self.backend_version == requested.backend_version
            && self.model == requested.model
            && self.model_revision == requested.model_revision
            && self.generation == requested.generation
    }
}
