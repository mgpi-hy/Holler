use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::{CorpusId, CorpusParagraphId};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorpusEntry {
    pub id: CorpusId,
    pub author: String,
    pub work: String,
    pub source: CorpusSource,
    pub paragraphs: Vec<CorpusParagraphId>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorpusSource {
    pub path: String,
    pub url: Option<String>,
    /// Original user-supplied license label. Kept for backwards compatibility
    /// and auditability; policy decisions use `rights` instead.
    pub license: String,
    #[serde(default)]
    pub rights: RightsMetadata,
    pub date_ingested: DateTime<Utc>,
    pub format: IngestFormat,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RightsBasis {
    PublicDomain,
    Licensed,
    UserOwned,
    StatutoryException,
    #[default]
    Unknown,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RightsMetadata {
    pub basis: RightsBasis,
    pub license_id: Option<String>,
    pub license_url: Option<String>,
    pub redistribution_allowed: Option<bool>,
    pub commercial_use_allowed: Option<bool>,
    pub jurisdiction: Option<String>,
    pub evidence_reference: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum IngestFormat {
    PlainText,
    Gutenberg,
    StandardEbooks,
    RawDirectory,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorpusParagraph {
    pub id: CorpusParagraphId,
    pub text: String,
    pub author: String,
    pub work: String,
    pub index: u32,
    pub text_hash: String,
    pub metadata: ParagraphMetadata,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParagraphMetadata {
    pub char_count: u32,
    pub word_count: u32,
    pub sentence_count: u32,
}

/// Versioned, provenance-complete row used by HOOT. The legacy compact export
/// remains available for older analysis scripts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorpusExportRow {
    pub schema_version: u32,
    pub corpus_id: CorpusId,
    pub paragraph_id: CorpusParagraphId,
    pub text: String,
    pub text_sha256: String,
    pub author: String,
    pub work: String,
    pub work_id: String,
    pub index: u32,
    pub preceding_id: Option<CorpusParagraphId>,
    pub following_id: Option<CorpusParagraphId>,
    pub source: CorpusSource,
}
