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
    pub license: String,
    pub date_ingested: DateTime<Utc>,
    pub format: IngestFormat,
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
