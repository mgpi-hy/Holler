pub mod directory;
pub mod gutenberg;
pub mod plain_text;

use std::fmt;
use std::io;
use std::path::Path;

use holler_common::types::*;

use crate::chunker::ChunkerConfig;

/// Errors that can occur during ingestion.
#[derive(Debug)]
pub enum IngestError {
    IoError(io::Error),
    ParseError(String),
    EmptySource,
}

impl fmt::Display for IngestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IoError(e) => write!(f, "I/O error: {}", e),
            Self::ParseError(msg) => write!(f, "Parse error: {}", msg),
            Self::EmptySource => write!(f, "Source produced no paragraphs"),
        }
    }
}

impl std::error::Error for IngestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::IoError(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for IngestError {
    fn from(e: io::Error) -> Self {
        Self::IoError(e)
    }
}

/// Trait for all ingest backends.
pub trait Ingestor {
    fn ingest(
        &self,
        path: &Path,
        author: &str,
        work: &str,
        config: &ChunkerConfig,
    ) -> Result<Vec<CorpusParagraph>, IngestError>;
}

/// Auto-detect format from path.
/// A directory -> RawDirectory; `.txt` -> check content hint later, default PlainText.
pub fn detect_format(path: &Path) -> IngestFormat {
    if path.is_dir() {
        return IngestFormat::RawDirectory;
    }
    IngestFormat::PlainText
}

/// Build a paragraph ID string: `{work_slug}_{hash8}_{index:04}`.
/// work_slug = work title lowercased, spaces -> underscores, truncated to 20 chars.
/// hash8 = first 8 chars of SHA-256 of author + full work title, so two
/// authors with the same title cannot overwrite one another.
pub fn make_paragraph_id(author: &str, work: &str, index: usize) -> CorpusParagraphId {
    let slug: String = work
        .to_lowercase()
        .chars()
        .map(|c| if c == ' ' { '_' } else { c })
        .filter(|c| c.is_alphanumeric() || *c == '_')
        .take(20)
        .collect();
    let hash = &sha256_hex(&format!("{author}\0{work}"))[..8];
    CorpusParagraphId(format!("{}_{}_{:04}", slug, hash, index))
}

/// Stable corpus/work identifier for idempotent re-ingestion.
pub fn make_corpus_id(author: &str, work: &str) -> CorpusId {
    CorpusId(format!(
        "work_{}",
        &sha256_hex(&format!("{author}\0{work}"))[..16]
    ))
}

/// Compute SHA-256 hex digest of a string.
pub fn sha256_hex(text: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    format!("{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_title_by_different_authors_has_distinct_ids() {
        assert_ne!(
            make_paragraph_id("Author One", "Collected Stories", 0),
            make_paragraph_id("Author Two", "Collected Stories", 0)
        );
        assert_ne!(
            make_corpus_id("Author One", "Collected Stories"),
            make_corpus_id("Author Two", "Collected Stories")
        );
    }

    #[test]
    fn ids_are_stable() {
        assert_eq!(
            make_paragraph_id("Author", "Work", 7),
            make_paragraph_id("Author", "Work", 7)
        );
    }
}
