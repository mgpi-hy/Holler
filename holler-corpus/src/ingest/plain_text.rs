use std::fs;
use std::path::Path;

use holler_common::types::*;

use crate::chunker::{ChunkerConfig, chunk_text, count_sentences};

use super::{IngestError, Ingestor, make_paragraph_id, sha256_hex};

pub struct PlainTextIngestor;

impl Ingestor for PlainTextIngestor {
    fn ingest(
        &self,
        path: &Path,
        author: &str,
        work: &str,
        config: &ChunkerConfig,
    ) -> Result<Vec<CorpusParagraph>, IngestError> {
        let raw = fs::read_to_string(path)?;
        ingest_text(&raw, author, work, config)
    }
}

/// Shared logic: ingest a string of text (no path needed).
pub fn ingest_text(
    text: &str,
    author: &str,
    work: &str,
    config: &ChunkerConfig,
) -> Result<Vec<CorpusParagraph>, IngestError> {
    let chunks = chunk_text(text, config);
    if chunks.is_empty() {
        return Err(IngestError::EmptySource);
    }

    let paragraphs = chunks
        .into_iter()
        .enumerate()
        .map(|(i, text)| {
            let id = make_paragraph_id(author, work, i);
            let hash = sha256_hex(&text);
            let char_count = text.chars().count() as u32;
            let word_count = text.split_whitespace().count() as u32;
            let sentence_count = count_sentences(&text);
            CorpusParagraph {
                id,
                text,
                author: author.to_string(),
                work: work.to_string(),
                index: i as u32,
                text_hash: hash,
                metadata: ParagraphMetadata {
                    char_count,
                    word_count,
                    sentence_count,
                },
            }
        })
        .collect();

    Ok(paragraphs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plain_text_ingest() {
        let text = "This is the first paragraph of a short story.\n\nHere is the second paragraph with more words.\n\nAnd here is a third paragraph.";
        let config = ChunkerConfig {
            min_words: 3,
            ..Default::default()
        };
        let paras = ingest_text(text, "Author", "Test Work", &config).unwrap();
        assert_eq!(paras.len(), 3);
        assert_eq!(paras[0].author, "Author");
        assert_eq!(paras[0].work, "Test Work");
        assert_eq!(paras[0].index, 0);
        assert!(!paras[0].text_hash.is_empty());
        assert!(paras[0].metadata.word_count > 0);
    }

    #[test]
    fn test_empty_text_returns_error() {
        let config = ChunkerConfig::default();
        let result = ingest_text("   \n\n   ", "Author", "Work", &config);
        assert!(result.is_err());
    }
}
