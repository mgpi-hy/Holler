use std::fs;
use std::path::Path;

use holler_common::types::*;

use crate::chunker::ChunkerConfig;

use super::{IngestError, Ingestor, plain_text::ingest_text};

pub struct GutenbergIngestor;

/// Strip Project Gutenberg boilerplate from raw text, returning only the body.
pub fn strip_gutenberg(raw: &str) -> Result<&str, IngestError> {
    let lower = raw.to_lowercase();

    // Locate the start marker. Gutenberg uses several variants.
    // All share "*** start of" somewhere followed by "project gutenberg".
    let start_pos = find_start_marker(raw, &lower).ok_or_else(|| {
        IngestError::ParseError(
            "No Project Gutenberg start marker found; try --format plain".to_string(),
        )
    })?;

    // Find the end of the start marker line so we skip it.
    let body_start = raw[start_pos..]
        .find('\n')
        .map(|i| start_pos + i + 1)
        .unwrap_or(raw.len());

    // Locate the end marker.
    let body = &raw[body_start..];
    let body_lower = body.to_lowercase();
    let end_pos = find_end_marker(body, &body_lower).unwrap_or(body.len());

    let trimmed = body[..end_pos].trim();
    if trimmed.is_empty() {
        return Err(IngestError::EmptySource);
    }
    // SAFETY: trimmed is a sub-slice of body which is a sub-slice of raw.
    // We return a slice of the original `raw` string — but because we work
    // entirely within byte offsets of raw's bytes this is fine at the type level.
    // We actually just return a reference to the local `trimmed` which borrows `body`
    // which borrows `raw`. That's fine.
    Ok(trimmed)
}

/// Find the byte offset of the start-of-text marker line.
/// Handles:
///   *** START OF THE PROJECT GUTENBERG EBOOK ...
///   *** START OF THIS PROJECT GUTENBERG EBOOK ...
///   **** START OF THE PROJECT GUTENBERG EBOOK ...  (extra stars)
fn find_start_marker(raw: &str, lower: &str) -> Option<usize> {
    // We look for lines containing "start of" and "gutenberg" (after "***").
    for (line_start, line) in line_byte_offsets(raw) {
        let ll = &lower[line_start..line_start + line.len()];
        if ll.contains("start of") && ll.contains("gutenberg") && ll.contains("***") {
            return Some(line_start);
        }
    }
    None
}

/// Find the byte offset of the end-of-text marker line inside `body`.
fn find_end_marker(body: &str, lower: &str) -> Option<usize> {
    for (line_start, line) in line_byte_offsets(body) {
        let ll = &lower[line_start..line_start + line.len()];
        if ll.contains("end of") && ll.contains("gutenberg") && ll.contains("***") {
            return Some(line_start);
        }
    }
    None
}

/// Iterate over (byte_offset, line_str) pairs.
fn line_byte_offsets(s: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut offset = 0usize;
    s.lines().map(move |line| {
        let start = offset;
        // lines() strips the newline; advance past it plus the \n (and possible \r).
        offset += line.len();
        // Skip \r\n or \n.
        if s.as_bytes().get(offset).copied() == Some(b'\r') {
            offset += 1;
        }
        if s.as_bytes().get(offset).copied() == Some(b'\n') {
            offset += 1;
        }
        (start, line)
    })
}

impl Ingestor for GutenbergIngestor {
    fn ingest(
        &self,
        path: &Path,
        author: &str,
        work: &str,
        config: &ChunkerConfig,
    ) -> Result<Vec<CorpusParagraph>, IngestError> {
        let raw = fs::read_to_string(path)?;
        let body = strip_gutenberg(&raw)?;
        ingest_text(body, author, work, config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"Some preamble text that should be stripped.
This is the legal boilerplate. Do not read this.

*** START OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE ***

It is a truth universally acknowledged, that a single man in possession
of a good fortune, must be in want of a wife.

However little known the feelings or views of such a man may be on his
first entering a neighbourhood.

*** END OF THE PROJECT GUTENBERG EBOOK PRIDE AND PREJUDICE ***

Some postamble text that should also be stripped.
"#;

    #[test]
    fn test_strip_gutenberg_basic() {
        let body = strip_gutenberg(SAMPLE).unwrap();
        assert!(!body.contains("preamble"));
        assert!(!body.contains("boilerplate"));
        assert!(!body.contains("postamble"));
        assert!(body.contains("truth universally acknowledged"));
        assert!(body.contains("first entering a neighbourhood"));
    }

    #[test]
    fn test_strip_gutenberg_variant_marker() {
        let text = "Ignore this.\n\n*** START OF THIS PROJECT GUTENBERG EBOOK SOMETHING ***\n\nThe actual content here.\n\n*** END OF THIS PROJECT GUTENBERG EBOOK SOMETHING ***\n\nIgnore this too.";
        let body = strip_gutenberg(text).unwrap();
        assert!(body.contains("actual content"));
        assert!(!body.contains("Ignore this"));
    }

    #[test]
    fn test_strip_gutenberg_no_marker_returns_error() {
        let text = "Just a plain text file with no gutenberg markers at all.";
        let result = strip_gutenberg(text);
        assert!(result.is_err());
    }

    #[test]
    fn test_gutenberg_full_ingest() {
        let config = ChunkerConfig {
            min_words: 3,
            ..Default::default()
        };
        let paragraphs = ingest_text(
            "It is a truth universally acknowledged.\n\nHowever little known the feelings.",
            "Austen",
            "P&P",
            &config,
        )
        .unwrap();
        assert!(!paragraphs.is_empty());
    }
}
