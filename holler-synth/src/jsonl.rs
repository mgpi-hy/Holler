//! Together AI chat JSONL formatting.

use std::io::{self, Write};
use std::path::Path;

use holler_common::revision_contract::{
    RevisionMessage, training_messages, training_messages_with_description,
};
use serde::Serialize;

/// A single Together AI chat training example.
/// Format: system + focal user input + human-authored assistant target.
#[derive(Debug, Serialize)]
pub struct ChatTrainingExample {
    pub messages: Vec<RevisionMessage>,
}

impl ChatTrainingExample {
    /// Build an inference-shaped, focal-only training pair. Narrative context
    /// belongs to mirror generation, not the provider training envelope.
    pub fn from_pair(register: &str, drafter_mirror: &str, original: &str) -> Self {
        Self {
            messages: training_messages(register, drafter_mirror, original),
        }
    }

    pub fn from_pair_with_description(
        register: &str,
        description: &str,
        drafter_mirror: &str,
        original: &str,
    ) -> Self {
        Self {
            messages: training_messages_with_description(
                register,
                Some(description),
                drafter_mirror,
                original,
            ),
        }
    }
}

/// Append a training example to a JSONL file.
pub fn append_jsonl(path: &Path, example: &ChatTrainingExample) -> io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let line = serde_json::to_string(example).map_err(io::Error::other)?;
    writeln!(file, "{}", line)?;
    Ok(())
}

/// Count lines in a JSONL file (for progress tracking).
pub fn count_lines(path: &Path) -> io::Result<usize> {
    if !path.exists() {
        return Ok(0);
    }
    let content = std::fs::read_to_string(path)?;
    Ok(content.lines().filter(|l| !l.trim().is_empty()).count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_example_matches_revision_contract() {
        let example =
            ChatTrainingExample::from_pair("spare", "Drafter mirror.", "Original paragraph.");

        assert_eq!(example.messages.len(), 3);
        assert_eq!(example.messages[1].content, "Drafter mirror.");
        assert_eq!(example.messages[2].content, "Original paragraph.");
    }

    #[test]
    fn dynamic_register_uses_discovered_description() {
        let example = ChatTrainingExample::from_pair_with_description(
            "dynamic",
            "High clause depth.",
            "Drafter mirror.",
            "Original paragraph.",
        );
        assert!(
            example.messages[0]
                .content
                .starts_with("High clause depth.")
        );
    }

    #[test]
    fn jsonl_serialization() {
        let example = ChatTrainingExample::from_pair("spare", "Rewrite.", "Original.");

        let json = serde_json::to_string(&example).unwrap();
        assert!(json.contains(r#""role":"user"#));
        assert!(json.contains(r#""role":"assistant"#));
        // Verify it's valid JSON (single line, no pretty-printing)
        let _: serde_json::Value = serde_json::from_str(&json).unwrap();
    }

    #[test]
    fn append_and_count() {
        let dir = std::env::temp_dir().join("holler_synth_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.jsonl");

        // Clean up from any previous run
        let _ = std::fs::remove_file(&path);

        let example = ChatTrainingExample::from_pair("spare", "R.", "O.");
        append_jsonl(&path, &example).unwrap();
        append_jsonl(&path, &example).unwrap();

        assert_eq!(count_lines(&path).unwrap(), 2);

        std::fs::remove_file(&path).unwrap();
    }
}
