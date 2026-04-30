//! Together AI chat JSONL formatting.

use std::io::{self, Write};
use std::path::Path;

use serde::Serialize;

/// A single Together AI chat training example.
/// Format: {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
#[derive(Debug, Serialize)]
pub struct ChatTrainingExample {
    pub messages: Vec<ChatMessage>,
}

#[derive(Debug, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatTrainingExample {
    /// Build a training pair from the spec:
    /// User content: [preceding_para] [claude_rewrite] [following_para]
    /// Assistant content: [original_paragraph]
    pub fn from_pair(
        claude_rewrite: &str,
        original: &str,
        preceding: Option<&str>,
        following: Option<&str>,
    ) -> Self {
        let mut user_parts = Vec::new();

        if let Some(pre) = preceding {
            if !pre.is_empty() {
                user_parts.push(pre.to_string());
            }
        }

        user_parts.push(claude_rewrite.to_string());

        if let Some(fol) = following {
            if !fol.is_empty() {
                user_parts.push(fol.to_string());
            }
        }

        let user_content = user_parts.join("\n\n");

        Self {
            messages: vec![
                ChatMessage {
                    role: "user".to_string(),
                    content: user_content,
                },
                ChatMessage {
                    role: "assistant".to_string(),
                    content: original.to_string(),
                },
            ],
        }
    }
}

/// Append a training example to a JSONL file.
pub fn append_jsonl(path: &Path, example: &ChatTrainingExample) -> io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let line =
        serde_json::to_string(example).map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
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
    fn training_example_with_context() {
        let example = ChatTrainingExample::from_pair(
            "Claude rewrote this.",
            "The original paragraph.",
            Some("Previous paragraph."),
            Some("Next paragraph."),
        );

        assert_eq!(example.messages.len(), 2);
        assert_eq!(example.messages[0].role, "user");
        assert!(example.messages[0].content.contains("Previous paragraph."));
        assert!(example.messages[0].content.contains("Claude rewrote this."));
        assert!(example.messages[0].content.contains("Next paragraph."));
        assert_eq!(example.messages[1].role, "assistant");
        assert_eq!(example.messages[1].content, "The original paragraph.");
    }

    #[test]
    fn training_example_no_context() {
        let example = ChatTrainingExample::from_pair(
            "Claude rewrote this.",
            "The original paragraph.",
            None,
            None,
        );

        assert_eq!(example.messages[0].content, "Claude rewrote this.");
    }

    #[test]
    fn jsonl_serialization() {
        let example = ChatTrainingExample::from_pair("Rewrite.", "Original.", None, None);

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

        let example = ChatTrainingExample::from_pair("R.", "O.", None, None);
        append_jsonl(&path, &example).unwrap();
        append_jsonl(&path, &example).unwrap();

        assert_eq!(count_lines(&path).unwrap(), 2);

        std::fs::remove_file(&path).unwrap();
    }
}
