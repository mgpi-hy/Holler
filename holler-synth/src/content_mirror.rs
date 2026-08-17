use holler_common::types::{ContentMirror, GenerationUsage};

use crate::claude::SynthError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MirrorGeneration {
    pub content: ContentMirror,
    pub input_text: String,
    pub request_id: Option<String>,
    pub usage: GenerationUsage,
}

pub fn parse_content_mirror(raw: &str) -> Result<ContentMirror, SynthError> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(SynthError::Config(
            "content mirror contains a wrapper, preamble, or trailing commentary".to_string(),
        ));
    }
    let content: ContentMirror = serde_json::from_str(trimmed)?;
    if content.approximate_word_count == 0 {
        return Err(SynthError::Config(
            "content mirror has zero approximate_word_count".to_string(),
        ));
    }
    Ok(content)
}

pub fn validate_rendered_input(text: &str) -> Result<String, SynthError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(SynthError::EmptyResponse);
    }
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.starts_with("```")
        || lower.starts_with("here is")
        || lower.starts_with("here's")
        || lower.contains("as an ai")
    {
        return Err(SynthError::Config(
            "rendered mirror contains wrapper or model commentary".to_string(),
        ));
    }
    Ok(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_structured_content() {
        let raw = r#"{"point_of_view":"third","tense":"past","facts":["door opened"],"actions":[],"entities":[],"dialogue":[],"numerals":[],"sensory_details":[],"approximate_word_count":12}"#;
        let parsed = parse_content_mirror(raw).unwrap();
        assert_eq!(parsed.point_of_view, "third");
        assert_eq!(parsed.approximate_word_count, 12);
    }

    #[test]
    fn rejects_wrapped_render() {
        assert!(validate_rendered_input("Here is the rewritten paragraph: text").is_err());
    }

    #[test]
    fn rejects_wrapped_content_json() {
        let wrapped = r#"Here is the JSON: {"point_of_view":"third","tense":"past","facts":[],"actions":[],"entities":[],"dialogue":[],"numerals":[],"sensory_details":[],"approximate_word_count":12}"#;
        assert!(parse_content_mirror(wrapped).is_err());
    }
}
