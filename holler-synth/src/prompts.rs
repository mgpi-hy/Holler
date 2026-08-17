use holler_common::types::ContentMirror;

pub const CONTENT_MIRROR_PROMPT_ID: &str = "content-mirror-v1";
pub const DRAFTER_RENDER_PROMPT_ID: &str = "drafter-render-v1";
pub const CONTENT_MIRROR_SYSTEM: &str = include_str!("../prompts/content_mirror_v1.txt");
pub const DRAFTER_RENDER_SYSTEM: &str = include_str!("../prompts/drafter_render_v1.txt");
pub const CONTENT_MIRROR_JSON_SCHEMA: &str = r#"{"type":"object","additionalProperties":false,"required":["point_of_view","tense","facts","actions","entities","dialogue","numerals","sensory_details","approximate_word_count"],"properties":{"point_of_view":{"type":"string"},"tense":{"type":"string"},"facts":{"type":"array","items":{"type":"string"}},"actions":{"type":"array","items":{"type":"string"}},"entities":{"type":"array","items":{"type":"string"}},"dialogue":{"type":"array","items":{"type":"string"}},"numerals":{"type":"array","items":{"type":"string"}},"sensory_details":{"type":"array","items":{"type":"string"}},"approximate_word_count":{"type":"integer","minimum":1}}}"#;

pub fn extraction_prompt(
    paragraph: &str,
    preceding: Option<&str>,
    following: Option<&str>,
) -> String {
    let mut prompt = String::from(CONTENT_MIRROR_SYSTEM);
    if let Some(value) = preceding.filter(|value| !value.trim().is_empty()) {
        prompt.push_str("\n\nPRECEDING CONTEXT:\n");
        prompt.push_str(value);
    }
    prompt.push_str("\n\nFOCAL PARAGRAPH:\n");
    prompt.push_str(paragraph);
    if let Some(value) = following.filter(|value| !value.trim().is_empty()) {
        prompt.push_str("\n\nFOLLOWING CONTEXT:\n");
        prompt.push_str(value);
    }
    prompt
}

pub fn render_prompt(content: &ContentMirror) -> Result<String, serde_json::Error> {
    Ok(format!(
        "{}\n\nCONTENT REPRESENTATION:\n{}",
        DRAFTER_RENDER_SYSTEM,
        serde_json::to_string(content)?
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_never_request_target_style_or_author_imitation() {
        let combined = format!("{CONTENT_MIRROR_SYSTEM}\n{DRAFTER_RENDER_SYSTEM}");
        assert!(!combined.contains("stylometric targets"));
        assert!(!combined.contains("most ambitious"));
        assert!(combined.contains("Do not imitate"));
    }

    #[test]
    fn extraction_labels_focal_and_context() {
        let prompt = extraction_prompt("focus", Some("before"), Some("after"));
        assert!(prompt.contains("PRECEDING CONTEXT:\nbefore"));
        assert!(prompt.contains("FOCAL PARAGRAPH:\nfocus"));
        assert!(prompt.contains("FOLLOWING CONTEXT:\nafter"));
    }
}
