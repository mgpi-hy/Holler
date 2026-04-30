/// Extract the first complete JSON object from text, handling nested braces.
/// Returns the slice containing the outermost `{...}` block, or None.
pub fn extract_json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let mut depth = 0;
    for (i, ch) in text[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..=start + i]);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_object() {
        assert_eq!(
            extract_json_object(r#"{"key": "value"}"#),
            Some(r#"{"key": "value"}"#)
        );
    }

    #[test]
    fn nested_object() {
        assert_eq!(
            extract_json_object(r#"{"a": {"b": 1}}"#),
            Some(r#"{"a": {"b": 1}}"#)
        );
    }

    #[test]
    fn with_surrounding_text() {
        assert_eq!(
            extract_json_object(r#"blah {"key": 1} more text"#),
            Some(r#"{"key": 1}"#)
        );
    }

    #[test]
    fn no_json() {
        assert_eq!(extract_json_object("no json here"), None);
    }

    #[test]
    fn unclosed_brace() {
        assert_eq!(extract_json_object(r#"{"key": "#), None);
    }

    #[test]
    fn array_not_object() {
        assert_eq!(extract_json_object("[1, 2, 3]"), None);
    }
}
