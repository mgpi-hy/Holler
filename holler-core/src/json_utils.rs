/// Extract the first complete JSON object from text, handling nested braces.
/// Returns the slice containing the outermost `{...}` block, or None.
pub fn extract_json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let mut depth = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (i, ch) in text[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else {
                match ch {
                    '\\' => escaped = true,
                    '"' => in_string = false,
                    _ => {}
                }
            }
            continue;
        }

        match ch {
            '"' => in_string = true,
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

    #[test]
    fn braces_and_escaped_quotes_inside_strings_do_not_end_object() {
        let input =
            r#"prefix {"notes":"a } brace and an escaped \"{ quote","approved":false} suffix"#;
        assert_eq!(
            extract_json_object(input),
            Some(r#"{"notes":"a } brace and an escaped \"{ quote","approved":false}"#)
        );
    }
}
