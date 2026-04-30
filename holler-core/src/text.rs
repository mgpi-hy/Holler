pub(crate) fn byte_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }

    let end = text
        .char_indices()
        .map(|(idx, _)| idx)
        .take_while(|idx| *idx <= max_bytes)
        .last()
        .unwrap_or(0);
    &text[..end]
}

#[cfg(test)]
mod tests {
    use super::byte_prefix;

    #[test]
    fn byte_prefix_stops_at_utf8_boundary() {
        let text = "a".to_string() + &"\u{00e9}".repeat(100);

        let prefix = byte_prefix(&text, 200);

        assert!(prefix.len() <= 200);
        assert!(text.starts_with(prefix));
    }

    #[test]
    fn byte_prefix_returns_whole_short_text() {
        assert_eq!(byte_prefix("abc", 200), "abc");
    }
}
