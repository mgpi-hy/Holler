/// Configuration for the paragraph chunker.
#[derive(Clone, Debug)]
pub struct ChunkerConfig {
    pub min_words: usize,
    pub max_words: usize,
    pub merge_short: bool,
    pub group_dialogue: bool,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            min_words: 10,
            max_words: 1000,
            merge_short: true,
            group_dialogue: true,
        }
    }
}

/// Returns true if the trimmed paragraph text looks like dialogue.
/// Dialogue: starts with `"` (curly open), `"` (straight), or `'` only when the line
/// also contains a closing `'` or `"` (avoids matching possessives / contractions at
/// the start of a sentence fragment).
fn is_dialogue(text: &str) -> bool {
    let t = text.trim();
    if t.starts_with('\u{201C}') || t.starts_with('"') {
        return true;
    }
    if t.starts_with('\'') {
        // Only count as dialogue if there's a matching close on the same line.
        return t[1..].contains('\'') || t[1..].contains('"') || t[1..].contains('\u{201D}');
    }
    false
}

/// Count words (whitespace-delimited tokens).
fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

/// Count sentences heuristically: look for `. `, `." `, `?' `, `!" ` etc.
pub fn count_sentences(text: &str) -> u32 {
    // Simple approach: count sentence-ending punctuation followed by whitespace or end.
    let chars: Vec<char> = text.chars().collect();
    let mut count = 0usize;
    let len = chars.len();
    let mut i = 0;
    while i < len {
        let c = chars[i];
        if c == '.' || c == '?' || c == '!' {
            // Accept ." or ?' or !" patterns, plus bare ". " or "? " etc.
            let next = chars.get(i + 1).copied();
            let after = chars.get(i + 2).copied();
            match next {
                None => {
                    // End of string after punctuation.
                    count += 1;
                }
                Some('"') | Some('\u{201D}') | Some('\'') => {
                    // Closing quote after sentence punct.
                    count += 1;
                }
                Some(' ') | Some('\n') => {
                    // Standard ". " pattern; require next char is uppercase or EOL.
                    if let Some(a) = after {
                        if a.is_uppercase() || a == '\n' {
                            count += 1;
                        }
                    } else {
                        count += 1;
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    // Minimum 1 sentence if any text exists.
    if count == 0 && !text.trim().is_empty() {
        1
    } else {
        count as u32
    }
}

/// Find the sentence boundary nearest to the midpoint of `text`.
/// Looks for `. ` followed by capital, or `." `, `?' `, `!" `.
/// Returns a byte index to split at (exclusive of trailing whitespace on left side).
fn find_split_point(text: &str) -> Option<usize> {
    let mid = text.len() / 2;
    let mut best: Option<(usize, usize)> = None; // (split_pos, distance_from_mid)

    let chars: Vec<char> = text.chars().collect();
    let char_count = chars.len();

    // Build a byte-offset list for each char position.
    let mut byte_offsets: Vec<usize> = Vec::with_capacity(char_count + 1);
    {
        let mut offset = 0usize;
        for c in &chars {
            byte_offsets.push(offset);
            offset += c.len_utf8();
        }
        byte_offsets.push(offset); // sentinel: total length
    }

    for ci in 0..char_count {
        let c = chars[ci];
        if c != '.' && c != '?' && c != '!' {
            continue;
        }

        // Determine the byte position right after this punctuation (plus closing quote if present).
        let next_char = chars.get(ci + 1).copied();
        let after_char = chars.get(ci + 2).copied();

        let split_byte = match next_char {
            Some('"') | Some('\u{201D}') | Some('\'') => {
                // e.g. `." ` — split after the quote + following space
                let after_byte = byte_offsets[ci + 2];
                if after_char == Some(' ') {
                    // split point is start of next sentence
                    byte_offsets.get(ci + 3).copied().unwrap_or(text.len())
                } else {
                    after_byte
                }
            }
            Some(' ') | Some('\n') => {
                // Standard `.  ` — only valid if next non-space char is uppercase.
                if let Some(a) = after_char {
                    if a.is_uppercase() {
                        byte_offsets[ci + 2]
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            None => text.len(),
            _ => continue,
        };

        let dist = if split_byte > mid {
            split_byte - mid
        } else {
            mid - split_byte
        };
        if best.is_none() || dist < best.unwrap().1 {
            best = Some((split_byte, dist));
        }
    }

    best.map(|(pos, _)| pos)
}

/// Split a paragraph that exceeds max_words at the sentence boundary nearest to the midpoint,
/// recursively until all pieces are within max_words.
fn split_long(text: &str, max_words: usize) -> Vec<String> {
    if word_count(text) <= max_words {
        return vec![text.to_string()];
    }
    match find_split_point(text) {
        Some(pos) if pos > 0 && pos < text.len() => {
            let left = text[..pos].trim().to_string();
            let right = text[pos..].trim().to_string();
            let mut result = split_long(&left, max_words);
            result.extend(split_long(&right, max_words));
            result
        }
        // No good split point found — return as-is rather than corrupting data.
        _ => vec![text.to_string()],
    }
}

/// Main chunking function. Takes raw text and returns cleaned paragraph strings.
pub fn chunk_text(text: &str, config: &ChunkerConfig) -> Vec<String> {
    // Normalize line endings: \r\n -> \n, then lone \r -> \n
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");

    // 1. Split on double-newline.
    let raw_paras: Vec<&str> = normalized
        .split("\n\n")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    if raw_paras.is_empty() {
        return vec![];
    }

    // 2 & 3. Classify and group consecutive dialogue paragraphs.
    let grouped: Vec<String> = if config.group_dialogue {
        let mut out: Vec<String> = Vec::new();
        let mut dialogue_buf: Vec<&str> = Vec::new();

        for para in &raw_paras {
            if is_dialogue(para) {
                dialogue_buf.push(para);
            } else {
                if !dialogue_buf.is_empty() {
                    out.push(dialogue_buf.join("\n\n"));
                    dialogue_buf.clear();
                }
                out.push(para.to_string());
            }
        }
        if !dialogue_buf.is_empty() {
            out.push(dialogue_buf.join("\n\n"));
        }
        out
    } else {
        raw_paras.iter().map(|s| s.to_string()).collect()
    };

    // 4. Merge non-dialogue paragraphs under min_words with predecessor.
    let merged: Vec<String> = if config.merge_short {
        let mut out: Vec<String> = Vec::new();
        for para in grouped {
            let wc = word_count(&para);
            let dialogue = is_dialogue(&para);
            if wc < config.min_words && !dialogue && !out.is_empty() {
                let last = out.last_mut().unwrap();
                last.push(' ');
                last.push_str(&para);
            } else {
                out.push(para);
            }
        }
        out
    } else {
        grouped
    };

    // 5. Split paragraphs over max_words.
    let mut final_paras: Vec<String> = Vec::new();
    for para in merged {
        if word_count(&para) > config.max_words {
            final_paras.extend(split_long(&para, config.max_words));
        } else {
            final_paras.push(para);
        }
    }

    // Strip again after all merges/splits.
    final_paras
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_double_newline_split() {
        let text = "First paragraph with enough words to pass the minimum threshold easily.\n\nSecond paragraph also has enough words here to stand on its own.\n\nThird paragraph contains more than ten words so it survives the merge pass.";
        let config = ChunkerConfig::default();
        let chunks = chunk_text(text, &config);
        assert_eq!(chunks.len(), 3);
        assert!(chunks[0].starts_with("First"));
        assert!(chunks[1].starts_with("Second"));
        assert!(chunks[2].starts_with("Third"));
    }

    #[test]
    fn test_dialogue_grouping() {
        let text = "She opened the door and walked into the brightly lit room where everyone waited.\n\n\"Hello,\" she said.\n\n\"Good morning,\" he replied.\n\n\"How are you?\" she asked.\n\nThe sun was bright outside and the garden looked wonderful in the morning light.";
        let config = ChunkerConfig::default();
        let chunks = chunk_text(text, &config);
        // Prose (11 words), dialogue block (3 grouped), prose (15 words)
        assert_eq!(chunks.len(), 3, "expected 3 chunks, got: {:?}", chunks);
        // The dialogue block should contain all three lines
        let dialogue_chunk = &chunks[1];
        assert!(dialogue_chunk.contains("Hello"));
        assert!(dialogue_chunk.contains("Good morning"));
        assert!(dialogue_chunk.contains("How are you"));
    }

    #[test]
    fn test_short_paragraph_merge() {
        let text = "This is a normal paragraph with enough words to stand alone comfortably.\n\nShort.\n\nAnother normal paragraph here with plenty of words to exceed the minimum threshold.";
        let config = ChunkerConfig {
            min_words: 10,
            merge_short: true,
            group_dialogue: false,
            ..Default::default()
        };
        let chunks = chunk_text(text, &config);
        // "Short." should merge into the first paragraph
        assert_eq!(chunks.len(), 2, "got: {:?}", chunks);
        assert!(chunks[0].contains("Short"));
    }

    #[test]
    fn test_long_paragraph_split() {
        // Build a paragraph well over 1000 words with sentence boundaries
        let sentence = "The quick brown fox jumps over the lazy dog near the riverbank. ";
        let long_text = sentence.repeat(60); // ~540 words per repeat * not quite — let's count
        // Each sentence is 13 words, 60 reps = 780 words, borderline. Use more.
        let long_text = sentence.repeat(100); // ~1300 words
        let config = ChunkerConfig {
            max_words: 500,
            min_words: 5,
            merge_short: false,
            group_dialogue: false,
        };
        let chunks = chunk_text(&long_text, &config);
        assert!(
            chunks.len() >= 2,
            "expected split, got {} chunks",
            chunks.len()
        );
        for chunk in &chunks {
            assert!(
                word_count(chunk) <= config.max_words + 20,
                "chunk too long: {} words",
                word_count(chunk)
            );
        }
    }

    #[test]
    fn test_mixed_dialogue_and_prose() {
        let text = "The old man sat by the fire and watched the flames dance in the cold winter night.\n\n\"Tell me a story,\" said the boy.\n\n\"Once upon a time,\" began the old man.\n\nThe night was quiet and cold outside the window and the stars were clear above the trees.\n\n\"Is it a sad story?\" asked the boy, looking up with wide curious eyes at the old man.\n\nThe old man shook his head slowly and smiled as if remembering something from long ago.";
        let config = ChunkerConfig::default();
        let chunks = chunk_text(text, &config);
        // prose(14w), dialogue(2 grouped), prose(16w), dialogue(1, 16w), prose(15w) = 5
        assert_eq!(chunks.len(), 5, "got: {:?}", chunks);
    }

    #[test]
    fn test_is_dialogue() {
        assert!(is_dialogue("\"Hello there.\""));
        assert!(is_dialogue("\u{201C}Hello there."));
        assert!(is_dialogue("'It was me,' she said."));
        assert!(!is_dialogue("It's raining today."));
        assert!(!is_dialogue("He walked away."));
    }

    #[test]
    fn test_no_double_newline_single_block() {
        let text = "Just one paragraph with no double newlines at all, so it stays as one chunk.";
        let config = ChunkerConfig::default();
        let chunks = chunk_text(text, &config);
        assert_eq!(chunks.len(), 1);
    }
}
