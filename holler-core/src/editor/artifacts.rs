//! Generation-artifact checker. Runs after drafting+revision, before TestReader.
//!
//! Catches the class of issues that are mechanical bugs in the drafter
//! rather than editorial concerns: duplicated openings, exact sentence
//! repetition, paragraphs ending mid-clause. No API calls. Regex-level.

use crate::ledger::Ledger;
use crate::types::{Issue, IssueId, ParagraphId, ReaderFeedback, Severity};

/// Minimum shared opening length (in whitespace-split tokens) before two
/// consecutive paragraphs count as a duplicate-opening artifact.
const DUP_OPENING_MIN_TOKENS: usize = 30;

/// Minimum length (in words) of a sentence before exact repetition
/// anywhere in the story counts as an artifact. Short sentences
/// ("All right." / "Copy.") can legitimately recur.
const DUP_SENTENCE_MIN_WORDS: usize = 12;

/// Tokens that count as clean paragraph terminators. A paragraph ending
/// on none of these, and not a closing quote of dialogue, is flagged.
const TERMINAL_PUNCT: &[char] = &[
    '.', '!', '?', '"', '\u{201D}', '\u{2019}', ')', ']', '\u{2026}',
];

/// Run the artifact checker over the assembled story. Returns one
/// synthetic ReaderFeedback so the findings flow through the normal
/// aggregator + TargetedRevision path.
pub async fn run_artifact_check(
    ledger: &Ledger,
) -> Result<ReaderFeedback, crate::harness::HollerError> {
    let paragraph_ids = ledger.paragraph_ids_in_order().await?;

    let mut paragraphs: Vec<(ParagraphId, String)> = Vec::with_capacity(paragraph_ids.len());
    for id in &paragraph_ids {
        if let Some(text) = ledger.get_paragraph_text(id).await? {
            paragraphs.push((id.clone(), text));
        }
    }

    let mut issues = Vec::new();
    issues.extend(check_duplicate_openings(&paragraphs));
    issues.extend(check_repeated_sentences(&paragraphs));
    issues.extend(check_truncation(&paragraphs));

    Ok(ReaderFeedback {
        reader_id: "artifact_check".to_string(),
        overall_rating: if issues.is_empty() { 9 } else { 5 },
        structural_issues: issues,
        prose_issues: Vec::new(),
        strengths: Vec::new(),
        emotional_response: String::new(),
    })
}

/// Flag consecutive paragraphs that share >= DUP_OPENING_MIN_TOKENS
/// whitespace-separated tokens at their start. The drafter occasionally
/// emits the same opening twice and diverges; this is the cheapest way
/// to catch it.
fn check_duplicate_openings(paragraphs: &[(ParagraphId, String)]) -> Vec<Issue> {
    let mut issues = Vec::new();

    for window in paragraphs.windows(2) {
        let (a_id, a_text) = &window[0];
        let (b_id, b_text) = &window[1];

        let shared = shared_opening_tokens(a_text, b_text);
        if shared >= DUP_OPENING_MIN_TOKENS {
            issues.push(Issue {
                id: IssueId::new(),
                paragraphs: vec![a_id.clone(), b_id.clone()],
                severity: Severity::Critical,
                description: format!(
                    "Two consecutive paragraphs share {} tokens of identical opening text. \
                     This is almost certainly a drafter artifact (double-commit or retry). \
                     Rewrite the second paragraph so it does not reuse the first paragraph's opening.",
                    shared
                ),
            });
        }
    }

    issues
}

fn shared_opening_tokens(a: &str, b: &str) -> usize {
    let mut count = 0;
    for (ta, tb) in a.split_whitespace().zip(b.split_whitespace()) {
        if ta == tb {
            count += 1;
        } else {
            break;
        }
    }
    count
}

/// Flag exact repeated sentences (length >= DUP_SENTENCE_MIN_WORDS)
/// anywhere in the story. A single long sentence reappearing verbatim
/// in a later paragraph is almost always a bug.
fn check_repeated_sentences(paragraphs: &[(ParagraphId, String)]) -> Vec<Issue> {
    use std::collections::HashMap;

    // sentence -> list of (paragraph_id, position)
    let mut index: HashMap<String, Vec<ParagraphId>> = HashMap::new();

    for (pid, text) in paragraphs {
        for sentence in split_sentences(text) {
            let word_count = sentence.split_whitespace().count();
            if word_count < DUP_SENTENCE_MIN_WORDS {
                continue;
            }
            let normalized = sentence.trim().to_string();
            index.entry(normalized).or_default().push(pid.clone());
        }
    }

    index
        .into_iter()
        .filter(|(_, pids)| pids.len() >= 2)
        .map(|(sentence, pids)| {
            let preview: String = sentence.chars().take(120).collect();
            Issue {
                id: IssueId::new(),
                paragraphs: pids,
                severity: Severity::Major,
                description: format!(
                    "The sentence \"{}...\" appears verbatim in multiple paragraphs. \
                     Rewrite the later occurrence so the sentence is not repeated word-for-word.",
                    preview
                ),
            }
        })
        .collect()
}

/// Naive sentence split on terminal punctuation followed by whitespace.
fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();

    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        current.push(c);

        // Sentence ends when terminal punctuation is followed by whitespace
        // or end-of-string. Handles "word. Word" and "word." at end.
        if matches!(c, '.' | '!' | '?') && (i + 1 >= chars.len() || chars[i + 1].is_whitespace()) {
            let trimmed = current.trim().to_string();
            if !trimmed.is_empty() {
                sentences.push(trimmed);
            }
            current.clear();
        }
        i += 1;
    }

    let trimmed = current.trim().to_string();
    if !trimmed.is_empty() {
        sentences.push(trimmed);
    }

    sentences
}

/// Flag paragraphs that end without terminal punctuation. These are
/// almost always truncation artifacts from the drafter hitting a token
/// cap or returning an incomplete response. Legitimate mid-clause
/// stylistic endings exist (rare) but are worth surfacing for review.
fn check_truncation(paragraphs: &[(ParagraphId, String)]) -> Vec<Issue> {
    paragraphs
        .iter()
        .filter_map(|(pid, text)| {
            let trimmed = text.trim_end();
            let last_char = trimmed.chars().last()?;
            if TERMINAL_PUNCT.contains(&last_char) {
                return None;
            }
            if last_char == ',' || last_char.is_alphabetic() {
                Some(Issue {
                    id: IssueId::new(),
                    paragraphs: vec![pid.clone()],
                    severity: Severity::Major,
                    description: format!(
                        "Paragraph ends without terminal punctuation (last character: '{}'). \
                         Likely a drafter truncation artifact; verify the paragraph is complete \
                         and rewrite if the final sentence was cut off.",
                        last_char
                    ),
                })
            } else {
                None
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_paragraphs(texts: &[&str]) -> Vec<(ParagraphId, String)> {
        texts
            .iter()
            .enumerate()
            .map(|(i, t)| (ParagraphId(format!("p{}", i)), t.to_string()))
            .collect()
    }

    #[test]
    fn flags_duplicate_opening() {
        let paragraphs = make_paragraphs(&[
            "The kettle had been filled and set on the back burner. Above the sink \
             the window showed a slat of the neighbor's redwood fence and, higher up, \
             a section of cloud that had not moved since she sat down. On the counter \
             a phone lay face up. She did not touch it.",
            "The kettle had been filled and set on the back burner. Above the sink \
             the window showed a slat of the neighbor's redwood fence and, higher up, \
             a section of cloud that had not moved since she sat down. The kettle clicked. \
             Margot did not turn the burner down.",
        ]);
        let issues = check_duplicate_openings(&paragraphs);
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].severity, Severity::Critical);
        assert_eq!(issues[0].paragraphs.len(), 2);
    }

    #[test]
    fn does_not_flag_distinct_paragraphs() {
        let paragraphs = make_paragraphs(&[
            "She picked up the key. The key was cold in her hand.",
            "He looked at the gate. The dog had not moved.",
        ]);
        assert!(check_duplicate_openings(&paragraphs).is_empty());
    }

    #[test]
    fn flags_repeated_long_sentence() {
        let sentence =
            "The coroner's door stayed closed and the light beneath it did not change all night.";
        let paragraphs = make_paragraphs(&[
            &format!("{} She kept typing.", sentence),
            &format!("She stood up. {} She sat back down.", sentence),
        ]);
        let issues = check_repeated_sentences(&paragraphs);
        assert_eq!(issues.len(), 1);
        assert!(issues[0].paragraphs.len() >= 2);
    }

    #[test]
    fn ignores_short_repeated_dialogue() {
        let paragraphs = make_paragraphs(&["\"All right.\"", "\"All right.\""]);
        assert!(check_repeated_sentences(&paragraphs).is_empty());
    }

    #[test]
    fn flags_trailing_comma_truncation() {
        let paragraphs =
            make_paragraphs(&["She opened the envelope and took out the cover sheet,"]);
        let issues = check_truncation(&paragraphs);
        assert_eq!(issues.len(), 1);
    }

    #[test]
    fn accepts_clean_terminal_period() {
        let paragraphs = make_paragraphs(&["She opened the envelope."]);
        assert!(check_truncation(&paragraphs).is_empty());
    }

    #[test]
    fn accepts_closing_quote_dialogue() {
        let paragraphs = make_paragraphs(&["\"All right,\" she said, and hung up.\""]);
        assert!(check_truncation(&paragraphs).is_empty());
    }
}
