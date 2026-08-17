//! Story-level lexical audit. Counts n-gram frequencies, phrase-template
//! occurrences, and single-mention proper nouns across the full assembled
//! story. No API calls. Pure Rust.
//!
//! Motivation: a single Sonnet reader evaluating a 10k-word story reads
//! it as a human reader would, which means they notice what they notice.
//! They do not run a counter against "she said the way..." and flag that
//! it fires four times. They do not track every proper-noun introduction
//! and check each for payoff. This module does.

use std::collections::HashMap;

use regex::Regex;

use crate::ledger::Ledger;
use crate::types::{Issue, IssueId, ParagraphId, ReaderFeedback, Severity};

/// An n-gram (4-word sequence) must appear at least this many times to
/// be flagged. Tuned to catch devices like "the way she had" while not
/// flagging ordinary fiction phrases.
const NGRAM_MIN_OCCURRENCES: usize = 6;

/// A phrase template (regex pattern) must match at least this many times
/// to be flagged. Templates are more specific than raw n-grams so the
/// threshold is lower.
const TEMPLATE_MIN_OCCURRENCES: usize = 4;

/// Proper nouns (two-capitalized-word sequences) appearing exactly this
/// many times anywhere in the story are flagged as potential dropped
/// plants. A character introduced once and never returned to is often
/// a dropped thread.
const PROPER_NOUN_SOLO_THRESHOLD: usize = 1;

/// Minimum length of a proper noun in characters before it's considered.
const PROPER_NOUN_MIN_CHARS: usize = 6;

/// Words to ignore when scanning n-grams because they produce too many
/// false positives. Narrow list: only structural high-frequency phrases
/// where a sixth occurrence is still unremarkable.
const NGRAM_IGNORELIST: &[&str] = &[
    "one of the other",
    "the back of her",
    "the edge of the",
    "out of the corner",
    "in front of her",
    "at the edge of",
    "the top of the",
    "the side of the",
];

/// Words that appear capitalized as sentence starters and should not
/// count toward proper-noun detection. This list is deliberately short;
/// English sentence-starters are easy to filter by surrounding context.
const STARTER_WORDS: &[&str] = &[
    "She",
    "He",
    "They",
    "It",
    "The",
    "This",
    "That",
    "These",
    "Those",
    "Her",
    "His",
    "Their",
    "What",
    "When",
    "Where",
    "Why",
    "How",
    "Then",
    "Now",
    "There",
    "Here",
    "Yes",
    "No",
    "And",
    "But",
    "Through",
    "Under",
    "Over",
    "Inside",
    "Outside",
    "Behind",
    "Before",
    "After",
    "Above",
    "Below",
    "Between",
    "Across",
    "Around",
    "Along",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Run the lexical audit across the assembled story. Returns one
/// synthetic ReaderFeedback so the findings flow through the normal
/// aggregator + TargetedRevision path.
pub async fn run_lexical_audit(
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
    issues.extend(check_ngram_frequency(&paragraphs));
    issues.extend(check_phrase_templates(&paragraphs));
    issues.extend(check_dropped_plants(&paragraphs));

    Ok(ReaderFeedback {
        reader_id: "lexical_audit".to_string(),
        overall_rating: if issues.is_empty() { 9 } else { 6 },
        structural_issues: issues,
        prose_issues: Vec::new(),
        strengths: Vec::new(),
        emotional_response: String::new(),
    })
}

/// Count 4-word n-grams across the story, flag any appearing more than
/// NGRAM_MIN_OCCURRENCES times. Records which paragraphs each flagged
/// n-gram appears in so TargetedRevision knows where to rewrite.
fn check_ngram_frequency(paragraphs: &[(ParagraphId, String)]) -> Vec<Issue> {
    // ngram -> list of paragraphs it appears in (with count per paragraph)
    let mut ngram_occurrences: HashMap<String, Vec<ParagraphId>> = HashMap::new();

    for (pid, text) in paragraphs {
        let lower = text.to_lowercase();
        let tokens: Vec<&str> = lower.split_whitespace().collect();
        for window in tokens.windows(4) {
            let ngram = window.join(" ");
            // Strip trailing punctuation tokens like "she said."
            let cleaned = strip_edge_punctuation(&ngram);
            if is_low_content_ngram(&cleaned) {
                continue;
            }
            ngram_occurrences
                .entry(cleaned)
                .or_default()
                .push(pid.clone());
        }
    }

    ngram_occurrences
        .into_iter()
        .filter(|(ngram, pids)| {
            pids.len() >= NGRAM_MIN_OCCURRENCES && !NGRAM_IGNORELIST.contains(&ngram.as_str())
        })
        .map(|(ngram, pids)| {
            // Dedup paragraph IDs but record total occurrence count in the description.
            let total = pids.len();
            let mut unique: Vec<ParagraphId> = pids.clone();
            unique.sort_by(|a, b| a.0.cmp(&b.0));
            unique.dedup();
            Issue {
                id: IssueId::new(),
                paragraphs: unique,
                severity: Severity::Major,
                description: format!(
                    "The phrase \"{}\" appears {} times across the story. \
                     This is a frequency tic. Rewrite some occurrences to vary the construction \
                     so the device does not announce itself.",
                    ngram, total
                ),
            }
        })
        .collect()
}

/// Naive check: skip ngrams whose content is mostly articles/prepositions/
/// pronouns. These recur legitimately.
fn is_low_content_ngram(ngram: &str) -> bool {
    let function_words = [
        "the", "a", "an", "and", "or", "but", "of", "in", "on", "at", "to", "for", "with", "by",
        "from", "as", "into", "onto", "off", "out", "she", "he", "it", "they", "her", "his",
        "their", "its", "was", "were", "is", "are", "had", "has", "have", "been", "not", "no",
        "yes", "so", "if", "then", "that", "this", "these", "those", "did", "do", "does", "done",
        "said", "went", "come", "came",
    ];
    let tokens: Vec<&str> = ngram.split_whitespace().collect();
    if tokens.is_empty() {
        return true;
    }
    let function_count = tokens.iter().filter(|t| function_words.contains(t)).count();
    function_count as f32 / tokens.len() as f32 >= 0.75
}

fn strip_edge_punctuation(s: &str) -> String {
    let trimmed: &str = s.trim_matches(|c: char| {
        matches!(
            c,
            '.' | ','
                | ';'
                | ':'
                | '!'
                | '?'
                | '"'
                | '\''
                | '('
                | ')'
                | '['
                | ']'
                | '\u{201C}'
                | '\u{201D}'
                | '\u{2019}'
                | '\u{2018}'
        )
    });
    trimmed.to_string()
}

/// Known AI-fiction tic patterns. Each pattern is a regex that matches
/// a device template; we count matches across the full story and flag
/// any exceeding TEMPLATE_MIN_OCCURRENCES.
fn phrase_templates() -> Vec<(&'static str, Regex)> {
    vec![
        // "the way hands/cursor/eyes went/moved/did" - device of
        // reifying action into its own self-reference
        (
            "the way X did / the way X was",
            Regex::new(r"(?i)\bthe way (?:she|he|it|they|\w+s?) (?:did|went|came|was|were|had|were not|did not|was not)\b").unwrap(),
        ),
        // Tautological self-reference: "the cursor did what a cursor did"
        (
            "X did what X did (tautology)",
            Regex::new(r"(?i)\bthe (\w+) did what (?:a |the )?(\w+) did\b").unwrap(),
        ),
        // "said it the way X said Y" — the simile of similes
        (
            "said it the way / said the way",
            Regex::new(r"(?i)\bsaid (?:it )?the way (?:she|he|they|\w+s?) (?:said|had|would)\b").unwrap(),
        ),
        // "at the rate her/his X was not X-ing" — negated-rate simile
        (
            "at the rate X was/was not Y",
            Regex::new(r"(?i)\bat the rate (?:her|his|their|the) \w+ (?:was|were) (?:not |barely )?(?:keeping|doing|holding)\b").unwrap(),
        ),
        // Countdown runs: "One hundred. Ninety-nine. Ninety-eight."
        // Flag if we see 4+ numeric countdowns in a row anywhere.
        (
            "countdown sequence",
            Regex::new(r"(?i)\b(?:one hundred|ninety[- ]?(?:nine|eight|seven|six|five|four|three|two|one)|eighty[- ]?(?:nine|eight|seven|six|five|four|three|two|one)|seventy[- ]?(?:nine|eight|seven|six|five|four|three|two|one))\.").unwrap(),
        ),
    ]
}

fn check_phrase_templates(paragraphs: &[(ParagraphId, String)]) -> Vec<Issue> {
    let templates = phrase_templates();
    let mut issues = Vec::new();

    for (name, re) in &templates {
        // per-template: collect (paragraph_id, count) occurrences
        let mut occurrences: HashMap<ParagraphId, usize> = HashMap::new();
        for (pid, text) in paragraphs {
            let n = re.find_iter(text).count();
            if n > 0 {
                *occurrences.entry(pid.clone()).or_insert(0) += n;
            }
        }
        let total: usize = occurrences.values().sum();
        if total >= TEMPLATE_MIN_OCCURRENCES {
            let mut pids: Vec<ParagraphId> = occurrences.keys().cloned().collect();
            pids.sort_by(|a, b| a.0.cmp(&b.0));
            issues.push(Issue {
                id: IssueId::new(),
                paragraphs: pids,
                severity: Severity::Major,
                description: format!(
                    "The device \"{}\" fires {} times across the story. \
                     This is a signature construction used past the point where it earns \
                     its place. Rewrite at least half of the occurrences so the pattern is \
                     not the reader's takeaway.",
                    name, total
                ),
            });
        }
    }

    issues
}

/// Find two-capitalized-word sequences (likely proper nouns) that appear
/// exactly PROPER_NOUN_SOLO_THRESHOLD times in the story. A proper noun
/// introduced once and never returned to is a candidate for a dropped
/// plant. False positives are real (some names legitimately appear only
/// once in minor-role contexts) but this surfaces the Danny Osterhaus
/// class of issue.
fn check_dropped_plants(paragraphs: &[(ParagraphId, String)]) -> Vec<Issue> {
    // Match two capitalized words in sequence, not preceded by sentence start.
    // Example: "Danny Osterhaus", "Vivian Park", "Adrian Wex"
    let re = Regex::new(r"\b([A-Z][a-z]{1,}) ([A-Z][a-z]{1,})\b").unwrap();

    let mut occurrences: HashMap<String, Vec<ParagraphId>> = HashMap::new();

    for (pid, text) in paragraphs {
        for caps in re.captures_iter(text) {
            let full = &caps[0];
            let first = &caps[1];
            let second = &caps[2];

            if full.len() < PROPER_NOUN_MIN_CHARS {
                continue;
            }
            if STARTER_WORDS.contains(&first) || STARTER_WORDS.contains(&second) {
                continue;
            }

            occurrences
                .entry(full.to_string())
                .or_default()
                .push(pid.clone());
        }
    }

    occurrences
        .into_iter()
        .filter(|(_, pids)| pids.len() == PROPER_NOUN_SOLO_THRESHOLD)
        .map(|(name, pids)| Issue {
            id: IssueId::new(),
            paragraphs: pids,
            severity: Severity::Minor,
            description: format!(
                "The name \"{}\" appears exactly once in the story. \
                 This may be a dropped plant — a character or entity introduced and \
                 then not returned to. If this is the reader's only encounter with \
                 \"{}\", either remove the reference or ensure it is paid off elsewhere.",
                name, name
            ),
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
    fn flags_repeated_four_gram() {
        // "the white fence was" repeated 7 times
        let mut paragraphs = Vec::new();
        for i in 0..7 {
            paragraphs.push((
                ParagraphId(format!("p{}", i)),
                "She looked at the white fence was leaning a little to one side.".to_string(),
            ));
        }
        let issues = check_ngram_frequency(&paragraphs);
        assert!(!issues.is_empty(), "expected 4-gram frequency flag");
    }

    #[test]
    fn skips_low_content_ngram() {
        let mut paragraphs = Vec::new();
        for i in 0..8 {
            paragraphs.push((
                ParagraphId(format!("p{}", i)),
                "She did not do it. He did not do it.".to_string(),
            ));
        }
        // "she did not do" / "he did not do" are mostly function words
        // and should be filtered.
        let issues = check_ngram_frequency(&paragraphs);
        assert!(
            issues.is_empty(),
            "expected low-content n-grams to be filtered"
        );
    }

    #[test]
    fn flags_the_way_x_did_template() {
        let paragraphs = make_paragraphs(&[
            "She said it the way she had said it before.",
            "He answered the way he always had.",
            "They walked the way they did when nobody was watching.",
            "She typed the way she had typed for nine years.",
            "He looked at her the way he was looking at everyone now.",
        ]);
        let issues = check_phrase_templates(&paragraphs);
        assert!(!issues.is_empty());
    }

    #[test]
    fn flags_countdown_sequence() {
        let paragraphs = make_paragraphs(&[
            "One hundred. Ninety-nine. Ninety-eight. Ninety-seven. Ninety-six.",
            "Ninety-five. Ninety-four.",
        ]);
        let issues = check_phrase_templates(&paragraphs);
        assert!(
            issues.iter().any(|i| i.description.contains("countdown")),
            "expected countdown flag"
        );
    }

    #[test]
    fn flags_single_mention_proper_noun() {
        let paragraphs = make_paragraphs(&[
            "Margot opened the envelope. Vivian Park had told her about this.",
            "She went back to work. The deposition was the deposition.",
            "Danny Osterhaus had called but she had not called him back.",
            "She finished the page and saved.",
        ]);
        let issues = check_dropped_plants(&paragraphs);
        // Both "Vivian Park" and "Danny Osterhaus" appear once
        let names: Vec<&str> = issues.iter().map(|i| i.description.as_str()).collect();
        assert!(names.iter().any(|d| d.contains("Vivian Park")));
        assert!(names.iter().any(|d| d.contains("Danny Osterhaus")));
    }

    #[test]
    fn does_not_flag_repeated_proper_noun() {
        let paragraphs = make_paragraphs(&[
            "Margot Finch walked down the hall. Margot Finch opened the door.",
            "Margot Finch sat at the table.",
        ]);
        // Margot Finch appears 3 times → not a dropped plant
        let issues = check_dropped_plants(&paragraphs);
        assert!(
            !issues
                .iter()
                .any(|i| i.description.contains("Margot Finch"))
        );
    }

    #[test]
    fn skips_short_capitalized_pairs() {
        let paragraphs = make_paragraphs(&["Her Big Day was a Tuesday."]);
        // "Her Big" and "Big Day" are not real proper nouns; STARTER
        // filtering + length filtering should drop them.
        let issues = check_dropped_plants(&paragraphs);
        assert!(issues.is_empty() || issues.iter().all(|i| !i.description.contains("Her Big")));
    }
}
