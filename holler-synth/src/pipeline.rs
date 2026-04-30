//! Synthesis pipeline: load register config + corpus, rewrite via Claude, output JSONL.

use std::collections::HashMap;
use std::path::Path;

use futures::stream::{self, StreamExt};
use tracing::{info, warn};

use holler_common::types::{DiscoveredRegister, RegisterDiscoveryMap};

use crate::claude::{RewriteBackend, SynthError};
use crate::jsonl::{self, ChatTrainingExample};
use crate::progress::SynthProgress;

/// Cosine similarity between two strings (bag-of-words, case-insensitive).
/// Used to filter near-identical rewrites.
fn word_cosine_similarity(a: &str, b: &str) -> f64 {
    let words_a = bag_of_words(a);
    let words_b = bag_of_words(b);

    let all_words: std::collections::HashSet<&str> = words_a
        .keys()
        .chain(words_b.keys())
        .map(|s| s.as_str())
        .collect();

    if all_words.is_empty() {
        return 1.0;
    }

    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;

    for word in &all_words {
        let ca = *words_a.get(*word).unwrap_or(&0) as f64;
        let cb = *words_b.get(*word).unwrap_or(&0) as f64;
        dot += ca * cb;
        norm_a += ca * ca;
        norm_b += cb * cb;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        return 1.0;
    }

    dot / denom
}

fn bag_of_words(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for word in text.split_whitespace() {
        *counts.entry(word.to_lowercase()).or_insert(0) += 1;
    }
    counts
}

/// Load a registers file (JSON format, as output by the clustering labeler).
pub fn load_registers(path: &Path) -> Result<RegisterDiscoveryMap, SynthError> {
    let raw = std::fs::read_to_string(path)?;
    serde_json::from_str(&raw).map_err(SynthError::from)
}

/// Load corpus paragraphs from the JSON export (as produced by holler-corpus export).
/// Returns a map of paragraph_id -> text.
pub fn load_corpus_texts(path: &Path) -> Result<HashMap<String, String>, SynthError> {
    let raw = std::fs::read_to_string(path)?;
    let paragraphs: Vec<serde_json::Value> = serde_json::from_str(&raw)?;
    let mut map = HashMap::new();
    for p in paragraphs {
        if let (Some(id), Some(text)) = (p["id"].as_str(), p["text"].as_str()) {
            map.insert(id.to_string(), text.to_string());
        }
    }
    Ok(map)
}

/// A paragraph ready for rewriting, with all data owned.
struct WorkItem {
    para_id: String,
    idx: usize,
    text: String,
    preceding: Option<String>,
    following: Option<String>,
}

/// Result of a single paragraph rewrite attempt.
struct RewriteResult {
    para_id: String,
    outcome: RewriteOutcome,
}

enum RewriteOutcome {
    Success {
        rewrite: String,
        original: String,
        preceding: Option<String>,
        following: Option<String>,
    },
    Skipped,
    Failed,
}

/// Run synthesis for a single register.
///
/// For each paragraph in the register:
/// 1. Look up its text and flanking paragraphs
/// 2. Send to Claude for rewriting (up to `concurrency` in parallel)
/// 3. Filter near-identical rewrites (cosine > similarity_threshold)
/// 4. Write as Together AI chat JSONL training example
///
/// Supports resumption via progress file.
pub async fn synthesize_register(
    client: &dyn RewriteBackend,
    register: &DiscoveredRegister,
    corpus_texts: &HashMap<String, String>,
    output_dir: &Path,
    similarity_threshold: f64,
    concurrency: usize,
    max_items: Option<usize>,
    max_failures: Option<usize>,
    max_consecutive_failures: Option<usize>,
    retry_failed: bool,
) -> Result<SynthProgress, SynthError> {
    std::fs::create_dir_all(output_dir)?;

    let jsonl_path = output_dir.join(format!("{}.jsonl", register.name));
    let progress_path = SynthProgress::file_path(output_dir, &register.name);

    let mut progress = SynthProgress::load(&progress_path)
        .unwrap_or_else(|_| SynthProgress::new(&register.name, register.paragraph_ids.len()));

    let para_ids: Vec<&str> = register
        .paragraph_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();

    // Build work items: owned strings for each pending paragraph
    let pending_items = para_ids
        .iter()
        .enumerate()
        .filter(|(_, id)| {
            if retry_failed {
                !progress.completed_ids.contains(**id) && !progress.skipped_ids.contains(**id)
            } else {
                !progress.is_done(id)
            }
        })
        .filter_map(|(idx, &para_id)| {
            let text = corpus_texts.get(para_id)?.clone();
            let preceding = if idx > 0 {
                para_ids
                    .get(idx - 1)
                    .and_then(|id| corpus_texts.get(*id))
                    .cloned()
            } else {
                None
            };
            let following = if idx + 1 < para_ids.len() {
                para_ids
                    .get(idx + 1)
                    .and_then(|id| corpus_texts.get(*id))
                    .cloned()
            } else {
                None
            };
            Some(WorkItem {
                para_id: para_id.to_string(),
                idx,
                text,
                preceding,
                following,
            })
        });
    let work_items: Vec<WorkItem> = match max_items {
        Some(limit) => pending_items.take(limit).collect(),
        None => pending_items.collect(),
    };

    let total = para_ids.len();
    let remaining = work_items.len();
    let concurrency = concurrency.max(1);

    info!(
        register = %register.name,
        total,
        remaining,
        concurrency,
        max_items,
        max_failures,
        max_consecutive_failures,
        retry_failed,
        "starting synthesis"
    );

    // Stream work items with bounded concurrency.
    // Each item spawns a Claude CLI rewrite; up to `concurrency` run in parallel.
    // Results are collected and written sequentially to avoid file corruption.
    let mut result_stream = stream::iter(work_items)
        .map(|item| {
            let threshold = similarity_threshold;
            async move {
                info!(
                    para_id = %item.para_id,
                    idx = item.idx + 1,
                    total,
                    "rewriting paragraph"
                );

                let result = client
                    .rewrite_paragraph(
                        &item.text,
                        item.preceding.as_deref(),
                        item.following.as_deref(),
                    )
                    .await;

                RewriteResult {
                    para_id: item.para_id,
                    outcome: match result {
                        Ok(rewrite) => {
                            let similarity = word_cosine_similarity(&item.text, &rewrite);
                            if similarity > threshold {
                                info!(
                                    similarity = format!("{:.3}", similarity),
                                    "skipping, too similar"
                                );
                                RewriteOutcome::Skipped
                            } else {
                                RewriteOutcome::Success {
                                    rewrite,
                                    original: item.text,
                                    preceding: item.preceding,
                                    following: item.following,
                                }
                            }
                        }
                        Err(e) => {
                            warn!(error = %e, "rewrite failed");
                            RewriteOutcome::Failed
                        }
                    },
                }
            }
        })
        .buffer_unordered(concurrency);

    // Drain results, writing progress + JSONL sequentially
    let mut run_failures = 0usize;
    let mut consecutive_failures = 0usize;

    while let Some(result) = result_stream.next().await {
        match result.outcome {
            RewriteOutcome::Success {
                rewrite,
                original,
                preceding,
                following,
            } => {
                // Mark completed BEFORE appending JSONL. If we crash between
                // these two operations, we lose one training example (harmless)
                // rather than duplicating it (corrupts training data).
                progress.mark_completed(&result.para_id);
                progress.save(&progress_path)?;
                let example = ChatTrainingExample::from_pair(
                    &rewrite,
                    &original,
                    preceding.as_deref(),
                    following.as_deref(),
                );
                jsonl::append_jsonl(&jsonl_path, &example)?;
                consecutive_failures = 0;
            }
            RewriteOutcome::Skipped => {
                progress.mark_skipped(&result.para_id);
                progress.save(&progress_path)?;
                consecutive_failures = 0;
            }
            RewriteOutcome::Failed => {
                progress.mark_failed(&result.para_id);
                progress.save(&progress_path)?;
                run_failures += 1;
                consecutive_failures += 1;

                if max_failures.is_some_and(|limit| run_failures >= limit) {
                    warn!(
                        register = %register.name,
                        run_failures,
                        "stopping synthesis because max failures was reached"
                    );
                    break;
                }

                if max_consecutive_failures.is_some_and(|limit| consecutive_failures >= limit) {
                    warn!(
                        register = %register.name,
                        consecutive_failures,
                        "stopping synthesis because max consecutive failures was reached"
                    );
                    break;
                }
            }
        }
    }

    info!(
        register = %register.name,
        usable = progress.usable_count(),
        skipped = progress.skipped_ids.len(),
        failed = progress.failed_ids.len(),
        "synthesis complete"
    );

    Ok(progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_similarity_identical() {
        let sim = word_cosine_similarity("the cat sat on the mat", "the cat sat on the mat");
        assert!((sim - 1.0).abs() < 0.001);
    }

    #[test]
    fn cosine_similarity_different() {
        let sim = word_cosine_similarity(
            "the cat sat on the mat",
            "a dog ran through the park quickly",
        );
        assert!(sim < 0.5, "expected low similarity, got {sim}");
    }

    #[test]
    fn cosine_similarity_partial_overlap() {
        let sim = word_cosine_similarity("the cat sat on the mat", "the cat ran on the floor");
        assert!(
            sim > 0.3 && sim < 0.9,
            "expected moderate similarity, got {sim}"
        );
    }

    #[test]
    fn cosine_similarity_empty() {
        let sim = word_cosine_similarity("", "");
        assert!((sim - 1.0).abs() < 0.001); // both empty = identical
    }
}
