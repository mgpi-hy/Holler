//! Synthesis pipeline: load register config + corpus, rewrite via Claude, output JSONL.

use std::collections::HashMap;
use std::path::Path;

use futures::stream::{self, StreamExt};
use tracing::{info, warn};

use chrono::Utc;
use holler_common::types::{
    CorpusExportRow, DatasetSplit, DiscoveredRegister, GenerationProvenance,
    MIRROR_RECORD_SCHEMA_VERSION, MirrorRecord, MirrorRegisterRef, MirrorSourceRef,
    PairDisposition, PairQuality, RegisterDiscoveryMap,
};
use serde::Deserialize;

use crate::claude::{MirrorBackend, RewriteBackend, SynthError};
use crate::jsonl::{self, ChatTrainingExample};
use crate::pair_store::{AttemptRecord, PairStore, mirror_pair_id, sha256_hex};
use crate::progress::{SynthProgress, validate_register_filename};
use crate::prompts;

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

#[derive(Clone, Debug, Deserialize)]
pub struct PreparedCorpusRow {
    #[serde(flatten)]
    pub corpus: CorpusExportRow,
    pub component_id: String,
    pub split: DatasetSplit,
}

pub fn load_prepared_corpus(path: &Path) -> Result<HashMap<String, PreparedCorpusRow>, SynthError> {
    let raw = std::fs::read_to_string(path)?;
    let mut rows = HashMap::new();
    for (line_index, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: PreparedCorpusRow = serde_json::from_str(line).map_err(|error| {
            SynthError::Config(format!(
                "{}:{}: invalid prepared corpus row: {error}",
                path.display(),
                line_index + 1
            ))
        })?;
        let id = row.corpus.paragraph_id.0.clone();
        if rows.insert(id.clone(), row).is_some() {
            return Err(SynthError::Config(format!(
                "duplicate paragraph_id {id} in {}",
                path.display()
            )));
        }
    }
    if rows.is_empty() {
        return Err(SynthError::Config(format!(
            "prepared corpus {} is empty",
            path.display()
        )));
    }
    Ok(rows)
}

#[derive(Clone, Debug)]
pub struct MirrorGenerationConfig {
    pub backend: String,
    pub backend_version: Option<String>,
    pub model: String,
    pub model_revision: Option<String>,
    pub prompt_id: String,
    pub prompt_sha256: String,
    pub generator_contract_sha256: String,
    pub run_config_sha256: String,
    pub temperature: Option<f32>,
    pub seed: Option<u64>,
    pub variant: u16,
    pub lexical_copy_ceiling: f64,
    pub min_length_ratio: f64,
    pub max_length_ratio: f64,
    pub concurrency: usize,
    pub max_items: Option<usize>,
    pub max_failures: Option<usize>,
    pub allow_partial: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MirrorGenerationSummary {
    pub requested: usize,
    pub created: usize,
    pub already_present: usize,
    pub rejected: usize,
    pub failed: usize,
}

#[derive(Clone)]
struct MirrorWorkItem {
    pair_id: String,
    attempt: u32,
    request_sha256: String,
    row: PreparedCorpusRow,
    preceding: Option<String>,
    following: Option<String>,
}

enum MirrorOutcome {
    Created(MirrorRecord),
    Rejected(MirrorRecord),
    Failed {
        pair_id: String,
        paragraph_id: String,
        attempt: u32,
        request_sha256: String,
        error: String,
    },
}

/// Generate crash-safe canonical mirror records. JSONL is deliberately not
/// written here; it is a deterministic derivative assembled after validation.
pub async fn synthesize_mirror_records(
    client: &dyn MirrorBackend,
    register: &DiscoveredRegister,
    corpus: &HashMap<String, PreparedCorpusRow>,
    store: &PairStore,
    config: &MirrorGenerationConfig,
) -> Result<MirrorGenerationSummary, SynthError> {
    if !(0.0..=1.0).contains(&config.lexical_copy_ceiling)
        || config.min_length_ratio <= 0.0
        || config.max_length_ratio < config.min_length_ratio
    {
        return Err(SynthError::Config(
            "invalid mirror quality thresholds".to_string(),
        ));
    }

    let mut summary = MirrorGenerationSummary::default();
    let mut work_items = Vec::new();
    for paragraph_id in &register.paragraph_ids {
        let row = corpus.get(&paragraph_id.0).ok_or_else(|| {
            SynthError::Config(format!(
                "register {} references missing paragraph {}",
                register.name, paragraph_id
            ))
        })?;
        let computed_target_hash = sha256_hex(row.corpus.text.as_bytes());
        if computed_target_hash != row.corpus.text_sha256 {
            return Err(SynthError::Config(format!(
                "paragraph {} target hash mismatch",
                paragraph_id
            )));
        }
        let pair_id = mirror_pair_id(
            &computed_target_hash,
            &register.id,
            &config.generator_contract_sha256,
            config.variant,
            MIRROR_RECORD_SCHEMA_VERSION,
        );
        summary.requested += 1;
        if store
            .get_pair(&pair_id)
            .map_err(|error| SynthError::Config(error.to_string()))?
            .is_some()
        {
            summary.already_present += 1;
            continue;
        }
        let preceding = resolve_neighbor(corpus, row, row.corpus.preceding_id.as_ref())?;
        let following = resolve_neighbor(corpus, row, row.corpus.following_id.as_ref())?;
        let attempt = store
            .next_attempt(&pair_id)
            .map_err(|error| SynthError::Config(error.to_string()))?;
        let request_sha256 = sha256_hex(
            prompts::extraction_prompt(
                &row.corpus.text,
                preceding.as_deref(),
                following.as_deref(),
            )
            .as_bytes(),
        );
        work_items.push(MirrorWorkItem {
            pair_id,
            attempt,
            request_sha256,
            row: row.clone(),
            preceding,
            following,
        });
    }
    if let Some(limit) = config.max_items {
        work_items.truncate(limit);
    }

    let register_ref = MirrorRegisterRef {
        id: register.id.clone(),
        name: register.name.clone(),
        description: register.description.clone(),
    };
    let mut results = stream::iter(work_items)
        .map(|item| {
            let register_ref = register_ref.clone();
            async move {
                let generation = client
                    .generate_mirror(
                        &item.row.corpus.text,
                        item.preceding.as_deref(),
                        item.following.as_deref(),
                    )
                    .await;
                match generation {
                    Ok(generation) => {
                        let input_sha256 = sha256_hex(generation.input_text.as_bytes());
                        let target_sha256 = sha256_hex(item.row.corpus.text.as_bytes());
                        let lexical_overlap =
                            word_cosine_similarity(&generation.input_text, &item.row.corpus.text);
                        let target_words = item.row.corpus.text.split_whitespace().count().max(1);
                        let input_words = generation.input_text.split_whitespace().count();
                        let length_ratio = input_words as f64 / target_words as f64;
                        let mut reasons = Vec::new();
                        if lexical_overlap > config.lexical_copy_ceiling {
                            reasons.push("lexical_copy_ceiling".to_string());
                        }
                        if length_ratio < config.min_length_ratio
                            || length_ratio > config.max_length_ratio
                        {
                            reasons.push("length_ratio".to_string());
                        }
                        let rejected = !reasons.is_empty();
                        let record = MirrorRecord {
                            schema_version: MIRROR_RECORD_SCHEMA_VERSION,
                            pair_id: item.pair_id,
                            source: MirrorSourceRef {
                                corpus_id: item.row.corpus.corpus_id.clone(),
                                paragraph_id: item.row.corpus.paragraph_id.clone(),
                                author: item.row.corpus.author.clone(),
                                work: item.row.corpus.work.clone(),
                                work_id: item.row.corpus.work_id.clone(),
                                index: item.row.corpus.index,
                                target_sha256: target_sha256.clone(),
                                preceding_id: item.row.corpus.preceding_id.clone(),
                                following_id: item.row.corpus.following_id.clone(),
                                rights: item.row.corpus.source.rights.clone(),
                            },
                            register: register_ref,
                            split: item.row.split,
                            variant: config.variant,
                            content_mirror: generation.content,
                            input_text: generation.input_text,
                            input_sha256: input_sha256.clone(),
                            target_text: item.row.corpus.text,
                            target_sha256: target_sha256.clone(),
                            generation: GenerationProvenance {
                                backend: config.backend.clone(),
                                backend_version: config.backend_version.clone(),
                                model: config.model.clone(),
                                model_revision: config.model_revision.clone(),
                                prompt_id: config.prompt_id.clone(),
                                prompt_sha256: config.prompt_sha256.clone(),
                                generator_contract_sha256: config.generator_contract_sha256.clone(),
                                run_config_sha256: config.run_config_sha256.clone(),
                                temperature: config.temperature,
                                seed: config.seed,
                                attempt: item.attempt,
                                request_id: generation.request_id,
                                generated_at: Utc::now(),
                                response_sha256: input_sha256,
                                usage: generation.usage,
                            },
                            quality: PairQuality {
                                lexical_overlap: Some(lexical_overlap),
                                length_ratio: Some(length_ratio),
                                passed: false,
                                reasons,
                                ..PairQuality::default()
                            },
                            disposition: if rejected {
                                PairDisposition::Rejected
                            } else {
                                PairDisposition::PendingQuality
                            },
                            reviews: vec![],
                        };
                        if rejected {
                            MirrorOutcome::Rejected(record)
                        } else {
                            MirrorOutcome::Created(record)
                        }
                    }
                    Err(error) => MirrorOutcome::Failed {
                        pair_id: item.pair_id,
                        paragraph_id: item.row.corpus.paragraph_id.0,
                        attempt: item.attempt,
                        request_sha256: item.request_sha256,
                        error: error.to_string(),
                    },
                }
            }
        })
        .buffer_unordered(config.concurrency.max(1));

    while let Some(outcome) = results.next().await {
        match outcome {
            MirrorOutcome::Created(record) => {
                store
                    .create_pair(&record)
                    .map_err(|error| SynthError::Config(error.to_string()))?;
                summary.created += 1;
            }
            MirrorOutcome::Rejected(record) => {
                store
                    .create_pair(&record)
                    .map_err(|error| SynthError::Config(error.to_string()))?;
                summary.rejected += 1;
            }
            MirrorOutcome::Failed {
                pair_id,
                paragraph_id,
                attempt,
                request_sha256,
                error,
            } => {
                store
                    .write_attempt(&AttemptRecord {
                        pair_id,
                        attempt,
                        request_sha256,
                        response_sha256: None,
                        error_class: Some("generation".to_string()),
                        error_message: Some(error),
                        metadata: serde_json::json!({"paragraph_id": paragraph_id}),
                    })
                    .map_err(|error| SynthError::Config(error.to_string()))?;
                summary.failed += 1;
                if config
                    .max_failures
                    .is_some_and(|limit| summary.failed >= limit)
                {
                    break;
                }
            }
        }
    }

    if summary.failed > 0 && !config.allow_partial {
        return Err(SynthError::Config(format!(
            "{} mirror generations failed; rerun to retry or use --allow-partial for exploratory data",
            summary.failed
        )));
    }
    Ok(summary)
}

fn resolve_neighbor(
    corpus: &HashMap<String, PreparedCorpusRow>,
    focal: &PreparedCorpusRow,
    neighbor_id: Option<&holler_common::types::CorpusParagraphId>,
) -> Result<Option<String>, SynthError> {
    let Some(neighbor_id) = neighbor_id else {
        return Ok(None);
    };
    let neighbor = corpus.get(&neighbor_id.0).ok_or_else(|| {
        SynthError::Config(format!(
            "paragraph {} references missing neighbor {}",
            focal.corpus.paragraph_id, neighbor_id
        ))
    })?;
    if neighbor.corpus.work_id != focal.corpus.work_id {
        return Err(SynthError::Config(format!(
            "paragraph {} has cross-work neighbor {}",
            focal.corpus.paragraph_id, neighbor_id
        )));
    }
    Ok(Some(neighbor.corpus.text.clone()))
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
    Success { rewrite: String, original: String },
    Skipped,
    Failed,
}

fn load_progress_or_new(
    path: &Path,
    register: &str,
    total: usize,
) -> Result<SynthProgress, SynthError> {
    match SynthProgress::load(path) {
        Ok(progress) => Ok(progress),
        Err(SynthError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(SynthProgress::new(register, total))
        }
        Err(error) => Err(error),
    }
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
#[allow(clippy::too_many_arguments)]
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

    validate_register_filename(&register.name)?;
    let jsonl_path = output_dir.join(format!("{}.jsonl", register.name));
    let progress_path = SynthProgress::file_path(output_dir, &register.name)?;

    let mut progress =
        load_progress_or_new(&progress_path, &register.name, register.paragraph_ids.len())?;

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
            RewriteOutcome::Success { rewrite, original } => {
                // Mark completed BEFORE appending JSONL. If we crash between
                // these two operations, we lose one training example (harmless)
                // rather than duplicating it (corrupts training data).
                progress.mark_completed(&result.para_id);
                progress.save(&progress_path)?;
                let example = ChatTrainingExample::from_pair(&register.name, &rewrite, &original);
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
    use crate::content_mirror::MirrorGeneration;
    use crate::manifest::{MIRROR_RUN_SCHEMA_VERSION, MirrorGenerationSettings, MirrorRunManifest};
    use holler_common::types::{
        ContentMirror, CorpusId, CorpusParagraphId, CorpusSource, IngestFormat, RegisterId,
        RightsMetadata,
    };
    use std::pin::Pin;
    use std::time::Duration;
    use tempfile::tempdir;

    struct FakeMirrorBackend;

    struct FailingMirrorBackend;

    impl MirrorBackend for FailingMirrorBackend {
        fn generate_mirror<'a>(
            &'a self,
            _paragraph: &'a str,
            _preceding: Option<&'a str>,
            _following: Option<&'a str>,
        ) -> Pin<
            Box<dyn std::future::Future<Output = Result<MirrorGeneration, SynthError>> + Send + 'a>,
        > {
            Box::pin(async { Err(SynthError::Timeout(Duration::from_secs(1))) })
        }
    }

    impl MirrorBackend for FakeMirrorBackend {
        fn generate_mirror<'a>(
            &'a self,
            paragraph: &'a str,
            _preceding: Option<&'a str>,
            _following: Option<&'a str>,
        ) -> Pin<
            Box<dyn std::future::Future<Output = Result<MirrorGeneration, SynthError>> + Send + 'a>,
        > {
            Box::pin(async move {
                if paragraph.contains("slow") {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                Ok(MirrorGeneration {
                    content: ContentMirror {
                        point_of_view: "third".to_string(),
                        tense: "past".to_string(),
                        facts: vec![paragraph.to_string()],
                        approximate_word_count: paragraph.split_whitespace().count() as u32,
                        ..ContentMirror::default()
                    },
                    input_text: format!("Plain draft preserving {paragraph}"),
                    request_id: Some("fixture-request".to_string()),
                    usage: holler_common::types::GenerationUsage::default(),
                })
            })
        }
    }

    fn prepared_row(id: &str, work_id: &str, text: &str) -> PreparedCorpusRow {
        PreparedCorpusRow {
            corpus: CorpusExportRow {
                schema_version: 1,
                corpus_id: CorpusId::from("corpus"),
                paragraph_id: CorpusParagraphId::from(id),
                text: text.to_string(),
                text_sha256: sha256_hex(text.as_bytes()),
                author: "Author".to_string(),
                work: work_id.to_string(),
                work_id: work_id.to_string(),
                index: 0,
                preceding_id: None,
                following_id: None,
                source: CorpusSource {
                    path: "fixture.txt".to_string(),
                    url: None,
                    license: "fixture".to_string(),
                    rights: RightsMetadata::default(),
                    date_ingested: Utc::now(),
                    format: IngestFormat::PlainText,
                },
            },
            component_id: format!("component-{work_id}"),
            split: DatasetSplit::Train,
        }
    }

    fn discovered_register(ids: &[&str]) -> DiscoveredRegister {
        DiscoveredRegister {
            id: RegisterId::from("register-spare"),
            name: "spare".to_string(),
            description: "Spare prose".to_string(),
            base_model: "model".to_string(),
            lora_rank: 32,
            lora_alpha: 64,
            epochs: 3,
            learning_rate: 0.0002,
            paragraph_ids: ids
                .iter()
                .map(|value| CorpusParagraphId::from(*value))
                .collect(),
        }
    }

    fn run_manifest() -> MirrorRunManifest {
        MirrorRunManifest {
            schema_version: MIRROR_RUN_SCHEMA_VERSION,
            run_id: "run".to_string(),
            corpus_sha256: "corpus".to_string(),
            register_map_sha256: "registers".to_string(),
            split_manifest_sha256: "splits".to_string(),
            extraction_prompt_sha256: "extract".to_string(),
            extraction_prompt_id: "content-mirror-v1".to_string(),
            drafter_prompt_sha256: "render".to_string(),
            drafter_prompt_id: "drafter-render-v1".to_string(),
            generator_config_sha256: "config".to_string(),
            generator_contract_sha256: "contract-hash".to_string(),
            backend: "fixture".to_string(),
            backend_version: Some("1".to_string()),
            model: "fixture".to_string(),
            model_revision: Some("1".to_string()),
            generation: MirrorGenerationSettings {
                variant: 0,
                lexical_copy_ceiling: 1.0,
                min_length_ratio: 0.1,
                max_length_ratio: 10.0,
                concurrency: 2,
                max_items: None,
                max_failures: None,
            },
            created_at: Utc::now(),
        }
    }

    fn generation_config() -> MirrorGenerationConfig {
        MirrorGenerationConfig {
            backend: "fixture".to_string(),
            backend_version: Some("1".to_string()),
            model: "fixture".to_string(),
            model_revision: Some("1".to_string()),
            prompt_id: "mirror-v1".to_string(),
            prompt_sha256: "prompt-hash".to_string(),
            generator_contract_sha256: "contract-hash".to_string(),
            run_config_sha256: "config".to_string(),
            temperature: Some(0.0),
            seed: Some(42),
            variant: 0,
            lexical_copy_ceiling: 1.0,
            min_length_ratio: 0.1,
            max_length_ratio: 10.0,
            concurrency: 2,
            max_items: None,
            max_failures: None,
            allow_partial: false,
        }
    }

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

    #[test]
    fn corrupt_progress_is_not_silently_reset() {
        let dir = tempfile::tempdir().unwrap();
        let progress_path = dir.path().join("sparse_progress.ron");
        std::fs::write(&progress_path, "not valid RON").unwrap();

        let result = load_progress_or_new(&progress_path, "sparse", 12);
        assert!(matches!(result, Err(SynthError::Ron(_))));
    }

    #[test]
    fn missing_progress_starts_a_new_run() {
        let dir = tempfile::tempdir().unwrap();
        let progress = load_progress_or_new(&dir.path().join("missing.ron"), "dense", 12).unwrap();
        assert_eq!(progress.register, "dense");
        assert_eq!(progress.total_paragraphs, 12);
    }

    #[tokio::test]
    async fn canonical_generation_writes_atomic_records_not_jsonl_progress() {
        let directory = tempdir().unwrap();
        let store = PairStore::open(directory.path(), run_manifest()).unwrap();
        let corpus = HashMap::from([
            (
                "p1".to_string(),
                prepared_row("p1", "work-a", "slow target paragraph one"),
            ),
            (
                "p2".to_string(),
                prepared_row("p2", "work-a", "target paragraph two"),
            ),
        ]);
        let summary = synthesize_mirror_records(
            &FakeMirrorBackend,
            &discovered_register(&["p1", "p2"]),
            &corpus,
            &store,
            &generation_config(),
        )
        .await
        .unwrap();
        assert_eq!(summary.created, 2);
        assert_eq!(store.status().unwrap().pending_quality, 2);
        let pairs = store.list_pairs().unwrap();
        assert!(pairs[0].pair_id < pairs[1].pair_id);
        assert!(!directory.path().join("spare.jsonl").exists());
        assert!(!directory.path().join("spare_progress.ron").exists());
    }

    #[tokio::test]
    async fn register_order_is_never_used_as_narrative_context() {
        let directory = tempdir().unwrap();
        let store = PairStore::open(directory.path(), run_manifest()).unwrap();
        let mut first = prepared_row("p1", "work-a", "target one");
        first.corpus.following_id = Some(CorpusParagraphId::from("p2"));
        let second = prepared_row("p2", "work-b", "target two");
        let corpus = HashMap::from([("p1".to_string(), first), ("p2".to_string(), second)]);
        let error = synthesize_mirror_records(
            &FakeMirrorBackend,
            &discovered_register(&["p1", "p2"]),
            &corpus,
            &store,
            &generation_config(),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("cross-work neighbor"));
    }

    #[tokio::test]
    async fn rerun_preserves_each_failed_attempt() {
        let directory = tempdir().unwrap();
        let store = PairStore::open(directory.path(), run_manifest()).unwrap();
        let corpus =
            HashMap::from([("p1".to_string(), prepared_row("p1", "work-a", "target one"))]);
        let mut config = generation_config();
        config.allow_partial = true;
        for _ in 0..2 {
            let summary = synthesize_mirror_records(
                &FailingMirrorBackend,
                &discovered_register(&["p1"]),
                &corpus,
                &store,
                &config,
            )
            .await
            .unwrap();
            assert_eq!(summary.failed, 1);
        }
        let pair_id = mirror_pair_id(
            &sha256_hex("target one".as_bytes()),
            &RegisterId::from("register-spare"),
            &config.generator_contract_sha256,
            0,
            MIRROR_RECORD_SCHEMA_VERSION,
        );
        assert!(
            directory
                .path()
                .join(format!("attempts/{pair_id}/0001.json"))
                .is_file()
        );
        assert!(
            directory
                .path()
                .join(format!("attempts/{pair_id}/0002.json"))
                .is_file()
        );
    }
}
