use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use holler_common::types::{
    MIRROR_RECORD_SCHEMA_VERSION, MirrorRecord, PairDisposition, PairQuality, RegisterId,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::manifest::MirrorRunManifest;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub enum PairStoreError {
    Io(std::io::Error),
    Json(serde_json::Error),
    ConfigDrift(String),
    Collision(String),
    InvalidRecord(String),
}

impl fmt::Display for PairStoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Json(error) => write!(formatter, "JSON error: {error}"),
            Self::ConfigDrift(message) => write!(formatter, "run configuration drift: {message}"),
            Self::Collision(message) => write!(formatter, "pair collision: {message}"),
            Self::InvalidRecord(message) => write!(formatter, "invalid mirror record: {message}"),
        }
    }
}

impl std::error::Error for PairStoreError {}

impl From<std::io::Error> for PairStoreError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for PairStoreError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

pub type Result<T> = std::result::Result<T, PairStoreError>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PairStoreStatus {
    pub total: usize,
    pub pending_quality: usize,
    pub needs_review: usize,
    pub accepted: usize,
    pub rejected: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttemptRecord {
    pub pair_id: String,
    pub attempt: u32,
    pub request_sha256: String,
    pub response_sha256: Option<String>,
    pub error_class: Option<String>,
    pub error_message: Option<String>,
    pub metadata: serde_json::Value,
}

pub struct PairStore {
    root: PathBuf,
    manifest: MirrorRunManifest,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn mirror_pair_id(
    target_sha256: &str,
    register_id: &RegisterId,
    generator_contract_sha256: &str,
    variant: u16,
    schema_version: u32,
) -> String {
    let material = format!(
        "{target_sha256}\0{}\0{generator_contract_sha256}\0{variant}\0{schema_version}",
        register_id.0
    );
    format!("pair_{}", &sha256_hex(material.as_bytes())[..32])
}

fn atomic_write(path: &Path, bytes: &[u8], replace: bool) -> Result<()> {
    let parent = path.parent().ok_or_else(|| {
        PairStoreError::InvalidRecord(format!("path has no parent: {}", path.display()))
    })?;
    fs::create_dir_all(parent)?;
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or_else(|| {
            PairStoreError::InvalidRecord(format!("invalid path: {}", path.display()))
        })?;
    let temporary = parent.join(format!(".{name}.tmp-{}-{sequence}", std::process::id()));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    if let Err(error) = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        if replace {
            fs::rename(&temporary, path)?;
        } else {
            // Linking a fully-synced sibling into place is an atomic no-clobber
            // install on the same filesystem. A pre-rename existence check is
            // racy because Unix rename replaces the destination.
            fs::hard_link(&temporary, path)?;
            fs::remove_file(&temporary)?;
        }
        Ok(())
    })() {
        let _ = fs::remove_file(&temporary);
        return Err(PairStoreError::Io(error));
    }
    Ok(())
}

impl PairStore {
    pub fn load_existing(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        let path = root.join("run-manifest.json");
        if !path.exists() {
            return Err(PairStoreError::InvalidRecord(format!(
                "missing {}",
                path.display()
            )));
        }
        let manifest: MirrorRunManifest = serde_json::from_slice(&fs::read(path)?)?;
        Self::open(root, manifest)
    }

    pub fn open(root: impl Into<PathBuf>, requested: MirrorRunManifest) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        let manifest_path = root.join("run-manifest.json");
        let manifest = if manifest_path.exists() {
            let existing: MirrorRunManifest = serde_json::from_slice(&fs::read(&manifest_path)?)?;
            if !existing.compatible_with(&requested) {
                return Err(PairStoreError::ConfigDrift(format!(
                    "{} does not match the requested corpus, split, prompts, model, or config",
                    manifest_path.display()
                )));
            }
            existing
        } else {
            let bytes = serde_json::to_vec_pretty(&requested)?;
            atomic_write(&manifest_path, &bytes, false)?;
            requested
        };
        Ok(Self { root, manifest })
    }

    pub fn manifest(&self) -> &MirrorRunManifest {
        &self.manifest
    }

    fn pair_path(&self, pair_id: &str) -> Result<PathBuf> {
        validate_pair_id(pair_id)?;
        Ok(self.root.join("pairs").join(format!("{pair_id}.json")))
    }

    pub fn create_pair(&self, record: &MirrorRecord) -> Result<bool> {
        validate_record(record, &self.manifest.generator_contract_sha256)?;
        let path = self.pair_path(&record.pair_id)?;
        if path.exists() {
            let existing: MirrorRecord = serde_json::from_slice(&fs::read(&path)?)?;
            if existing == *record {
                return Ok(false);
            }
            return Err(PairStoreError::Collision(format!(
                "{} exists with different content",
                record.pair_id
            )));
        }
        match atomic_write(&path, &serde_json::to_vec_pretty(record)?, false) {
            Ok(()) => Ok(true),
            Err(PairStoreError::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let existing: MirrorRecord = serde_json::from_slice(&fs::read(&path)?)?;
                if existing == *record {
                    Ok(false)
                } else {
                    Err(PairStoreError::Collision(format!(
                        "{} was concurrently written with different content",
                        record.pair_id
                    )))
                }
            }
            Err(error) => Err(error),
        }
    }

    pub fn update_pair(&self, record: &MirrorRecord) -> Result<()> {
        validate_record(record, &self.manifest.generator_contract_sha256)?;
        let path = self.pair_path(&record.pair_id)?;
        if !path.exists() {
            return Err(PairStoreError::InvalidRecord(format!(
                "cannot update missing pair {}",
                record.pair_id
            )));
        }
        let existing: MirrorRecord = serde_json::from_slice(&fs::read(&path)?)?;
        if !immutable_fields_equal(&existing, record) {
            return Err(PairStoreError::Collision(format!(
                "immutable fields changed for {}",
                record.pair_id
            )));
        }
        atomic_write(&path, &serde_json::to_vec_pretty(record)?, true)
    }

    pub fn get_pair(&self, pair_id: &str) -> Result<Option<MirrorRecord>> {
        let path = self.pair_path(pair_id)?;
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(serde_json::from_slice(&fs::read(path)?)?))
    }

    pub fn list_pairs(&self) -> Result<Vec<MirrorRecord>> {
        if !self.root.join("pairs").exists() {
            return Ok(Vec::new());
        }
        let mut paths = fs::read_dir(self.root.join("pairs"))?
            .filter_map(|entry| entry.ok().map(|value| value.path()))
            .filter(|path| path.extension().and_then(|value| value.to_str()) == Some("json"))
            .collect::<Vec<_>>();
        paths.sort();
        paths
            .into_iter()
            .map(|path| serde_json::from_slice(&fs::read(path)?).map_err(Into::into))
            .collect()
    }

    pub fn write_attempt(&self, attempt: &AttemptRecord) -> Result<()> {
        validate_pair_id(&attempt.pair_id)?;
        let path = self
            .root
            .join("attempts")
            .join(&attempt.pair_id)
            .join(format!("{:04}.json", attempt.attempt));
        if path.exists() {
            let existing: AttemptRecord = serde_json::from_slice(&fs::read(&path)?)?;
            if existing == *attempt {
                return Ok(());
            }
            return Err(PairStoreError::Collision(format!(
                "attempt {} for {} already exists",
                attempt.attempt, attempt.pair_id
            )));
        }
        atomic_write(&path, &serde_json::to_vec_pretty(attempt)?, false)
    }

    pub fn next_attempt(&self, pair_id: &str) -> Result<u32> {
        validate_pair_id(pair_id)?;
        let directory = self.root.join("attempts").join(pair_id);
        if !directory.exists() {
            return Ok(1);
        }
        let mut maximum = 0_u32;
        for entry in fs::read_dir(directory)? {
            let path = entry?.path();
            if path.extension().and_then(|value| value.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|value| value.to_str()) else {
                continue;
            };
            let value = stem.parse::<u32>().map_err(|_| {
                PairStoreError::InvalidRecord(format!(
                    "invalid attempt filename for {pair_id}: {}",
                    path.display()
                ))
            })?;
            maximum = maximum.max(value);
        }
        maximum
            .checked_add(1)
            .ok_or_else(|| PairStoreError::InvalidRecord(format!("attempt overflow for {pair_id}")))
    }

    pub fn status(&self) -> Result<PairStoreStatus> {
        let mut status = PairStoreStatus::default();
        for record in self.list_pairs()? {
            status.total += 1;
            match record.disposition {
                PairDisposition::PendingQuality => status.pending_quality += 1,
                PairDisposition::NeedsReview => status.needs_review += 1,
                PairDisposition::Accepted => status.accepted += 1,
                PairDisposition::Rejected => status.rejected += 1,
            }
        }
        Ok(status)
    }
}

fn validate_pair_id(pair_id: &str) -> Result<()> {
    if pair_id.len() < 8
        || pair_id.len() > 96
        || !pair_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(PairStoreError::InvalidRecord(format!(
            "unsafe pair_id {pair_id:?}"
        )));
    }
    Ok(())
}

fn validate_record(record: &MirrorRecord, generator_contract_sha256: &str) -> Result<()> {
    validate_pair_id(&record.pair_id)?;
    if record.schema_version != MIRROR_RECORD_SCHEMA_VERSION {
        return Err(PairStoreError::InvalidRecord(format!(
            "unsupported schema version {}",
            record.schema_version
        )));
    }
    if record.input_text.trim().is_empty() || record.target_text.trim().is_empty() {
        return Err(PairStoreError::InvalidRecord(
            "input and target text must be nonempty".to_string(),
        ));
    }
    if record.generation.generator_contract_sha256 != generator_contract_sha256 {
        return Err(PairStoreError::InvalidRecord(
            "record generator contract does not match run manifest".to_string(),
        ));
    }
    let expected = mirror_pair_id(
        &record.target_sha256,
        &record.register.id,
        generator_contract_sha256,
        record.variant,
        record.schema_version,
    );
    if expected != record.pair_id {
        return Err(PairStoreError::InvalidRecord(format!(
            "pair_id does not match immutable record fields: expected {expected}"
        )));
    }
    if sha256_hex(record.input_text.as_bytes()) != record.input_sha256 {
        return Err(PairStoreError::InvalidRecord(
            "input_sha256 does not match input_text".to_string(),
        ));
    }
    if sha256_hex(record.target_text.as_bytes()) != record.target_sha256 {
        return Err(PairStoreError::InvalidRecord(
            "target_sha256 does not match target_text".to_string(),
        ));
    }
    Ok(())
}

fn immutable_fields_equal(left: &MirrorRecord, right: &MirrorRecord) -> bool {
    let mut left = left.clone();
    let mut right = right.clone();
    left.quality = PairQuality::default();
    right.quality = PairQuality::default();
    left.disposition = PairDisposition::PendingQuality;
    right.disposition = PairDisposition::PendingQuality;
    left.reviews.clear();
    right.reviews.clear();
    left == right
}

#[cfg(test)]
mod tests {
    use chrono::Utc;
    use holler_common::types::{
        ContentMirror, CorpusId, CorpusParagraphId, DatasetSplit, GenerationProvenance,
        GenerationUsage, MirrorRegisterRef, MirrorSourceRef, PairDisposition, PairQuality,
        RightsMetadata,
    };
    use std::sync::{Arc, Barrier};
    use tempfile::tempdir;

    use super::*;
    use crate::manifest::{MIRROR_RUN_SCHEMA_VERSION, MirrorGenerationSettings, MirrorRunManifest};

    fn manifest(config: &str) -> MirrorRunManifest {
        MirrorRunManifest {
            schema_version: MIRROR_RUN_SCHEMA_VERSION,
            run_id: "run-test".to_string(),
            corpus_sha256: "corpus".to_string(),
            register_map_sha256: "registers".to_string(),
            split_manifest_sha256: "splits".to_string(),
            extraction_prompt_sha256: "extract".to_string(),
            extraction_prompt_id: "content-mirror-v1".to_string(),
            drafter_prompt_sha256: "render".to_string(),
            drafter_prompt_id: "drafter-render-v1".to_string(),
            generator_config_sha256: config.to_string(),
            generator_contract_sha256: "prompt-hash".to_string(),
            backend: "fixture".to_string(),
            backend_version: Some("1".to_string()),
            model: "fixture-model".to_string(),
            model_revision: Some("revision".to_string()),
            generation: MirrorGenerationSettings {
                variant: 0,
                lexical_copy_ceiling: 0.95,
                min_length_ratio: 0.5,
                max_length_ratio: 2.0,
                concurrency: 2,
                max_items: None,
                max_failures: None,
            },
            created_at: Utc::now(),
        }
    }

    fn record() -> MirrorRecord {
        let input = "Plain drafter paragraph.";
        let target = "The target paragraph opened differently.";
        let target_sha256 = sha256_hex(target.as_bytes());
        let register_id = RegisterId::from("register-spare");
        let prompt_sha256 = "prompt-hash".to_string();
        let pair_id = mirror_pair_id(
            &target_sha256,
            &register_id,
            &prompt_sha256,
            0,
            MIRROR_RECORD_SCHEMA_VERSION,
        );
        MirrorRecord {
            schema_version: MIRROR_RECORD_SCHEMA_VERSION,
            pair_id,
            source: MirrorSourceRef {
                corpus_id: CorpusId::from("corpus"),
                paragraph_id: CorpusParagraphId::from("paragraph"),
                author: "Author".to_string(),
                work: "Work".to_string(),
                work_id: "work".to_string(),
                index: 0,
                target_sha256: target_sha256.clone(),
                preceding_id: None,
                following_id: None,
                rights: RightsMetadata::default(),
            },
            register: MirrorRegisterRef {
                id: register_id,
                name: "spare".to_string(),
                description: "Spare prose".to_string(),
            },
            split: DatasetSplit::Train,
            variant: 0,
            content_mirror: ContentMirror::default(),
            input_text: input.to_string(),
            input_sha256: sha256_hex(input.as_bytes()),
            target_text: target.to_string(),
            target_sha256,
            generation: GenerationProvenance {
                backend: "fixture".to_string(),
                backend_version: Some("1".to_string()),
                model: "fixture".to_string(),
                model_revision: Some("revision".to_string()),
                prompt_id: "prompt-v1".to_string(),
                prompt_sha256: prompt_sha256.clone(),
                generator_contract_sha256: prompt_sha256,
                run_config_sha256: "config".to_string(),
                temperature: Some(0.0),
                seed: Some(42),
                attempt: 1,
                request_id: Some("request".to_string()),
                generated_at: Utc::now(),
                response_sha256: "response".to_string(),
                usage: GenerationUsage::default(),
            },
            quality: PairQuality::default(),
            disposition: PairDisposition::PendingQuality,
            reviews: vec![],
        }
    }

    #[test]
    fn create_resume_and_update_are_idempotent() {
        let directory = tempdir().unwrap();
        let store = PairStore::open(directory.path(), manifest("config-a")).unwrap();
        let mut pair = record();
        assert!(store.create_pair(&pair).unwrap());
        assert!(!store.create_pair(&pair).unwrap());
        pair.disposition = PairDisposition::Accepted;
        pair.quality.passed = true;
        store.update_pair(&pair).unwrap();
        assert_eq!(store.get_pair(&pair.pair_id).unwrap(), Some(pair));
        assert_eq!(store.status().unwrap().accepted, 1);
    }

    #[test]
    fn changed_config_cannot_resume_existing_run() {
        let directory = tempdir().unwrap();
        PairStore::open(directory.path(), manifest("config-a")).unwrap();
        let error = PairStore::open(directory.path(), manifest("config-b"))
            .err()
            .unwrap();
        assert!(matches!(error, PairStoreError::ConfigDrift(_)));
    }

    #[test]
    fn immutable_pair_changes_are_rejected() {
        let directory = tempdir().unwrap();
        let store = PairStore::open(directory.path(), manifest("config-a")).unwrap();
        let pair = record();
        store.create_pair(&pair).unwrap();
        let mut changed = pair.clone();
        changed.content_mirror.facts.push("changed".to_string());
        assert!(matches!(
            store.update_pair(&changed),
            Err(PairStoreError::Collision(_))
        ));
    }

    #[test]
    fn malformed_pair_id_cannot_escape_store() {
        let directory = tempdir().unwrap();
        let store = PairStore::open(directory.path(), manifest("config-a")).unwrap();
        let mut pair = record();
        pair.pair_id = "../escape".to_string();
        assert!(matches!(
            store.create_pair(&pair),
            Err(PairStoreError::InvalidRecord(_))
        ));
    }

    #[test]
    fn failed_attempt_numbers_advance_without_overwrite() {
        let directory = tempdir().unwrap();
        let store = PairStore::open(directory.path(), manifest("config-a")).unwrap();
        let pair_id = record().pair_id;
        assert_eq!(store.next_attempt(&pair_id).unwrap(), 1);
        store
            .write_attempt(&AttemptRecord {
                pair_id: pair_id.clone(),
                attempt: 1,
                request_sha256: "request".to_string(),
                response_sha256: None,
                error_class: Some("timeout".to_string()),
                error_message: Some("first".to_string()),
                metadata: serde_json::json!({}),
            })
            .unwrap();
        assert_eq!(store.next_attempt(&pair_id).unwrap(), 2);
    }

    #[test]
    fn concurrent_duplicate_completion_installs_exactly_one_record() {
        let directory = tempdir().unwrap();
        let store = Arc::new(PairStore::open(directory.path(), manifest("config-a")).unwrap());
        let pair = Arc::new(record());
        let barrier = Arc::new(Barrier::new(8));
        let handles = (0..8)
            .map(|_| {
                let store = Arc::clone(&store);
                let pair = Arc::clone(&pair);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    store.create_pair(&pair)
                })
            })
            .collect::<Vec<_>>();
        let results = handles
            .into_iter()
            .map(|handle| handle.join().unwrap().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(results.into_iter().filter(|created| *created).count(), 1);
        assert_eq!(store.list_pairs().unwrap(), vec![pair.as_ref().clone()]);
    }
}
