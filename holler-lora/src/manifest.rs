//! Verification for deterministic dataset sidecars emitted by Task 15.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::digest::{sha256_bytes, sha256_file};

#[derive(Debug)]
pub enum ManifestError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Invalid(String),
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "dataset I/O error: {error}"),
            Self::Json(error) => write!(f, "dataset manifest JSON error: {error}"),
            Self::Invalid(message) => write!(f, "invalid dataset manifest: {message}"),
        }
    }
}

impl std::error::Error for ManifestError {}

impl From<std::io::Error> for ManifestError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for ManifestError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatasetManifest {
    pub schema_version: u32,
    pub compiler_contract_version: String,
    pub revision_contract_version: String,
    pub register: DatasetRegister,
    pub splits: DatasetSplits,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatasetRegister {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatasetSplits {
    pub train: DatasetSplit,
    pub validation: DatasetSplit,
    pub test: DatasetSplit,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatasetSplit {
    pub path: String,
    pub sha256: String,
    pub count: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct GlobalDatasetManifest {
    schema_version: u32,
    compiler_contract_version: String,
    revision_contract_version: String,
    registers: Vec<GlobalRegister>,
    files: Vec<GlobalFile>,
    counts: GlobalCounts,
}

#[derive(Debug, Clone, Deserialize)]
struct GlobalRegister {
    id: String,
    name: String,
    manifest: String,
    manifest_sha256: String,
    counts: SplitCounts,
}

#[derive(Debug, Clone, Deserialize)]
struct SplitCounts {
    train: usize,
    validation: usize,
    test: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct GlobalCounts {
    registers: usize,
    accepted_pairs: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct GlobalFile {
    path: String,
    sha256: String,
    #[serde(default)]
    count: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct VerifiedDataset {
    pub manifest: DatasetManifest,
    /// SHA-256 of the exact sidecar bytes. The manifest cannot self-hash.
    pub dataset_sha256: String,
    pub manifest_path: PathBuf,
    pub training_path: PathBuf,
    pub validation_path: PathBuf,
}

impl VerifiedDataset {
    pub fn load(path: &Path) -> Result<Self, ManifestError> {
        let raw = fs::read(path)?;
        let manifest: DatasetManifest = serde_json::from_slice(&raw)?;
        if manifest.schema_version != 1 {
            return Err(ManifestError::Invalid(format!(
                "unsupported schema_version {} (expected 1)",
                manifest.schema_version
            )));
        }
        if manifest.register.id.is_empty() || manifest.register.name.is_empty() {
            return Err(ManifestError::Invalid(
                "register.id and register.name must be non-empty".to_string(),
            ));
        }
        if manifest.splits.train.count == 0 || manifest.splits.validation.count == 0 {
            return Err(ManifestError::Invalid(
                "train and validation splits must both contain examples".to_string(),
            ));
        }

        let manifest_path = fs::canonicalize(path)?;
        let register_dir = manifest_path.parent().ok_or_else(|| {
            ManifestError::Invalid("manifest has no parent directory".to_string())
        })?;
        let dataset_root = register_dir.parent().ok_or_else(|| {
            ManifestError::Invalid("manifest must be under datasets/<register>/".to_string())
        })?;
        let training_path = verify_split(dataset_root, &manifest.splits.train, "train")?;
        let validation_path =
            verify_split(dataset_root, &manifest.splits.validation, "validation")?;
        if training_path == validation_path {
            return Err(ManifestError::Invalid(
                "train and validation paths must be distinct".to_string(),
            ));
        }

        Ok(Self {
            manifest,
            dataset_sha256: sha256_bytes(&raw),
            manifest_path,
            training_path,
            validation_path,
        })
    }
}

/// Load either one Task 15 per-register sidecar or its global catalog.
/// Global catalogs are returned in stable register-id order.
pub fn load_verified_datasets(path: &Path) -> Result<Vec<VerifiedDataset>, ManifestError> {
    let raw = fs::read(path)?;
    let shape: serde_json::Value = serde_json::from_slice(&raw)?;
    if shape.get("registers").is_none() {
        return VerifiedDataset::load(path).map(|dataset| vec![dataset]);
    }

    let global: GlobalDatasetManifest = serde_json::from_slice(&raw)?;
    if global.schema_version != 1 {
        return Err(ManifestError::Invalid(format!(
            "unsupported global schema_version {} (expected 1)",
            global.schema_version
        )));
    }
    if global.registers.is_empty() {
        return Err(ManifestError::Invalid(
            "global manifest contains no registers".to_string(),
        ));
    }
    if global.counts.registers != global.registers.len() {
        return Err(ManifestError::Invalid(format!(
            "global register count is {}, but {} entries are present",
            global.counts.registers,
            global.registers.len()
        )));
    }
    let accepted_pairs: usize = global
        .registers
        .iter()
        .map(|register| register.counts.train + register.counts.validation + register.counts.test)
        .sum();
    if global.counts.accepted_pairs != accepted_pairs {
        return Err(ManifestError::Invalid(format!(
            "global accepted-pair count is {}, but register counts sum to {accepted_pairs}",
            global.counts.accepted_pairs
        )));
    }
    let global_path = fs::canonicalize(path)?;
    let root = global_path.parent().ok_or_else(|| {
        ManifestError::Invalid("global manifest has no parent directory".to_string())
    })?;

    let mut files = BTreeMap::new();
    for entry in &global.files {
        if files.insert(entry.path.clone(), entry).is_some() {
            return Err(ManifestError::Invalid(format!(
                "duplicate global file path: {}",
                entry.path
            )));
        }
        verify_global_file(root, entry)?;
    }

    let mut register_ids = BTreeSet::new();
    let mut referenced_files = BTreeSet::new();
    let mut datasets = Vec::with_capacity(global.registers.len());
    for register in &global.registers {
        if !register_ids.insert(register.id.clone()) {
            return Err(ManifestError::Invalid(format!(
                "duplicate global register id: {}",
                register.id
            )));
        }
        if !is_sha256(&register.manifest_sha256) {
            return Err(ManifestError::Invalid(format!(
                "register {} has an invalid manifest_sha256",
                register.id
            )));
        }
        let sidecar_entry = files.get(&register.manifest).ok_or_else(|| {
            ManifestError::Invalid(format!(
                "register {} sidecar is absent from global files",
                register.id
            ))
        })?;
        referenced_files.insert(register.manifest.clone());
        if sidecar_entry.sha256 != register.manifest_sha256 {
            return Err(ManifestError::Invalid(format!(
                "register {} sidecar digest disagrees with global files",
                register.id
            )));
        }
        let sidecar_path = resolve_under(root, &register.manifest, "register sidecar")?;
        if sidecar_path.file_name().and_then(|name| name.to_str()) != Some("manifest.json") {
            return Err(ManifestError::Invalid(format!(
                "register {} sidecar must be named manifest.json",
                register.id
            )));
        }
        let dataset = VerifiedDataset::load(&sidecar_path)?;
        if dataset.dataset_sha256 != register.manifest_sha256 {
            return Err(ManifestError::Invalid(format!(
                "register {} sidecar digest mismatch",
                register.id
            )));
        }
        if dataset.manifest.register.id != register.id
            || dataset.manifest.register.name != register.name
        {
            return Err(ManifestError::Invalid(format!(
                "register {} metadata disagrees with its sidecar",
                register.id
            )));
        }
        if dataset.manifest.compiler_contract_version != global.compiler_contract_version
            || dataset.manifest.revision_contract_version != global.revision_contract_version
        {
            return Err(ManifestError::Invalid(format!(
                "register {} contract versions disagree with the global manifest",
                register.id
            )));
        }
        verify_split_catalog(root, &files, &dataset.manifest.splits.train, "train")?;
        referenced_files.insert(dataset.manifest.splits.train.path.clone());
        verify_split_catalog(
            root,
            &files,
            &dataset.manifest.splits.validation,
            "validation",
        )?;
        referenced_files.insert(dataset.manifest.splits.validation.path.clone());
        verify_split_catalog(root, &files, &dataset.manifest.splits.test, "test")?;
        referenced_files.insert(dataset.manifest.splits.test.path.clone());
        if dataset.manifest.splits.train.count != register.counts.train
            || dataset.manifest.splits.validation.count != register.counts.validation
            || dataset.manifest.splits.test.count != register.counts.test
        {
            return Err(ManifestError::Invalid(format!(
                "register {} split counts disagree with its sidecar",
                register.id
            )));
        }
        datasets.push(dataset);
    }
    let catalog_files: BTreeSet<_> = files.keys().cloned().collect();
    if referenced_files != catalog_files {
        return Err(ManifestError::Invalid(
            "global files must contain exactly each register sidecar and split".to_string(),
        ));
    }
    datasets.sort_by(|left, right| left.manifest.register.id.cmp(&right.manifest.register.id));
    Ok(datasets)
}

fn verify_global_file(root: &Path, entry: &GlobalFile) -> Result<(), ManifestError> {
    if !is_sha256(&entry.sha256) {
        return Err(ManifestError::Invalid(format!(
            "global file {} has an invalid sha256",
            entry.path
        )));
    }
    let candidate = resolve_under(root, &entry.path, "global file")?;
    let actual = sha256_file(&candidate)?;
    if actual != entry.sha256 {
        return Err(ManifestError::Invalid(format!(
            "global file digest mismatch: {}",
            entry.path
        )));
    }
    Ok(())
}

fn verify_split_catalog(
    root: &Path,
    files: &BTreeMap<String, &GlobalFile>,
    split: &DatasetSplit,
    split_name: &str,
) -> Result<(), ManifestError> {
    let entry = files.get(&split.path).ok_or_else(|| {
        ManifestError::Invalid(format!(
            "{split_name} file {} is absent from global files",
            split.path
        ))
    })?;
    if entry.sha256 != split.sha256 || entry.count != Some(split.count) {
        return Err(ManifestError::Invalid(format!(
            "{split_name} digest/count disagrees with global files: {}",
            split.path
        )));
    }
    let _ = resolve_under(root, &split.path, split_name)?;
    Ok(())
}

fn resolve_under(root: &Path, relative: &str, kind: &str) -> Result<PathBuf, ManifestError> {
    let relative_path = Path::new(relative);
    if relative_path.is_absolute() {
        return Err(ManifestError::Invalid(format!(
            "{kind} path must be relative: {relative}"
        )));
    }
    let candidate = fs::canonicalize(root.join(relative_path))?;
    if !candidate.starts_with(root) {
        return Err(ManifestError::Invalid(format!(
            "{kind} path escapes the dataset root: {relative}"
        )));
    }
    Ok(candidate)
}

fn verify_split(
    dataset_root: &Path,
    split: &DatasetSplit,
    split_name: &str,
) -> Result<PathBuf, ManifestError> {
    if !is_sha256(&split.sha256) {
        return Err(ManifestError::Invalid(format!(
            "{split_name}.sha256 is not a lowercase SHA-256 digest"
        )));
    }
    let relative = Path::new(&split.path);
    if relative.is_absolute() {
        return Err(ManifestError::Invalid(format!(
            "{split_name}.path must be relative"
        )));
    }
    let candidate = resolve_under(dataset_root, &split.path, split_name)?;
    if candidate.extension().and_then(|part| part.to_str()) != Some("jsonl") {
        return Err(ManifestError::Invalid(format!(
            "{split_name}.path must identify a JSONL file"
        )));
    }
    let actual = sha256_file(&candidate)?;
    if actual != split.sha256 {
        return Err(ManifestError::Invalid(format!(
            "{split_name} digest mismatch: expected {}, got {actual}",
            split.sha256
        )));
    }
    Ok(candidate)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

    fn unique_root(label: &str) -> PathBuf {
        let suffix = FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "holler-lora-{label}-{}-{suffix}",
            std::process::id()
        ))
    }

    fn fixture() -> (PathBuf, PathBuf) {
        let root = unique_root("manifest");
        let register = root.join("formal");
        fs::create_dir_all(&register).unwrap();
        let train = b"{\"messages\":[]}\n";
        let validation = b"{\"messages\":[{\"role\":\"assistant\",\"content\":\"x\"}]}\n";
        fs::write(register.join("train.jsonl"), train).unwrap();
        fs::write(register.join("validation.jsonl"), validation).unwrap();
        fs::write(register.join("test.jsonl"), b"\n").unwrap();
        let manifest = serde_json::json!({
            "schema_version": 1,
            "compiler_contract_version": "mirror-compiler-v1",
            "revision_contract_version": "revision-envelope-v1",
            "register": {"id": "formal", "name": "Formal"},
            "splits": {
                "train": {"path": "formal/train.jsonl", "sha256": sha256_bytes(train), "count": 1},
                "validation": {"path": "formal/validation.jsonl", "sha256": sha256_bytes(validation), "count": 1},
                "test": {"path": "formal/test.jsonl", "sha256": sha256_bytes(b"\n"), "count": 0}
            }
        });
        let path = register.join("manifest.json");
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        (root, path)
    }

    fn write_register(
        root: &Path,
        id: &str,
        name: &str,
    ) -> (serde_json::Value, Vec<serde_json::Value>) {
        let register = root.join(id);
        fs::create_dir_all(&register).unwrap();
        let train = format!("{{\"messages\":[],\"id\":\"{id}-train\"}}\n").into_bytes();
        let validation = format!("{{\"messages\":[],\"id\":\"{id}-validation\"}}\n").into_bytes();
        let test = Vec::new();
        fs::write(register.join("train.jsonl"), &train).unwrap();
        fs::write(register.join("validation.jsonl"), &validation).unwrap();
        fs::write(register.join("test.jsonl"), &test).unwrap();
        let split = |kind: &str, bytes: &[u8], count: usize| {
            serde_json::json!({
                "path": format!("{id}/{kind}.jsonl"),
                "sha256": sha256_bytes(bytes),
                "count": count
            })
        };
        let sidecar = serde_json::json!({
            "schema_version": 1,
            "compiler_contract_version": "mirror-compiler-v1",
            "revision_contract_version": "revision-envelope-v1",
            "register": {"id": id, "name": name},
            "splits": {
                "train": split("train", &train, 1),
                "validation": split("validation", &validation, 1),
                "test": split("test", &test, 0)
            }
        });
        let sidecar_path = register.join("manifest.json");
        let sidecar_bytes = serde_json::to_vec(&sidecar).unwrap();
        fs::write(&sidecar_path, &sidecar_bytes).unwrap();
        let sidecar_digest = sha256_bytes(&sidecar_bytes);
        let register_entry = serde_json::json!({
            "id": id,
            "name": name,
            "manifest": format!("{id}/manifest.json"),
            "manifest_sha256": sidecar_digest,
            "counts": {"train": 1, "validation": 1, "test": 0}
        });
        let files = vec![
            serde_json::json!({"path": format!("{id}/train.jsonl"), "sha256": sha256_bytes(&train), "count": 1}),
            serde_json::json!({"path": format!("{id}/validation.jsonl"), "sha256": sha256_bytes(&validation), "count": 1}),
            serde_json::json!({"path": format!("{id}/test.jsonl"), "sha256": sha256_bytes(&test), "count": 0}),
            serde_json::json!({"path": format!("{id}/manifest.json"), "sha256": sidecar_digest}),
        ];
        (register_entry, files)
    }

    fn write_global(
        root: &Path,
        registers: Vec<serde_json::Value>,
        files: Vec<serde_json::Value>,
    ) -> PathBuf {
        fs::create_dir_all(root).unwrap();
        let register_count = registers.len();
        let accepted_pairs = registers
            .iter()
            .map(|register| {
                register["counts"]["train"].as_u64().unwrap()
                    + register["counts"]["validation"].as_u64().unwrap()
                    + register["counts"]["test"].as_u64().unwrap()
            })
            .sum::<u64>();
        let manifest = serde_json::json!({
            "schema_version": 1,
            "compiler_contract_version": "mirror-compiler-v1",
            "revision_contract_version": "revision-envelope-v1",
            "registers": registers,
            "files": files,
            "counts": {
                "registers": register_count,
                "accepted_pairs": accepted_pairs
            }
        });
        let path = root.join("manifest.json");
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        path
    }

    #[test]
    fn verifies_task15_sidecar_and_uses_sidecar_digest_as_identity() {
        let (root, path) = fixture();
        let expected = sha256_file(&path).unwrap();
        let dataset = VerifiedDataset::load(&path).unwrap();
        assert_eq!(dataset.dataset_sha256, expected);
        assert!(dataset.training_path.ends_with("formal/train.jsonl"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_changed_split_bytes() {
        let (root, path) = fixture();
        fs::write(root.join("formal/train.jsonl"), b"changed\n").unwrap();
        let error = VerifiedDataset::load(&path).unwrap_err().to_string();
        assert!(error.contains("train digest mismatch"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn global_manifest_returns_registers_in_deterministic_id_order() {
        let root = unique_root("global-order");
        fs::create_dir_all(&root).unwrap();
        let (zeta, mut zeta_files) = write_register(&root, "zeta", "Zeta");
        let (alpha, alpha_files) = write_register(&root, "alpha", "Alpha");
        zeta_files.extend(alpha_files);
        let path = write_global(&root, vec![zeta, alpha], zeta_files);
        let datasets = load_verified_datasets(&path).unwrap();
        let ids: Vec<_> = datasets
            .iter()
            .map(|dataset| dataset.manifest.register.id.as_str())
            .collect();
        assert_eq!(ids, ["alpha", "zeta"]);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn global_manifest_rejects_a_path_escape_even_with_a_valid_digest() {
        let root = unique_root("global-escape");
        let sibling = root.with_extension("outside");
        fs::create_dir_all(&sibling).unwrap();
        let outside = sibling.join("payload.jsonl");
        fs::write(&outside, b"outside\n").unwrap();
        fs::create_dir_all(&root).unwrap();
        let relative = format!(
            "../{}/payload.jsonl",
            sibling.file_name().unwrap().to_string_lossy()
        );
        let path = write_global(
            &root,
            vec![serde_json::json!({
                "id": "formal",
                "name": "Formal",
                "manifest": "formal/manifest.json",
                "manifest_sha256": "0".repeat(64),
                "counts": {"train": 1, "validation": 1, "test": 0}
            })],
            vec![serde_json::json!({
                "path": relative,
                "sha256": sha256_file(&outside).unwrap()
            })],
        );
        let error = load_verified_datasets(&path).unwrap_err().to_string();
        assert!(error.contains("escapes the dataset root"), "{error}");
        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(sibling);
    }

    #[test]
    fn global_manifest_rejects_sidecar_digest_disagreement() {
        let root = unique_root("global-sidecar");
        fs::create_dir_all(&root).unwrap();
        let (mut register, files) = write_register(&root, "formal", "Formal");
        register["manifest_sha256"] = serde_json::Value::String("0".repeat(64));
        let path = write_global(&root, vec![register], files);
        let error = load_verified_datasets(&path).unwrap_err().to_string();
        assert!(error.contains("sidecar digest disagrees"), "{error}");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn global_manifest_rejects_register_count_disagreement() {
        let root = unique_root("global-counts");
        fs::create_dir_all(&root).unwrap();
        let (register, files) = write_register(&root, "formal", "Formal");
        let path = write_global(&root, vec![register], files);
        let mut global: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        global["registers"][0]["counts"]["validation"] = serde_json::json!(2);
        global["counts"]["accepted_pairs"] = serde_json::json!(3);
        fs::write(&path, serde_json::to_vec(&global).unwrap()).unwrap();
        let error = load_verified_datasets(&path).unwrap_err().to_string();
        assert!(error.contains("split counts disagree"), "{error}");
        let _ = fs::remove_dir_all(root);
    }
}
