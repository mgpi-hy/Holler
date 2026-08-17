//! Fail-closed export of validated HOOT artifacts into runtime-loadable files.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use holler_common::ron_config::holler_pretty_config;
use holler_core::revision::stylometric::RegisterProfiles;
use holler_core::types::{
    BeatTemplate, HOLLER_ML_SCHEMA_VERSION, LoraId, ModelId, PacingProfile, RegisterConfig,
    RegisterMap,
};
use serde::{Deserialize, Serialize};

use crate::digest::{sha256_bytes, sha256_file};
use crate::store::{AdapterRegistry, TrainedAdapter};
use crate::types::{PROVIDER_API_VERSION, TrainingMethod, TrainingType};

pub const RUNTIME_BUNDLE_SCHEMA_VERSION: u32 = 1;
pub const RUNTIME_BUNDLE_CONTRACT_VERSION: &str = "hoot-runtime-bundle-v1";
const VALIDATION_CONTRACT_VERSION: &str = "mirror-validation-v1";
const REGISTER_CANDIDATES: u32 = 3;
const REGISTER_TEMPERATURE: f32 = 0.7;
const REGISTER_REPETITION_PENALTY: f32 = 1.08;
const REQUIRED_OUTPUTS: [&str; 5] = [
    "registers.ron",
    "register_profiles.ron",
    "pacing_profiles.ron",
    "beat_templates.ron",
    "adapters.ron",
];

#[derive(Debug)]
pub enum RuntimeExportError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Ron(String),
    Invalid(String),
}

impl fmt::Display for RuntimeExportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "runtime export I/O error: {error}"),
            Self::Json(error) => write!(formatter, "runtime export JSON error: {error}"),
            Self::Ron(error) => write!(formatter, "runtime export RON error: {error}"),
            Self::Invalid(error) => write!(formatter, "invalid runtime export input: {error}"),
        }
    }
}

impl std::error::Error for RuntimeExportError {}

impl From<std::io::Error> for RuntimeExportError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for RuntimeExportError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BundleArtifact {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BundledRegister {
    pub id: String,
    pub name: String,
    pub adapter_model_id: String,
    pub job_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BundledRuntimeArtifact {
    pub key: String,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimeBundleManifest {
    pub schema_version: u32,
    pub contract_version: String,
    pub artifact: String,
    pub tool_name: String,
    pub tool_version: String,
    pub base_model: String,
    pub validation_contract_version: String,
    pub inputs: Vec<BundleArtifact>,
    pub outputs: Vec<BundleArtifact>,
    pub registers: Vec<BundledRegister>,
    pub pacing_profiles: Vec<BundledRuntimeArtifact>,
    pub beat_templates: Vec<BundledRuntimeArtifact>,
    pub inference_defaults: InferenceDefaults,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InferenceDefaults {
    pub candidates: u32,
    pub temperature: f32,
    pub repetition_penalty: f32,
}

/// RON collection whose values are the exact `holler-core` runtime type.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimePacingProfiles {
    pub profiles: BTreeMap<String, PacingProfile>,
}

/// RON collection whose values are the exact `holler-core` runtime type.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimeBeatTemplates {
    pub templates: BTreeMap<String, BeatTemplate>,
}

#[derive(Debug, Deserialize)]
struct DiscoveryMap {
    schema_version: u32,
    registers: Vec<DiscoveryRegister>,
}

#[derive(Debug, Deserialize)]
struct DiscoveryRegister {
    id: String,
    name: String,
    description: String,
    base_model: String,
    lora_rank: u32,
    lora_alpha: u32,
    epochs: u32,
    learning_rate: f64,
    #[serde(default)]
    paragraph_ids: Vec<String>,
    #[serde(default)]
    fit_paragraph_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct HashedPath {
    path: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct PacingManifest {
    schema_version: u32,
    artifact: String,
    outputs: Vec<HashedPath>,
    runtime_profiles: Vec<PacingRuntimeRef>,
}

#[derive(Debug, Deserialize)]
struct PacingRuntimeRef {
    #[serde(rename = "cluster")]
    _cluster: serde_json::Value,
    source_cluster: String,
    path: String,
}

#[derive(Debug, Deserialize)]
struct BeatsManifest {
    schema_version: u32,
    artifact: String,
    outputs: Vec<HashedPath>,
    runtime_templates: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ValidationReport {
    schema_version: u32,
    contract_version: String,
    status: ValidationStatus,
    terminal: bool,
    dataset_manifest: FrozenArtifact,
    adapter_registry: FrozenArtifact,
    frozen_test_artifacts: Vec<FrozenArtifact>,
    base_model: String,
    samples_evaluated: usize,
    registers: Vec<ValidatedRegister>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ValidationStatus {
    Passed,
    Failed,
}

#[derive(Debug, Deserialize)]
struct FrozenArtifact {
    path: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct ValidatedRegister {
    register_id: String,
    register_name: String,
    adapter_model_id: String,
    samples_evaluated: usize,
    gates: ValidationGates,
}

#[derive(Debug, Deserialize)]
struct ValidationGates {
    passed: bool,
}

#[derive(Serialize)]
#[serde(rename = "RegisterMap")]
struct DeterministicRegisterMap {
    registers: BTreeMap<String, RegisterConfig>,
}

struct PreparedBundle {
    files: BTreeMap<String, Vec<u8>>,
    manifest: RuntimeBundleManifest,
}

/// Export a fully validated, deterministic runtime bundle. This performs no
/// network, deployment, endpoint, or active-project mutation.
pub fn export_runtime_bundle(
    run_dir: &Path,
    output_dir: &Path,
) -> Result<RuntimeBundleManifest, RuntimeExportError> {
    let run_dir = fs::canonicalize(run_dir)?;
    validate_destination(&run_dir, output_dir)?;
    let prepared = prepare_bundle(&run_dir)?;

    fs::create_dir_all(output_dir)?;
    let success_manifest = output_dir.join("bundle-manifest.json");
    if success_manifest.exists() {
        fs::remove_file(&success_manifest)?;
    }
    for name in REQUIRED_OUTPUTS {
        atomic_write(&output_dir.join(name), &prepared.files[name])?;
    }
    let manifest_bytes = deterministic_json(&prepared.manifest)?;
    atomic_write(&success_manifest, &manifest_bytes)?;

    let verified = verify_runtime_bundle(output_dir)?;
    if verified != prepared.manifest {
        return Err(RuntimeExportError::Invalid(
            "published bundle manifest changed during verification".to_string(),
        ));
    }
    Ok(prepared.manifest)
}

/// Verify all published output hashes and parse all runtime files through the
/// actual runtime/store types. Consumers can run this before installation.
pub fn verify_runtime_bundle(
    bundle_dir: &Path,
) -> Result<RuntimeBundleManifest, RuntimeExportError> {
    let manifest_path = bundle_dir.join("bundle-manifest.json");
    let manifest: RuntimeBundleManifest = serde_json::from_slice(&fs::read(&manifest_path)?)?;
    if manifest.schema_version != RUNTIME_BUNDLE_SCHEMA_VERSION
        || manifest.contract_version != RUNTIME_BUNDLE_CONTRACT_VERSION
        || manifest.artifact != "hoot.runtime_bundle"
        || manifest.tool_name != "holler-lora"
        || manifest.validation_contract_version != VALIDATION_CONTRACT_VERSION
    {
        return Err(RuntimeExportError::Invalid(
            "unsupported runtime bundle manifest contract".to_string(),
        ));
    }

    let expected: BTreeSet<&str> = REQUIRED_OUTPUTS.into_iter().collect();
    let actual: BTreeSet<&str> = manifest
        .outputs
        .iter()
        .map(|artifact| artifact.path.as_str())
        .collect();
    if actual != expected || manifest.outputs.len() != REQUIRED_OUTPUTS.len() {
        return Err(RuntimeExportError::Invalid(
            "runtime bundle output set is incomplete or duplicated".to_string(),
        ));
    }
    for artifact in &manifest.outputs {
        validate_digest(&artifact.sha256, &artifact.path)?;
        let path = resolve_beneath(bundle_dir, &artifact.path)?;
        if sha256_file(&path)? != artifact.sha256 {
            return Err(RuntimeExportError::Invalid(format!(
                "runtime bundle hash mismatch for {}",
                artifact.path
            )));
        }
    }

    let registers: RegisterMap = parse_ron_file(&bundle_dir.join("registers.ron"))?;
    let profiles: RegisterProfiles = parse_ron_file(&bundle_dir.join("register_profiles.ron"))?;
    let pacing: RuntimePacingProfiles = parse_ron_file(&bundle_dir.join("pacing_profiles.ron"))?;
    let beats: RuntimeBeatTemplates = parse_ron_file(&bundle_dir.join("beat_templates.ron"))?;
    let adapters: AdapterRegistry = parse_ron_file(&bundle_dir.join("adapters.ron"))?;
    validate_published_cross_references(
        &manifest, &registers, &profiles, &pacing, &beats, &adapters,
    )?;
    Ok(manifest)
}

fn prepare_bundle(run_dir: &Path) -> Result<PreparedBundle, RuntimeExportError> {
    let mut inputs = BTreeMap::<String, String>::new();

    let discovery_path = run_dir.join("artifacts/clustering/registers.json");
    let discovery: DiscoveryMap = read_json(&discovery_path)?;
    record_file(run_dir, &discovery_path, &mut inputs)?;
    validate_discovery(&discovery)?;

    let profiles_path = run_dir.join("artifacts/clustering/register_profiles.ron");
    let profile_bytes = fs::read(&profiles_path)?;
    let profiles: RegisterProfiles = parse_ron_bytes(&profile_bytes)?;
    record_file(run_dir, &profiles_path, &mut inputs)?;
    validate_profiles(&discovery, &profiles)?;

    let pacing_manifest_path = run_dir.join("artifacts/pacing/manifest.json");
    let pacing_manifest: PacingManifest = read_json(&pacing_manifest_path)?;
    record_file(run_dir, &pacing_manifest_path, &mut inputs)?;
    let pacing = load_pacing(run_dir, &pacing_manifest_path, pacing_manifest, &mut inputs)?;

    let beats_manifest_path = run_dir.join("artifacts/beats/manifest.json");
    let beats_manifest: BeatsManifest = read_json(&beats_manifest_path)?;
    record_file(run_dir, &beats_manifest_path, &mut inputs)?;
    let beats = load_beats(run_dir, &beats_manifest_path, beats_manifest, &mut inputs)?;

    let registry_path = run_dir.join("adapters.ron");
    let registry: AdapterRegistry = parse_ron_file(&registry_path)?;
    record_file(run_dir, &registry_path, &mut inputs)?;

    let report_path = run_dir.join("validation/report.json");
    let report: ValidationReport = read_json(&report_path)?;
    record_file(run_dir, &report_path, &mut inputs)?;
    validate_report(run_dir, &report, &registry_path, &mut inputs)?;

    let selected = select_adapters(&discovery, &registry, &report)?;
    let register_map = build_register_map(&discovery, &selected);
    let register_bytes = ron_bytes(&register_map)?;
    let _: RegisterMap = parse_ron_bytes(&register_bytes)?;
    let _: RegisterProfiles = parse_ron_bytes(&profile_bytes)?;
    let pacing_bytes = ron_bytes(&pacing)?;
    let _: RuntimePacingProfiles = parse_ron_bytes(&pacing_bytes)?;
    let beats_bytes = ron_bytes(&beats)?;
    let _: RuntimeBeatTemplates = parse_ron_bytes(&beats_bytes)?;
    let selected_registry = AdapterRegistry {
        adapters: selected
            .values()
            .map(|adapter| (*adapter).clone())
            .collect(),
    };
    let adapter_bytes = ron_bytes(&selected_registry)?;
    let _: AdapterRegistry = parse_ron_bytes(&adapter_bytes)?;

    let mut files = BTreeMap::new();
    files.insert("registers.ron".to_string(), register_bytes);
    files.insert("register_profiles.ron".to_string(), profile_bytes);
    files.insert("pacing_profiles.ron".to_string(), pacing_bytes);
    files.insert("beat_templates.ron".to_string(), beats_bytes);
    files.insert("adapters.ron".to_string(), adapter_bytes);

    let outputs = files
        .iter()
        .map(|(path, bytes)| BundleArtifact {
            path: path.clone(),
            sha256: sha256_bytes(bytes),
        })
        .collect();
    let registers = discovery
        .registers
        .iter()
        .map(|register| {
            let adapter = selected[&register.name];
            BundledRegister {
                id: register.id.clone(),
                name: register.name.clone(),
                adapter_model_id: adapter.adapter_model_id.clone(),
                job_id: adapter.job_id.clone(),
            }
        })
        .collect();
    let manifest = RuntimeBundleManifest {
        schema_version: RUNTIME_BUNDLE_SCHEMA_VERSION,
        contract_version: RUNTIME_BUNDLE_CONTRACT_VERSION.to_string(),
        artifact: "hoot.runtime_bundle".to_string(),
        tool_name: "holler-lora".to_string(),
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        base_model: report.base_model,
        validation_contract_version: VALIDATION_CONTRACT_VERSION.to_string(),
        inputs: inputs
            .into_iter()
            .map(|(path, sha256)| BundleArtifact { path, sha256 })
            .collect(),
        outputs,
        registers,
        pacing_profiles: pacing
            .profiles
            .iter()
            .map(|(key, value)| BundledRuntimeArtifact {
                key: key.clone(),
                source: value.source_cluster.clone(),
            })
            .collect(),
        beat_templates: beats
            .templates
            .iter()
            .map(|(key, value)| BundledRuntimeArtifact {
                key: key.clone(),
                source: value.source_cluster.clone(),
            })
            .collect(),
        inference_defaults: InferenceDefaults {
            candidates: REGISTER_CANDIDATES,
            temperature: REGISTER_TEMPERATURE,
            repetition_penalty: REGISTER_REPETITION_PENALTY,
        },
    };
    Ok(PreparedBundle { files, manifest })
}

fn validate_destination(run_dir: &Path, output_dir: &Path) -> Result<(), RuntimeExportError> {
    if output_dir.as_os_str().is_empty() {
        return Err(RuntimeExportError::Invalid(
            "an explicit non-empty output directory is required".to_string(),
        ));
    }
    if output_dir.exists() && output_dir.symlink_metadata()?.file_type().is_symlink() {
        return Err(RuntimeExportError::Invalid(
            "runtime bundle output directory cannot be a symlink".to_string(),
        ));
    }
    if output_dir
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(RuntimeExportError::Invalid(
            "runtime bundle output cannot contain parent-directory traversal".to_string(),
        ));
    }
    let absolute = if output_dir.is_absolute() {
        output_dir.to_path_buf()
    } else {
        std::env::current_dir()?.join(output_dir)
    };
    let mut existing = absolute.as_path();
    let mut missing = Vec::new();
    while !existing.exists() {
        let name = existing.file_name().ok_or_else(|| {
            RuntimeExportError::Invalid("runtime bundle output has no directory name".to_string())
        })?;
        missing.push(name.to_os_string());
        existing = existing.parent().ok_or_else(|| {
            RuntimeExportError::Invalid(
                "runtime bundle output has no existing ancestor".to_string(),
            )
        })?;
    }
    let mut resolved = fs::canonicalize(existing)?;
    for component in missing.into_iter().rev() {
        resolved.push(component);
    }
    if resolved == run_dir || run_dir.starts_with(&resolved) {
        return Err(RuntimeExportError::Invalid(
            "runtime bundle output cannot replace the run or its ancestor".to_string(),
        ));
    }
    Ok(())
}

fn validate_discovery(discovery: &DiscoveryMap) -> Result<(), RuntimeExportError> {
    if discovery.schema_version != HOLLER_ML_SCHEMA_VERSION || discovery.registers.is_empty() {
        return Err(RuntimeExportError::Invalid(
            "register discovery must use schema_version 1 and contain registers".to_string(),
        ));
    }
    let mut ids = BTreeSet::new();
    let mut names = BTreeSet::new();
    let mut identifiers = BTreeSet::new();
    for register in &discovery.registers {
        if register.id.trim().is_empty()
            || register.name.trim().is_empty()
            || register.description.trim().is_empty()
            || register.base_model.trim().is_empty()
            || register.lora_rank == 0
            || register.lora_alpha == 0
            || register.epochs == 0
            || !register.learning_rate.is_finite()
            || register.learning_rate <= 0.0
            || !ids.insert(register.id.clone())
            || !names.insert(register.name.clone())
            || !identifiers.insert(register.id.clone())
            || !identifiers.insert(register.name.clone())
        {
            return Err(RuntimeExportError::Invalid(format!(
                "invalid or duplicate discovered register {} ({})",
                register.id, register.name
            )));
        }
        if register.paragraph_ids.is_empty() || register.fit_paragraph_ids.is_empty() {
            return Err(RuntimeExportError::Invalid(format!(
                "register {} lacks assigned or training-fit paragraphs",
                register.id
            )));
        }
    }
    Ok(())
}

fn validate_profiles(
    discovery: &DiscoveryMap,
    profiles: &RegisterProfiles,
) -> Result<(), RuntimeExportError> {
    let expected: BTreeSet<&str> = discovery
        .registers
        .iter()
        .map(|register| register.name.as_str())
        .collect();
    let actual: BTreeSet<&str> = profiles.profiles.keys().map(String::as_str).collect();
    if actual != expected {
        return Err(RuntimeExportError::Invalid(
            "register profile names do not exactly match discovery names".to_string(),
        ));
    }
    for (name, profile) in &profiles.profiles {
        if profile.name != *name || profile.targets.is_empty() {
            return Err(RuntimeExportError::Invalid(format!(
                "invalid or empty register profile {name}"
            )));
        }
        if profile.targets.values().any(|target| {
            !target.min.is_finite() || !target.max.is_finite() || target.min > target.max
        }) {
            return Err(RuntimeExportError::Invalid(format!(
                "non-finite or inverted target in profile {name}"
            )));
        }
    }
    Ok(())
}

fn load_pacing(
    run_dir: &Path,
    manifest_path: &Path,
    manifest: PacingManifest,
    inputs: &mut BTreeMap<String, String>,
) -> Result<RuntimePacingProfiles, RuntimeExportError> {
    if manifest.schema_version != HOLLER_ML_SCHEMA_VERSION
        || manifest.artifact != "hoot.pacing"
        || manifest.runtime_profiles.is_empty()
    {
        return Err(RuntimeExportError::Invalid(
            "invalid or empty pacing manifest".to_string(),
        ));
    }
    let root = manifest_path.parent().expect("fixed manifest has a parent");
    let declared = verify_stage_outputs(run_dir, root, &manifest.outputs, inputs)?;
    let mut profiles = BTreeMap::new();
    let mut paths = BTreeSet::new();
    for reference in manifest.runtime_profiles {
        if !paths.insert(reference.path.clone()) || !declared.contains_key(&reference.path) {
            return Err(RuntimeExportError::Invalid(format!(
                "pacing runtime artifact is duplicated or undeclared: {}",
                reference.path
            )));
        }
        let path = resolve_beneath(root, &reference.path)?;
        let profile: PacingProfile = read_json(&path)?;
        validate_pacing_profile(&profile)?;
        if profile.source_cluster != reference.source_cluster
            || profiles
                .insert(reference.source_cluster.clone(), profile)
                .is_some()
        {
            return Err(RuntimeExportError::Invalid(format!(
                "pacing source cluster mismatch or duplicate for {}",
                reference.path
            )));
        }
    }
    Ok(RuntimePacingProfiles { profiles })
}

fn load_beats(
    run_dir: &Path,
    manifest_path: &Path,
    manifest: BeatsManifest,
    inputs: &mut BTreeMap<String, String>,
) -> Result<RuntimeBeatTemplates, RuntimeExportError> {
    if manifest.schema_version != HOLLER_ML_SCHEMA_VERSION
        || manifest.artifact != "hoot.beat_templates"
        || manifest.runtime_templates.is_empty()
    {
        return Err(RuntimeExportError::Invalid(
            "invalid or empty beat-template manifest".to_string(),
        ));
    }
    let root = manifest_path.parent().expect("fixed manifest has a parent");
    let declared = verify_stage_outputs(run_dir, root, &manifest.outputs, inputs)?;
    let mut templates = BTreeMap::new();
    let mut paths = BTreeSet::new();
    for relative in manifest.runtime_templates {
        if !paths.insert(relative.clone()) || !declared.contains_key(&relative) {
            return Err(RuntimeExportError::Invalid(format!(
                "beat runtime artifact is duplicated or undeclared: {relative}"
            )));
        }
        let path = resolve_beneath(root, &relative)?;
        let template: BeatTemplate = read_json(&path)?;
        validate_beat_template(&template)?;
        if templates
            .insert(template.source_cluster.clone(), template)
            .is_some()
        {
            return Err(RuntimeExportError::Invalid(format!(
                "duplicate beat source cluster in {relative}"
            )));
        }
    }
    Ok(RuntimeBeatTemplates { templates })
}

fn verify_stage_outputs(
    run_dir: &Path,
    root: &Path,
    outputs: &[HashedPath],
    inputs: &mut BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, RuntimeExportError> {
    if outputs.is_empty() {
        return Err(RuntimeExportError::Invalid(
            "stage manifest declares no outputs".to_string(),
        ));
    }
    let mut declared = BTreeMap::new();
    for output in outputs {
        validate_digest(&output.sha256, &output.path)?;
        if declared
            .insert(output.path.clone(), output.sha256.clone())
            .is_some()
        {
            return Err(RuntimeExportError::Invalid(format!(
                "duplicate stage output {}",
                output.path
            )));
        }
        let path = resolve_beneath(root, &output.path)?;
        let actual = sha256_file(&path)?;
        if actual != output.sha256 {
            return Err(RuntimeExportError::Invalid(format!(
                "stage output hash mismatch for {}",
                output.path
            )));
        }
        record_known_file(run_dir, &path, actual, inputs)?;
    }
    Ok(declared)
}

fn validate_pacing_profile(profile: &PacingProfile) -> Result<(), RuntimeExportError> {
    if profile.schema_version != HOLLER_ML_SCHEMA_VERSION
        || profile.source_cluster.trim().is_empty()
        || profile.targets.is_empty()
    {
        return Err(RuntimeExportError::Invalid(
            "invalid or empty runtime pacing profile".to_string(),
        ));
    }
    let mut previous = -1.0_f32;
    for target in &profile.targets {
        if !target.normalized_position.is_finite()
            || !(0.0..=1.0).contains(&target.normalized_position)
            || target.normalized_position <= previous
            || !target.sentence_length.is_finite()
            || !target.vocabulary_richness.is_finite()
            || !target.syntactic_complexity.is_finite()
        {
            return Err(RuntimeExportError::Invalid(format!(
                "invalid pacing target in {}",
                profile.source_cluster
            )));
        }
        previous = target.normalized_position;
    }
    Ok(())
}

fn validate_beat_template(template: &BeatTemplate) -> Result<(), RuntimeExportError> {
    if template.schema_version != HOLLER_ML_SCHEMA_VERSION
        || template.source_cluster.trim().is_empty()
        || template.beats.is_empty()
        || template.beats.iter().any(|beat| {
            !beat.normalized_position.is_finite()
                || !(0.0..=1.0).contains(&beat.normalized_position)
                || beat.description.trim().is_empty()
        })
    {
        return Err(RuntimeExportError::Invalid(format!(
            "invalid runtime beat template {}",
            template.source_cluster
        )));
    }
    Ok(())
}

fn validate_report(
    run_dir: &Path,
    report: &ValidationReport,
    registry_path: &Path,
    inputs: &mut BTreeMap<String, String>,
) -> Result<(), RuntimeExportError> {
    let register_samples = report
        .registers
        .iter()
        .try_fold(0_usize, |total, register| {
            total.checked_add(register.samples_evaluated)
        });
    if report.schema_version != 1
        || report.contract_version != VALIDATION_CONTRACT_VERSION
        || report.status != ValidationStatus::Passed
        || !report.terminal
        || report.samples_evaluated == 0
        || report.registers.is_empty()
        || register_samples != Some(report.samples_evaluated)
        || report.dataset_manifest.path != "datasets/manifest.json"
        || report.adapter_registry.path != "adapters.ron"
    {
        return Err(RuntimeExportError::Invalid(
            "validation report is not a passed terminal mirror-validation-v1 report".to_string(),
        ));
    }
    validate_frozen_reference(run_dir, &report.dataset_manifest, inputs)?;
    let frozen_registry = validate_frozen_reference(run_dir, &report.adapter_registry, inputs)?;
    if frozen_registry != fs::canonicalize(registry_path)? {
        return Err(RuntimeExportError::Invalid(
            "validation report references a different adapter registry".to_string(),
        ));
    }
    if report.frozen_test_artifacts.is_empty() {
        return Err(RuntimeExportError::Invalid(
            "validation report contains no frozen held-out artifacts".to_string(),
        ));
    }
    let mut frozen_paths = BTreeSet::new();
    for artifact in &report.frozen_test_artifacts {
        if !artifact.path.starts_with("datasets/") || !frozen_paths.insert(artifact.path.clone()) {
            return Err(RuntimeExportError::Invalid(format!(
                "invalid or duplicate frozen validation artifact {}",
                artifact.path
            )));
        }
        validate_frozen_reference(run_dir, artifact, inputs)?;
    }
    Ok(())
}

fn validate_frozen_reference(
    run_dir: &Path,
    artifact: &FrozenArtifact,
    inputs: &mut BTreeMap<String, String>,
) -> Result<PathBuf, RuntimeExportError> {
    validate_digest(&artifact.sha256, &artifact.path)?;
    let path = resolve_beneath(run_dir, &artifact.path)?;
    let actual = sha256_file(&path)?;
    if actual != artifact.sha256 {
        return Err(RuntimeExportError::Invalid(format!(
            "frozen validation artifact hash mismatch for {}",
            artifact.path
        )));
    }
    record_known_file(run_dir, &path, actual, inputs)?;
    Ok(path)
}

fn select_adapters<'a>(
    discovery: &DiscoveryMap,
    registry: &'a AdapterRegistry,
    report: &ValidationReport,
) -> Result<BTreeMap<String, &'a TrainedAdapter>, RuntimeExportError> {
    let report_by_id: BTreeMap<&str, &ValidatedRegister> = report
        .registers
        .iter()
        .map(|register| (register.register_id.as_str(), register))
        .collect();
    if report_by_id.len() != discovery.registers.len()
        || report.registers.len() != discovery.registers.len()
    {
        return Err(RuntimeExportError::Invalid(
            "validation report register set does not match discovery".to_string(),
        ));
    }

    let mut selected = BTreeMap::new();
    let mut selected_jobs = BTreeSet::new();
    for source in &discovery.registers {
        let validated = report_by_id.get(source.id.as_str()).ok_or_else(|| {
            RuntimeExportError::Invalid(format!(
                "validation report is missing register {}",
                source.id
            ))
        })?;
        if validated.register_name != source.name
            || validated.samples_evaluated == 0
            || !validated.gates.passed
        {
            return Err(RuntimeExportError::Invalid(format!(
                "validation gates are incomplete for register {}",
                source.id
            )));
        }
        let matches: Vec<&TrainedAdapter> = registry
            .adapters
            .iter()
            .filter(|adapter| {
                adapter.status == "completed"
                    && (adapter.register_name == source.id || adapter.register_name == source.name)
            })
            .collect();
        if matches.len() != 1 {
            return Err(RuntimeExportError::Invalid(format!(
                "register {} requires exactly one completed adapter; found {}",
                source.id,
                matches.len()
            )));
        }
        let adapter = matches[0];
        validate_adapter(source, adapter, &report.base_model)?;
        if validated.adapter_model_id != adapter.adapter_model_id {
            return Err(RuntimeExportError::Invalid(format!(
                "validated adapter does not match registry for {}",
                source.id
            )));
        }
        if !selected_jobs.insert(adapter.job_id.as_str()) {
            return Err(RuntimeExportError::Invalid(format!(
                "adapter job {} is referenced by multiple registers",
                adapter.job_id
            )));
        }
        selected.insert(source.name.clone(), adapter);
    }
    Ok(selected)
}

fn validate_adapter(
    source: &DiscoveryRegister,
    adapter: &TrainedAdapter,
    report_base_model: &str,
) -> Result<(), RuntimeExportError> {
    validate_digest(&adapter.dataset_sha256, "adapter dataset")?;
    validate_digest(&adapter.config_sha256, "adapter config")?;
    let config = adapter.training_config.as_ref().ok_or_else(|| {
        RuntimeExportError::Invalid(format!(
            "completed adapter {} lacks its training configuration",
            adapter.job_id
        ))
    })?;
    let config_digest = config.sha256().map_err(RuntimeExportError::Json)?;
    let (rank, alpha) = match &config.training_type {
        TrainingType::Lora {
            lora_r, lora_alpha, ..
        } => (*lora_r, *lora_alpha),
    };
    let assistant_only = matches!(
        config.training_method,
        TrainingMethod::Sft {
            train_on_inputs: false
        }
    );
    if adapter.job_id.trim().is_empty()
        || adapter.adapter_model_id.trim().is_empty()
        || adapter.provider_status != "completed"
        || adapter.base_model != source.base_model
        || adapter.base_model != report_base_model
        || adapter.lora_rank != source.lora_rank
        || adapter.lora_alpha != source.lora_alpha
        || adapter.epochs != source.epochs
        || adapter.training_file_id.trim().is_empty()
        || adapter.validation_file_id.trim().is_empty()
        || adapter.dataset_manifest_path.trim().is_empty()
        || adapter.provider_api_version != PROVIDER_API_VERSION
        || config.provider_api_version != PROVIDER_API_VERSION
        || config.model != source.base_model
        || config.suffix != source.id
        || rank != source.lora_rank
        || alpha != source.lora_alpha
        || config.n_epochs != source.epochs
        || (config.learning_rate - source.learning_rate).abs() > f64::EPSILON
        || config_digest != adapter.config_sha256
        || !assistant_only
    {
        return Err(RuntimeExportError::Invalid(format!(
            "adapter metadata/configuration mismatch for register {}",
            source.id
        )));
    }
    Ok(())
}

fn build_register_map(
    discovery: &DiscoveryMap,
    selected: &BTreeMap<String, &TrainedAdapter>,
) -> DeterministicRegisterMap {
    let registers = discovery
        .registers
        .iter()
        .map(|source| {
            let adapter = selected[&source.name];
            (
                source.name.clone(),
                RegisterConfig {
                    description: Some(source.description.clone()),
                    model: ModelId::from(source.base_model.as_str()),
                    lora: LoraId::from(adapter.adapter_model_id.as_str()),
                    candidates: REGISTER_CANDIDATES,
                    temperature: REGISTER_TEMPERATURE,
                    repetition_penalty: REGISTER_REPETITION_PENALTY,
                },
            )
        })
        .collect();
    DeterministicRegisterMap { registers }
}

fn validate_published_cross_references(
    manifest: &RuntimeBundleManifest,
    registers: &RegisterMap,
    profiles: &RegisterProfiles,
    pacing: &RuntimePacingProfiles,
    beats: &RuntimeBeatTemplates,
    adapters: &AdapterRegistry,
) -> Result<(), RuntimeExportError> {
    if registers.registers.len() != manifest.registers.len()
        || profiles.profiles.len() != manifest.registers.len()
        || adapters.adapters.len() != manifest.registers.len()
        || pacing.profiles.len() != manifest.pacing_profiles.len()
        || beats.templates.len() != manifest.beat_templates.len()
    {
        return Err(RuntimeExportError::Invalid(
            "runtime bundle manifest/content counts disagree".to_string(),
        ));
    }
    for bundled in &manifest.registers {
        let config = registers.registers.get(&bundled.name).ok_or_else(|| {
            RuntimeExportError::Invalid(format!("runtime register {} is missing", bundled.name))
        })?;
        if config.model.0 != manifest.base_model
            || config.lora.0 != bundled.adapter_model_id
            || !profiles.profiles.contains_key(&bundled.name)
        {
            return Err(RuntimeExportError::Invalid(format!(
                "runtime register cross-reference mismatch for {}",
                bundled.name
            )));
        }
        let adapter = adapters
            .adapters
            .iter()
            .find(|adapter| adapter.job_id == bundled.job_id)
            .ok_or_else(|| {
                RuntimeExportError::Invalid(format!(
                    "bundled adapter job {} is missing",
                    bundled.job_id
                ))
            })?;
        if adapter.adapter_model_id != bundled.adapter_model_id
            || adapter.base_model != manifest.base_model
            || adapter.status != "completed"
            || adapter.provider_status != "completed"
        {
            return Err(RuntimeExportError::Invalid(format!(
                "bundled adapter is not completed or inference-ready for {}",
                bundled.name
            )));
        }
    }
    for artifact in &manifest.pacing_profiles {
        if pacing
            .profiles
            .get(&artifact.key)
            .is_none_or(|value| value.source_cluster != artifact.source)
        {
            return Err(RuntimeExportError::Invalid(format!(
                "pacing profile reference mismatch for {}",
                artifact.key
            )));
        }
    }
    for artifact in &manifest.beat_templates {
        if beats
            .templates
            .get(&artifact.key)
            .is_none_or(|value| value.source_cluster != artifact.source)
        {
            return Err(RuntimeExportError::Invalid(format!(
                "beat template reference mismatch for {}",
                artifact.key
            )));
        }
    }
    Ok(())
}

fn record_file(
    run_dir: &Path,
    path: &Path,
    inputs: &mut BTreeMap<String, String>,
) -> Result<(), RuntimeExportError> {
    let canonical = fs::canonicalize(path)?;
    let digest = sha256_file(&canonical)?;
    record_known_file(run_dir, &canonical, digest, inputs)
}

fn record_known_file(
    run_dir: &Path,
    path: &Path,
    digest: String,
    inputs: &mut BTreeMap<String, String>,
) -> Result<(), RuntimeExportError> {
    let relative = path.strip_prefix(run_dir).map_err(|_| {
        RuntimeExportError::Invalid(format!("input escapes run directory: {}", path.display()))
    })?;
    let label = relative.to_string_lossy().replace('\\', "/");
    if let Some(prior) = inputs.insert(label.clone(), digest.clone())
        && prior != digest
    {
        return Err(RuntimeExportError::Invalid(format!(
            "input {label} was observed with two different hashes"
        )));
    }
    Ok(())
}

fn resolve_beneath(root: &Path, relative: &str) -> Result<PathBuf, RuntimeExportError> {
    let relative = Path::new(relative);
    if relative.as_os_str().is_empty()
        || relative.is_absolute()
        || relative.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(RuntimeExportError::Invalid(format!(
            "artifact path must be a safe relative path: {}",
            relative.display()
        )));
    }
    let root = fs::canonicalize(root)?;
    let path = fs::canonicalize(root.join(relative))?;
    if !path.starts_with(&root) || !path.is_file() {
        return Err(RuntimeExportError::Invalid(format!(
            "artifact path escapes its root or is not a file: {}",
            relative.display()
        )));
    }
    Ok(path)
}

fn validate_digest(digest: &str, label: &str) -> Result<(), RuntimeExportError> {
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(RuntimeExportError::Invalid(format!(
            "invalid lowercase SHA-256 digest for {label}"
        )));
    }
    Ok(())
}

fn parse_ron_file<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, RuntimeExportError> {
    parse_ron_bytes(&fs::read(path)?)
}

fn parse_ron_bytes<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, RuntimeExportError> {
    ron::de::from_bytes(bytes).map_err(|error| RuntimeExportError::Ron(error.to_string()))
}

fn ron_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>, RuntimeExportError> {
    let mut serialized = ron::ser::to_string_pretty(value, holler_pretty_config())
        .map_err(|error| RuntimeExportError::Ron(error.to_string()))?;
    serialized.push('\n');
    Ok(serialized.into_bytes())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, RuntimeExportError> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn deterministic_json<T: Serialize>(value: &T) -> Result<Vec<u8>, RuntimeExportError> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), RuntimeExportError> {
    let parent = path.parent().ok_or_else(|| {
        RuntimeExportError::Invalid(format!("output has no parent: {}", path.display()))
    })?;
    fs::create_dir_all(parent)?;
    let temporary = parent.join(format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("bundle"),
        std::process::id()
    ));
    let result = (|| -> Result<(), std::io::Error> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(RuntimeExportError::Io)
}
