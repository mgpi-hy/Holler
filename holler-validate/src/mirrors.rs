//! Fail-closed evaluation of adapters on frozen held-out mirror datasets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::runner::DetectionRunner;
use crate::types::{
    BlindSample, DetectorDiagnostic, FrozenArtifact, MIRROR_VALIDATION_CONTRACT_VERSION,
    MetricAggregate, MetricDelta, MirrorValidationReport, RegisterGates, RegisterValidation,
    VALIDATION_REPORT_SCHEMA_VERSION, ValidationStatus, ValidationThresholds,
};

pub const ADAPTER_REGISTRY_CONTRACT: &str = concat!(
    "RON AdapterRegistryV1 { adapters: [TrainedAdapterV1 { register_name, job_id, ",
    "adapter_model_id, base_model, lora_rank, lora_alpha, epochs, training_file_id, ",
    "validation_file_id, dataset_sha256, dataset_manifest_path, config_sha256, ",
    "provider_api_version, training_config, status, provider_status, ",
    "provider_diagnostics, submitted_at, updated_at }] }; exactly one completed ",
    "inference-ready, dataset-bound adapter per dataset register"
);
pub const METRIC_CONTRACT: &str = concat!(
    "semantic=multiset_unigram_f1_v1;length=word_count_ratio_v1;",
    "structure=sentence_paragraph_ratio_v1;style=profile_range_distance_v1"
);
const TOGETHER_CHAT_URL: &str = "https://api.together.ai/v1/chat/completions";
const MAX_SAMPLE_CAP: usize = 50;
const MAX_TIMEOUT_SECONDS: u64 = 600;
const MAX_OUTPUT_TOKENS: u32 = 2_048;

#[derive(Debug)]
pub enum MirrorValidationError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Ron(String),
    Invalid(String),
    Inference(String),
}

impl fmt::Display for MirrorValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "validation I/O error: {error}"),
            Self::Json(error) => write!(f, "validation JSON error: {error}"),
            Self::Ron(error) => write!(f, "adapter/profile RON error: {error}"),
            Self::Invalid(error) => write!(f, "invalid validation input: {error}"),
            Self::Inference(error) => write!(f, "inference failed: {error}"),
        }
    }
}

impl std::error::Error for MirrorValidationError {}

impl From<std::io::Error> for MirrorValidationError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for MirrorValidationError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

#[derive(Debug, Clone)]
pub struct MirrorValidationConfig {
    pub sample_cap: usize,
    pub timeout: Duration,
    pub max_tokens: u32,
    pub thresholds: ValidationThresholds,
}

impl Default for MirrorValidationConfig {
    fn default() -> Self {
        Self {
            sample_cap: 20,
            timeout: Duration::from_secs(120),
            max_tokens: 512,
            thresholds: ValidationThresholds {
                semantic_floor: 0.35,
                semantic_regression_tolerance: 0.05,
                length_structure_regression_tolerance: 0.10,
                style_regression_tolerance: 0.10,
            },
        }
    }
}

impl MirrorValidationConfig {
    pub fn validate(&self) -> Result<(), MirrorValidationError> {
        if !(1..=MAX_SAMPLE_CAP).contains(&self.sample_cap) {
            return Err(MirrorValidationError::Invalid(format!(
                "sample_cap must be in 1..={MAX_SAMPLE_CAP}"
            )));
        }
        if self.timeout.is_zero() || self.timeout.as_secs() > MAX_TIMEOUT_SECONDS {
            return Err(MirrorValidationError::Invalid(format!(
                "timeout must be in 1..={MAX_TIMEOUT_SECONDS} seconds"
            )));
        }
        if !(1..=MAX_OUTPUT_TOKENS).contains(&self.max_tokens) {
            return Err(MirrorValidationError::Invalid(format!(
                "max_tokens must be in 1..={MAX_OUTPUT_TOKENS}"
            )));
        }
        let values = [
            self.thresholds.semantic_floor,
            self.thresholds.semantic_regression_tolerance,
            self.thresholds.length_structure_regression_tolerance,
            self.thresholds.style_regression_tolerance,
        ];
        if values
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(MirrorValidationError::Invalid(
                "validation thresholds must be finite and non-negative".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub temperature: f64,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct InferenceOutput {
    pub text: String,
    pub finish_reason: Option<String>,
}

#[async_trait]
pub trait InferenceBackend: Send + Sync {
    async fn generate(
        &self,
        request: &InferenceRequest,
    ) -> Result<InferenceOutput, MirrorValidationError>;
}

/// Together's non-streaming chat-completions boundary. The API key is only
/// accepted through `TOGETHER_API_KEY`, never a CLI argument or report field.
pub struct TogetherInference {
    client: reqwest::Client,
    api_key: String,
}

impl TogetherInference {
    pub fn from_env(timeout: Duration) -> Result<Self, MirrorValidationError> {
        let api_key = std::env::var("TOGETHER_API_KEY")
            .map_err(|_| {
                MirrorValidationError::Invalid(
                    "TOGETHER_API_KEY is required for explicit live validation".to_string(),
                )
            })?
            .trim()
            .to_string();
        if api_key.is_empty() {
            return Err(MirrorValidationError::Invalid(
                "TOGETHER_API_KEY must not be empty".to_string(),
            ));
        }
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|_| {
                MirrorValidationError::Inference(
                    "could not construct the redacted Together HTTP client".to_string(),
                )
            })?;
        Ok(Self { client, api_key })
    }
}

#[derive(Serialize)]
struct TogetherRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    max_tokens: u32,
    temperature: f64,
    seed: u64,
    stream: bool,
    n: u8,
    reasoning: TogetherReasoning,
    context_length_exceeded_behavior: &'static str,
}

#[derive(Serialize)]
struct TogetherReasoning {
    enabled: bool,
}

#[derive(Deserialize)]
struct TogetherResponse {
    choices: Vec<TogetherChoice>,
}

#[derive(Deserialize)]
struct TogetherChoice {
    message: TogetherMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct TogetherMessage {
    content: String,
}

#[async_trait]
impl InferenceBackend for TogetherInference {
    async fn generate(
        &self,
        request: &InferenceRequest,
    ) -> Result<InferenceOutput, MirrorValidationError> {
        let response = self
            .client
            .post(TOGETHER_CHAT_URL)
            .bearer_auth(&self.api_key)
            .json(&TogetherRequest {
                model: &request.model,
                messages: &request.messages,
                max_tokens: request.max_tokens,
                temperature: request.temperature,
                seed: request.seed,
                stream: false,
                n: 1,
                reasoning: TogetherReasoning { enabled: false },
                context_length_exceeded_behavior: "error",
            })
            .send()
            .await
            .map_err(|_| {
                MirrorValidationError::Inference(
                    "Together request failed (credentials and prompt redacted)".to_string(),
                )
            })?;
        if !response.status().is_success() {
            return Err(MirrorValidationError::Inference(format!(
                "Together returned HTTP {} (response body redacted)",
                response.status()
            )));
        }
        let payload: TogetherResponse = response.json().await.map_err(|_| {
            MirrorValidationError::Inference(
                "Together returned an invalid response (body redacted)".to_string(),
            )
        })?;
        let choice = payload.choices.into_iter().next().ok_or_else(|| {
            MirrorValidationError::Inference(
                "Together returned no completion choices (body redacted)".to_string(),
            )
        })?;
        Ok(InferenceOutput {
            text: choice.message.content,
            finish_reason: choice.finish_reason,
        })
    }
}

#[derive(Debug, Clone)]
pub struct DiagnosticText {
    pub id: String,
    pub text: String,
}

#[async_trait]
pub trait DetectorBackend: Send + Sync {
    async fn diagnose(
        &self,
        texts: &[DiagnosticText],
    ) -> Result<BTreeMap<String, crate::types::DetectorStats>, MirrorValidationError>;
}

pub struct PythonDetectorBackend {
    runner: DetectionRunner,
}

impl PythonDetectorBackend {
    pub fn new() -> Self {
        Self {
            runner: DetectionRunner::new(),
        }
    }
}

impl Default for PythonDetectorBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl DetectorBackend for PythonDetectorBackend {
    async fn diagnose(
        &self,
        texts: &[DiagnosticText],
    ) -> Result<BTreeMap<String, crate::types::DetectorStats>, MirrorValidationError> {
        let directory = tempfile::tempdir()?;
        let input = directory.path().join("detector-input.json");
        let output = directory.path().join("detector-output.json");
        let rows: Vec<_> = texts
            .iter()
            .map(|text| serde_json::json!({"id": text.id, "text": text.text}))
            .collect();
        fs::write(&input, serde_json::to_vec(&rows)?)?;
        let report = self.runner.detect(&input, &output).await.map_err(|_| {
            MirrorValidationError::Inference(
                "detector diagnostics failed (details redacted)".to_string(),
            )
        })?;
        Ok(report.summary.detectors.into_iter().collect())
    }
}

#[derive(Deserialize)]
struct GlobalDatasetManifest {
    schema_version: u32,
    compiler_contract_version: String,
    revision_contract_version: String,
    registers: Vec<GlobalRegister>,
    files: Vec<DatasetFile>,
}

#[derive(Deserialize)]
struct GlobalRegister {
    id: String,
    name: String,
    manifest: String,
    manifest_sha256: String,
    counts: SplitCounts,
}

#[derive(Deserialize)]
struct SplitCounts {
    test: usize,
}

#[derive(Deserialize)]
struct DatasetFile {
    path: String,
    sha256: String,
}

#[derive(Deserialize)]
struct RegisterDatasetManifest {
    schema_version: u32,
    compiler_contract_version: String,
    revision_contract_version: String,
    register: DatasetRegister,
    splits: DatasetSplits,
}

#[derive(Deserialize)]
struct DatasetRegister {
    id: String,
    name: String,
}

#[derive(Deserialize)]
struct DatasetSplits {
    test: DatasetSplit,
}

#[derive(Deserialize)]
struct DatasetSplit {
    path: String,
    sha256: String,
    count: usize,
    pair_ids: Vec<String>,
    target_sha256: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DatasetRow {
    messages: Vec<ChatMessage>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AdapterRegistryV1 {
    adapters: Vec<TrainedAdapterV1>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainedAdapterV1 {
    register_name: String,
    job_id: String,
    adapter_model_id: String,
    base_model: String,
    lora_rank: u32,
    lora_alpha: u32,
    epochs: u32,
    training_file_id: String,
    validation_file_id: String,
    dataset_sha256: String,
    dataset_manifest_path: String,
    config_sha256: String,
    provider_api_version: String,
    training_config: Option<OpaqueTrainingConfig>,
    status: String,
    provider_status: String,
    provider_diagnostics: Vec<String>,
    submitted_at: Option<String>,
    updated_at: Option<String>,
}

/// The registry owns this nested schema. Consume it without coupling the
/// validator to provider-tuning enums while keeping the outer registry strict.
#[derive(Debug, Clone, Copy)]
struct OpaqueTrainingConfig;

impl<'de> Deserialize<'de> for OpaqueTrainingConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        IgnoredAny::deserialize(deserializer)?;
        Ok(Self)
    }
}

#[derive(Debug, Deserialize)]
struct RegisterProfiles {
    profiles: BTreeMap<String, RegisterProfile>,
}

#[derive(Debug, Deserialize)]
struct RegisterProfile {
    name: String,
    targets: BTreeMap<String, FeatureTarget>,
}

#[derive(Debug, Deserialize)]
struct FeatureTarget {
    min: f64,
    max: f64,
}

#[derive(Debug, Clone)]
struct HeldOutSample {
    register_id: String,
    register_name: String,
    pair_id: String,
    prompt: Vec<ChatMessage>,
    reference: String,
}

#[derive(Debug, Clone)]
struct PreparedRegister {
    id: String,
    name: String,
    adapter: TrainedAdapterV1,
    samples: Vec<HeldOutSample>,
}

#[derive(Default)]
struct MetricAccumulator {
    semantic: f64,
    length: f64,
    structure: f64,
    style: f64,
    count: usize,
    style_count: usize,
    style_features: usize,
}

impl MetricAccumulator {
    fn add(&mut self, metrics: &TextMetrics) {
        self.semantic += metrics.semantic;
        self.length += metrics.length;
        self.structure += metrics.structure;
        self.count += 1;
        if let Some(style) = metrics.style {
            self.style += style;
            self.style_count += 1;
            self.style_features += metrics.style_features;
        }
    }

    fn finish(&self) -> MetricAggregate {
        let denominator = self.count.max(1) as f64;
        MetricAggregate {
            semantic_preservation: round6(self.semantic / denominator),
            length_fidelity: round6(self.length / denominator),
            structure_fidelity: round6(self.structure / denominator),
            register_style_distance: (self.style_count > 0)
                .then(|| round6(self.style / self.style_count as f64)),
            style_features_evaluated: self.style_features,
        }
    }
}

struct TextMetrics {
    semantic: f64,
    length: f64,
    structure: f64,
    style: Option<f64>,
    style_features: usize,
}

struct FrozenInput {
    path: PathBuf,
    relative: String,
    sha256: String,
}

struct PreparedEvaluation {
    dataset_manifest: FrozenInput,
    adapter_registry: FrozenInput,
    profile_artifact: Option<FrozenInput>,
    test_artifacts: Vec<FrozenInput>,
    base_model: String,
    registers: Vec<PreparedRegister>,
    profiles: Option<RegisterProfiles>,
}

pub async fn evaluate_mirrors(
    run_dir: &Path,
    inference: &dyn InferenceBackend,
    detector: Option<&dyn DetectorBackend>,
    config: &MirrorValidationConfig,
) -> Result<MirrorValidationReport, MirrorValidationError> {
    config.validate()?;
    let run_dir = fs::canonicalize(run_dir)?;
    let report_path = checked_report_path(&run_dir)?;
    if report_path.exists() {
        fs::remove_file(&report_path)?;
    }

    let prepared = prepare_evaluation(&run_dir)?;
    if config.sample_cap < prepared.registers.len() {
        return Err(MirrorValidationError::Invalid(format!(
            "sample_cap {} cannot cover {} registers",
            config.sample_cap,
            prepared.registers.len()
        )));
    }
    // Freeze, then independently verify every byte before the first provider
    // call. Preflight failures therefore incur no network or paid work.
    verify_frozen(&prepared)?;
    let samples = select_samples(&prepared.registers, config.sample_cap);

    let mut base_metrics: BTreeMap<String, MetricAccumulator> = BTreeMap::new();
    let mut adapter_metrics: BTreeMap<String, MetricAccumulator> = BTreeMap::new();
    let mut blind_samples = Vec::new();
    let mut diagnostic_texts = Vec::new();

    for sample in &samples {
        let register = prepared
            .registers
            .iter()
            .find(|register| register.id == sample.register_id)
            .expect("sample register prepared during preflight");
        let seed = sample_seed(&prepared.dataset_manifest.sha256, &sample.pair_id);
        let base = generate_checked(
            inference,
            InferenceRequest {
                model: prepared.base_model.clone(),
                messages: sample.prompt.clone(),
                max_tokens: config.max_tokens,
                temperature: 0.0,
                seed,
            },
            config.timeout,
        )
        .await?;
        // Recheck before spending on the paired adapter request. If anything
        // changed during base inference, the comparison is no longer valid.
        verify_frozen(&prepared)?;
        let adapter = generate_checked(
            inference,
            InferenceRequest {
                model: register.adapter.adapter_model_id.clone(),
                messages: sample.prompt.clone(),
                max_tokens: config.max_tokens,
                temperature: 0.0,
                seed,
            },
            config.timeout,
        )
        .await?;

        let profile = prepared
            .profiles
            .as_ref()
            .and_then(|profiles| profiles.profiles.get(&sample.register_name));
        base_metrics
            .entry(sample.register_id.clone())
            .or_default()
            .add(&measure_text(&base.text, &sample.reference, profile));
        adapter_metrics
            .entry(sample.register_id.clone())
            .or_default()
            .add(&measure_text(&adapter.text, &sample.reference, profile));

        let assignment = sha256_hex(
            format!(
                "{}\0{}\0blind-assignment-v1",
                prepared.dataset_manifest.sha256, sample.pair_id
            )
            .as_bytes(),
        );
        let adapter_is_a = assignment.as_bytes()[0].is_multiple_of(2);
        let (response_a, response_b, hidden) = if adapter_is_a {
            (adapter.text.clone(), base.text.clone(), "adapter=a;base=b")
        } else {
            (base.text.clone(), adapter.text.clone(), "base=a;adapter=b")
        };
        blind_samples.push(BlindSample {
            sample_id: sample.pair_id.clone(),
            register_id: sample.register_id.clone(),
            prompt_sha256: sha256_hex(&serde_json::to_vec(&sample.prompt)?),
            response_a,
            response_b,
            assignment_commitment_sha256: sha256_hex(
                format!(
                    "{}\0{}\0{}",
                    prepared.dataset_manifest.sha256, sample.pair_id, hidden
                )
                .as_bytes(),
            ),
        });
        diagnostic_texts.push(DiagnosticText {
            id: format!("{}:base", sample.pair_id),
            text: base.text,
        });
        diagnostic_texts.push(DiagnosticText {
            id: format!("{}:adapter", sample.pair_id),
            text: adapter.text,
        });
    }

    // A provider or concurrent process must not be able to change the held-out
    // corpus while evaluation is in flight and still receive a valid report.
    verify_frozen(&prepared)?;

    let mut validations = Vec::new();
    for register in &prepared.registers {
        let Some(base) = base_metrics
            .get(&register.id)
            .map(MetricAccumulator::finish)
        else {
            continue;
        };
        let adapter = adapter_metrics
            .get(&register.id)
            .expect("base and adapter metrics are accumulated together")
            .finish();
        let delta = MetricDelta {
            semantic_preservation: round6(
                adapter.semantic_preservation - base.semantic_preservation,
            ),
            length_fidelity: round6(adapter.length_fidelity - base.length_fidelity),
            structure_fidelity: round6(adapter.structure_fidelity - base.structure_fidelity),
            register_style_distance: match (
                base.register_style_distance,
                adapter.register_style_distance,
            ) {
                (Some(base), Some(adapter)) => Some(round6(base - adapter)),
                _ => None,
            },
        };
        let semantic_preserved = adapter.semantic_preservation >= config.thresholds.semantic_floor
            && adapter.semantic_preservation + config.thresholds.semantic_regression_tolerance
                >= base.semantic_preservation;
        let length_structure_preserved = adapter.length_fidelity
            + config.thresholds.length_structure_regression_tolerance
            >= base.length_fidelity
            && adapter.structure_fidelity + config.thresholds.length_structure_regression_tolerance
                >= base.structure_fidelity;
        let style_preserved = match (
            base.register_style_distance,
            adapter.register_style_distance,
        ) {
            (Some(base), Some(adapter)) => {
                Some(adapter <= base + config.thresholds.style_regression_tolerance)
            }
            _ => None,
        };
        let gates = RegisterGates {
            semantic_preserved,
            length_structure_preserved,
            style_preserved,
            passed: semantic_preserved
                && length_structure_preserved
                && style_preserved.unwrap_or(true),
        };
        validations.push(RegisterValidation {
            register_id: register.id.clone(),
            register_name: register.name.clone(),
            adapter_model_id: register.adapter.adapter_model_id.clone(),
            samples_evaluated: base_metrics[&register.id].count,
            base,
            adapter,
            delta,
            gates,
        });
    }
    let status = if validations.iter().all(|register| register.gates.passed) {
        ValidationStatus::Passed
    } else {
        ValidationStatus::Failed
    };

    let detector_diagnostics = if let Some(detector) = detector {
        match detector.diagnose(&diagnostic_texts).await {
            Ok(detectors) => DetectorDiagnostic {
                diagnostic_only: true,
                status: "complete".to_string(),
                detectors,
                error: None,
            },
            Err(_) => DetectorDiagnostic {
                diagnostic_only: true,
                status: "failed".to_string(),
                detectors: BTreeMap::new(),
                error: Some("diagnostic backend failed; details redacted".to_string()),
            },
        }
    } else {
        DetectorDiagnostic {
            diagnostic_only: true,
            status: "not_requested".to_string(),
            detectors: BTreeMap::new(),
            error: None,
        }
    };

    // Detector execution is non-gating, but it is still an external process
    // boundary. Never publish a report if inputs changed while it ran.
    verify_frozen(&prepared)?;

    let report = MirrorValidationReport {
        schema_version: VALIDATION_REPORT_SCHEMA_VERSION,
        contract_version: MIRROR_VALIDATION_CONTRACT_VERSION.to_string(),
        terminal: status.is_terminal(),
        status,
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        dataset_manifest: frozen_artifact(&prepared.dataset_manifest),
        adapter_registry: frozen_artifact(&prepared.adapter_registry),
        register_profiles: prepared.profile_artifact.as_ref().map(frozen_artifact),
        frozen_test_artifacts: prepared
            .test_artifacts
            .iter()
            .map(frozen_artifact)
            .collect(),
        base_model: prepared.base_model,
        sample_cap: config.sample_cap,
        samples_evaluated: samples.len(),
        metric_contract: METRIC_CONTRACT.to_string(),
        thresholds: config.thresholds.clone(),
        registers: validations,
        blind_samples,
        detector_diagnostics,
        adapter_registry_contract: ADAPTER_REGISTRY_CONTRACT.to_string(),
    };
    atomic_write_json(&report_path, &report)?;
    Ok(report)
}

async fn generate_checked(
    backend: &dyn InferenceBackend,
    request: InferenceRequest,
    timeout: Duration,
) -> Result<InferenceOutput, MirrorValidationError> {
    let output = tokio::time::timeout(timeout, backend.generate(&request))
        .await
        .map_err(|_| {
            MirrorValidationError::Inference(format!(
                "model request timed out after {} seconds",
                timeout.as_secs()
            ))
        })??;
    if output.text.trim().is_empty() {
        return Err(MirrorValidationError::Inference(
            "model returned an empty completion".to_string(),
        ));
    }
    if output.finish_reason.as_deref() == Some("length") {
        return Err(MirrorValidationError::Inference(
            "model completion was truncated at max_tokens".to_string(),
        ));
    }
    Ok(output)
}

fn prepare_evaluation(run_dir: &Path) -> Result<PreparedEvaluation, MirrorValidationError> {
    let dataset_root = fs::canonicalize(run_dir.join("datasets"))?;
    if !dataset_root.starts_with(run_dir) {
        return Err(MirrorValidationError::Invalid(
            "datasets directory escapes the run directory".to_string(),
        ));
    }
    let dataset_path = resolve_beneath(&dataset_root, "manifest.json")?;
    let dataset_bytes = fs::read(&dataset_path)?;
    let dataset: GlobalDatasetManifest = serde_json::from_slice(&dataset_bytes)?;
    if dataset.schema_version != 1 {
        return Err(MirrorValidationError::Invalid(format!(
            "unsupported dataset schema_version {}",
            dataset.schema_version
        )));
    }
    if dataset.registers.is_empty() {
        return Err(MirrorValidationError::Invalid(
            "dataset contains no registers".to_string(),
        ));
    }
    let dataset_manifest = FrozenInput {
        path: dataset_path,
        relative: "datasets/manifest.json".to_string(),
        sha256: sha256_hex(&dataset_bytes),
    };

    let mut global_files = BTreeMap::new();
    for file in &dataset.files {
        validate_digest(&file.sha256, &file.path)?;
        if global_files
            .insert(file.path.clone(), file.sha256.clone())
            .is_some()
        {
            return Err(MirrorValidationError::Invalid(format!(
                "duplicate dataset file {}",
                file.path
            )));
        }
        let path = resolve_beneath(&dataset_root, &file.path)?;
        let actual = sha256_file(&path)?;
        if actual != file.sha256 {
            return Err(MirrorValidationError::Invalid(format!(
                "dataset file hash is stale for {}",
                file.path
            )));
        }
    }

    let registry_candidate = run_dir.join("adapters.ron");
    if !registry_candidate.exists() {
        return Err(MirrorValidationError::Invalid(format!(
            "missing adapter registry {}; expected contract: {ADAPTER_REGISTRY_CONTRACT}",
            registry_candidate.display()
        )));
    }
    let registry_path = resolve_beneath(run_dir, "adapters.ron")?;
    let registry_bytes = fs::read(&registry_path)?;
    let registry: AdapterRegistryV1 = ron::de::from_bytes(&registry_bytes).map_err(|error| {
        MirrorValidationError::Ron(format!(
            "adapter registry does not satisfy {ADAPTER_REGISTRY_CONTRACT}: {error}"
        ))
    })?;
    let adapter_registry = FrozenInput {
        path: registry_path,
        relative: "adapters.ron".to_string(),
        sha256: sha256_hex(&registry_bytes),
    };

    let profiles_relative = "artifacts/clustering/register_profiles.ron";
    let profiles_candidate = run_dir.join(profiles_relative);
    let (profiles, profile_artifact) = if profiles_candidate.exists() {
        let profiles_path = resolve_beneath(run_dir, profiles_relative)?;
        let raw = fs::read(&profiles_path)?;
        let artifact = FrozenInput {
            path: profiles_path,
            relative: profiles_relative.to_string(),
            sha256: sha256_hex(&raw),
        };
        let profiles: RegisterProfiles = ron::de::from_bytes(&raw)
            .map_err(|error| MirrorValidationError::Ron(error.to_string()))?;
        for (name, profile) in &profiles.profiles {
            if profile.name != *name {
                return Err(MirrorValidationError::Invalid(format!(
                    "register profile key/name mismatch for {name}"
                )));
            }
            for (feature, target) in &profile.targets {
                if !target.min.is_finite() || !target.max.is_finite() || target.min > target.max {
                    return Err(MirrorValidationError::Invalid(format!(
                        "invalid register target {name}.{feature}"
                    )));
                }
            }
        }
        (Some(profiles), Some(artifact))
    } else {
        (None, None)
    };

    let mut prepared_registers = Vec::new();
    let mut test_artifacts = Vec::new();
    let mut base_model: Option<String> = None;
    let mut seen_register_ids = BTreeSet::new();
    let mut seen_register_names = BTreeSet::new();
    let mut seen_pair_ids = BTreeSet::new();
    let mut assigned_adapter_ids = BTreeSet::new();
    for global in &dataset.registers {
        if global.id.trim().is_empty() || !seen_register_ids.insert(global.id.clone()) {
            return Err(MirrorValidationError::Invalid(format!(
                "duplicate or empty register id {}",
                global.id
            )));
        }
        if global.name.trim().is_empty() || !seen_register_names.insert(global.name.clone()) {
            return Err(MirrorValidationError::Invalid(format!(
                "duplicate or empty register name {}",
                global.name
            )));
        }
        if global.counts.test == 0 {
            return Err(MirrorValidationError::Invalid(format!(
                "register {} has no held-out test examples",
                global.id
            )));
        }
        let sidecar_path = resolve_beneath(&dataset_root, &global.manifest)?;
        let sidecar_bytes = fs::read(&sidecar_path)?;
        let sidecar_sha256 = sha256_hex(&sidecar_bytes);
        if sidecar_sha256 != global.manifest_sha256
            || global_files.get(&global.manifest) != Some(&sidecar_sha256)
        {
            return Err(MirrorValidationError::Invalid(format!(
                "register manifest hash is stale for {}",
                global.id
            )));
        }
        let sidecar: RegisterDatasetManifest = serde_json::from_slice(&sidecar_bytes)?;
        if sidecar.schema_version != dataset.schema_version
            || sidecar.compiler_contract_version != dataset.compiler_contract_version
            || sidecar.revision_contract_version != dataset.revision_contract_version
            || sidecar.register.id != global.id
            || sidecar.register.name != global.name
        {
            return Err(MirrorValidationError::Invalid(format!(
                "register manifest contract mismatch for {}",
                global.id
            )));
        }
        let split = sidecar.splits.test;
        if split.count != global.counts.test
            || split.count != split.pair_ids.len()
            || split.count != split.target_sha256.len()
        {
            return Err(MirrorValidationError::Invalid(format!(
                "incomplete held-out metadata for {}",
                global.id
            )));
        }
        validate_digest(&split.sha256, &split.path)?;
        let test_path = resolve_beneath(&dataset_root, &split.path)?;
        let test_sha256 = sha256_file(&test_path)?;
        if test_sha256 != split.sha256 || global_files.get(&split.path) != Some(&test_sha256) {
            return Err(MirrorValidationError::Invalid(format!(
                "frozen test hash is stale for {}",
                global.id
            )));
        }
        let rows = load_test_rows(&test_path)?;
        if rows.len() != split.count {
            return Err(MirrorValidationError::Invalid(format!(
                "held-out row count mismatch for {}",
                global.id
            )));
        }
        let mut samples = Vec::new();
        for (index, row) in rows.into_iter().enumerate() {
            let pair_id = split.pair_ids[index].clone();
            if pair_id.is_empty() || !seen_pair_ids.insert(pair_id.clone()) {
                return Err(MirrorValidationError::Invalid(format!(
                    "duplicate or empty held-out pair_id for {}",
                    global.id
                )));
            }
            validate_messages(&row.messages, &pair_id)?;
            let reference = row.messages[2].content.clone();
            let reference_sha256 = sha256_hex(reference.as_bytes());
            if reference_sha256 != split.target_sha256[index] {
                return Err(MirrorValidationError::Invalid(format!(
                    "held-out target hash mismatch for {pair_id}"
                )));
            }
            samples.push(HeldOutSample {
                register_id: global.id.clone(),
                register_name: global.name.clone(),
                pair_id,
                prompt: row.messages[..2].to_vec(),
                reference,
            });
        }

        let mut adapters = registry.adapters.iter().filter(|adapter| {
            (adapter.register_name == global.name || adapter.register_name == global.id)
                && adapter.status == "completed"
                && !adapter.adapter_model_id.trim().is_empty()
        });
        let adapter = adapters.next().cloned().ok_or_else(|| {
            MirrorValidationError::Invalid(format!(
                "missing completed inference-ready adapter for register {} ({})",
                global.id, global.name
            ))
        })?;
        if adapters.next().is_some() {
            return Err(MirrorValidationError::Invalid(format!(
                "multiple completed adapters for register {}; registry is ambiguous",
                global.id
            )));
        }
        validate_adapter_metadata(&adapter, &global.id, &sidecar_path, &sidecar_sha256)?;
        if !assigned_adapter_ids.insert(adapter.adapter_model_id.clone()) {
            return Err(MirrorValidationError::Invalid(format!(
                "adapter {} is assigned to multiple registers",
                adapter.adapter_model_id
            )));
        }
        if let Some(expected) = &base_model {
            if adapter.base_model != *expected {
                return Err(MirrorValidationError::Invalid(format!(
                    "mismatched base model for register {}: expected {}, got {}",
                    global.id, expected, adapter.base_model
                )));
            }
        } else {
            base_model = Some(adapter.base_model.clone());
        }

        test_artifacts.push(FrozenInput {
            path: sidecar_path,
            relative: format!("datasets/{}", global.manifest),
            sha256: sidecar_sha256,
        });
        test_artifacts.push(FrozenInput {
            path: test_path,
            relative: format!("datasets/{}", split.path),
            sha256: test_sha256,
        });
        prepared_registers.push(PreparedRegister {
            id: global.id.clone(),
            name: global.name.clone(),
            adapter,
            samples,
        });
    }
    prepared_registers.sort_by(|left, right| left.id.cmp(&right.id));
    test_artifacts.sort_by(|left, right| left.relative.cmp(&right.relative));

    Ok(PreparedEvaluation {
        dataset_manifest,
        adapter_registry,
        profile_artifact,
        test_artifacts,
        base_model: base_model.expect("non-empty registers produce a base model"),
        registers: prepared_registers,
        profiles,
    })
}

fn validate_adapter_metadata(
    adapter: &TrainedAdapterV1,
    register_id: &str,
    sidecar_path: &Path,
    sidecar_sha256: &str,
) -> Result<(), MirrorValidationError> {
    if adapter.job_id.trim().is_empty()
        || adapter.base_model.trim().is_empty()
        || adapter.training_file_id.trim().is_empty()
        || adapter.validation_file_id.trim().is_empty()
        || adapter.provider_api_version.trim().is_empty()
        || adapter.provider_status.trim().is_empty()
        || adapter.training_config.is_none()
        || adapter.lora_rank == 0
        || adapter.lora_alpha == 0
        || adapter.epochs == 0
    {
        return Err(MirrorValidationError::Invalid(format!(
            "adapter metadata is incomplete for register {register_id}; expected {ADAPTER_REGISTRY_CONTRACT}"
        )));
    }
    validate_digest(&adapter.dataset_sha256, "adapter.dataset_sha256")?;
    validate_digest(&adapter.config_sha256, "adapter.config_sha256")?;
    if adapter.dataset_sha256 != sidecar_sha256 {
        return Err(MirrorValidationError::Invalid(format!(
            "adapter dataset digest does not match the frozen sidecar for register {register_id}"
        )));
    }
    let recorded_manifest = fs::canonicalize(&adapter.dataset_manifest_path).map_err(|_| {
        MirrorValidationError::Invalid(format!(
            "adapter dataset manifest path is unavailable for register {register_id}"
        ))
    })?;
    if recorded_manifest != sidecar_path {
        return Err(MirrorValidationError::Invalid(format!(
            "adapter dataset manifest path does not match register {register_id}"
        )));
    }
    let _ = (
        &adapter.provider_diagnostics,
        &adapter.submitted_at,
        &adapter.updated_at,
    );
    Ok(())
}

fn load_test_rows(path: &Path) -> Result<Vec<DatasetRow>, MirrorValidationError> {
    let raw = fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (line_index, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            return Err(MirrorValidationError::Invalid(format!(
                "blank JSONL row at {}:{}",
                path.display(),
                line_index + 1
            )));
        }
        let row: DatasetRow = serde_json::from_str(line).map_err(|error| {
            MirrorValidationError::Invalid(format!(
                "invalid JSONL row at {}:{}: {error}",
                path.display(),
                line_index + 1
            ))
        })?;
        rows.push(row);
    }
    Ok(rows)
}

fn validate_messages(messages: &[ChatMessage], pair_id: &str) -> Result<(), MirrorValidationError> {
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message.role.as_str())
        .collect();
    if roles != ["system", "user", "assistant"]
        || messages
            .iter()
            .any(|message| message.content.trim().is_empty())
    {
        return Err(MirrorValidationError::Invalid(format!(
            "held-out messages for {pair_id} must be non-empty system/user/assistant"
        )));
    }
    Ok(())
}

fn select_samples(registers: &[PreparedRegister], cap: usize) -> Vec<HeldOutSample> {
    let mut selected = Vec::new();
    let mut index = 0;
    while selected.len() < cap {
        let mut added = false;
        for register in registers {
            if let Some(sample) = register.samples.get(index) {
                selected.push(sample.clone());
                added = true;
                if selected.len() == cap {
                    break;
                }
            }
        }
        if !added {
            break;
        }
        index += 1;
    }
    selected
}

fn verify_frozen(prepared: &PreparedEvaluation) -> Result<(), MirrorValidationError> {
    for artifact in std::iter::once(&prepared.dataset_manifest)
        .chain(std::iter::once(&prepared.adapter_registry))
        .chain(prepared.profile_artifact.iter())
        .chain(prepared.test_artifacts.iter())
    {
        if sha256_file(&artifact.path)? != artifact.sha256 {
            return Err(MirrorValidationError::Invalid(format!(
                "frozen artifact changed during validation: {}",
                artifact.relative
            )));
        }
    }
    Ok(())
}

fn frozen_artifact(input: &FrozenInput) -> FrozenArtifact {
    FrozenArtifact {
        path: input.relative.clone(),
        sha256: input.sha256.clone(),
    }
}

fn checked_report_path(run_dir: &Path) -> Result<PathBuf, MirrorValidationError> {
    let validation_dir = run_dir.join("validation");
    fs::create_dir_all(&validation_dir)?;
    let canonical = fs::canonicalize(&validation_dir)?;
    if !canonical.starts_with(run_dir) {
        return Err(MirrorValidationError::Invalid(
            "validation output directory escapes the run directory".to_string(),
        ));
    }
    Ok(canonical.join("report.json"))
}

fn resolve_beneath(root: &Path, relative: &str) -> Result<PathBuf, MirrorValidationError> {
    let relative = Path::new(relative);
    if relative.is_absolute() {
        return Err(MirrorValidationError::Invalid(format!(
            "artifact path must be relative: {}",
            relative.display()
        )));
    }
    let path = fs::canonicalize(root.join(relative))?;
    if !path.starts_with(root) {
        return Err(MirrorValidationError::Invalid(format!(
            "artifact path escapes dataset root: {}",
            relative.display()
        )));
    }
    Ok(path)
}

fn validate_digest(digest: &str, name: &str) -> Result<(), MirrorValidationError> {
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(MirrorValidationError::Invalid(format!(
            "invalid lowercase SHA-256 digest for {name}"
        )));
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    Ok(sha256_hex(&fs::read(path)?))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn sample_seed(dataset_sha256: &str, pair_id: &str) -> u64 {
    let digest = Sha256::digest(format!("{dataset_sha256}\0{pair_id}\0inference-v1").as_bytes());
    u64::from_be_bytes(digest[..8].try_into().expect("SHA-256 has eight bytes"))
}

fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), MirrorValidationError> {
    let parent = path.parent().ok_or_else(|| {
        MirrorValidationError::Invalid("validation report has no parent directory".to_string())
    })?;
    fs::create_dir_all(parent)?;
    let bytes = serde_json::to_vec_pretty(value)?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    temporary.write_all(&bytes)?;
    temporary.flush()?;
    temporary.as_file().sync_all()?;
    temporary
        .persist(path)
        .map_err(|error| MirrorValidationError::Io(error.error))?;
    Ok(())
}

fn measure_text(output: &str, reference: &str, profile: Option<&RegisterProfile>) -> TextMetrics {
    let output_words = words(output);
    let reference_words = words(reference);
    let semantic = multiset_f1(&output_words, &reference_words);
    let length = ratio_score(output_words.len(), reference_words.len());
    let structure = (ratio_score(sentence_count(output), sentence_count(reference))
        + ratio_score(paragraph_count(output), paragraph_count(reference)))
        / 2.0;
    let (style, style_features) = profile
        .and_then(|profile| style_distance(output, profile))
        .map(|(distance, count)| (Some(distance), count))
        .unwrap_or((None, 0));
    TextMetrics {
        semantic,
        length,
        structure,
        style,
        style_features,
    }
}

fn words(text: &str) -> Vec<String> {
    text.split(|character: char| !character.is_alphanumeric() && character != '\'')
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn multiset_f1(output: &[String], reference: &[String]) -> f64 {
    if output.is_empty() || reference.is_empty() {
        return 0.0;
    }
    let mut output_counts = BTreeMap::new();
    let mut reference_counts = BTreeMap::new();
    for word in output {
        *output_counts.entry(word).or_insert(0_usize) += 1;
    }
    for word in reference {
        *reference_counts.entry(word).or_insert(0_usize) += 1;
    }
    let common: usize = output_counts
        .iter()
        .map(|(word, count)| count.min(reference_counts.get(word).unwrap_or(&0)))
        .sum();
    let precision = common as f64 / output.len() as f64;
    let recall = common as f64 / reference.len() as f64;
    if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

fn ratio_score(left: usize, right: usize) -> f64 {
    if left == 0 && right == 0 {
        1.0
    } else if left == 0 || right == 0 {
        0.0
    } else {
        left.min(right) as f64 / left.max(right) as f64
    }
}

fn sentence_count(text: &str) -> usize {
    let count = text
        .chars()
        .filter(|character| matches!(character, '.' | '!' | '?'))
        .count();
    count.max(usize::from(!text.trim().is_empty()))
}

fn paragraph_count(text: &str) -> usize {
    text.split("\n\n")
        .filter(|paragraph| !paragraph.trim().is_empty())
        .count()
}

fn style_distance(text: &str, profile: &RegisterProfile) -> Option<(f64, usize)> {
    let word_values = words(text);
    let sentences = sentence_count(text).max(1);
    let sentence_lengths: Vec<f64> = text
        .split(['.', '!', '?'])
        .map(words)
        .filter(|sentence| !sentence.is_empty())
        .map(|sentence| sentence.len() as f64)
        .collect();
    let sentence_lengths = if sentence_lengths.is_empty() {
        vec![word_values.len() as f64]
    } else {
        sentence_lengths
    };
    let mean = sentence_lengths.iter().sum::<f64>() / sentence_lengths.len() as f64;
    let variance = sentence_lengths
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / sentence_lengths.len() as f64;
    let mut sorted = sentence_lengths.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if sorted.len() % 2 == 0 {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    } else {
        sorted[sorted.len() / 2]
    };
    let unique = word_values.iter().collect::<BTreeSet<_>>().len();
    let hapax = {
        let mut counts = BTreeMap::new();
        for word in &word_values {
            *counts.entry(word).or_insert(0_usize) += 1;
        }
        counts.values().filter(|count| **count == 1).count()
    };
    let per_sentence = |needle: char| text.matches(needle).count() as f64 / sentences as f64;
    let mut values = BTreeMap::new();
    values.insert("sentence_count", sentences as f64);
    values.insert("sentence_length_mean", mean);
    values.insert("sentence_length_median", median);
    values.insert("sentence_length_variance", variance);
    values.insert(
        "sentence_length_min",
        sentence_lengths
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min),
    );
    values.insert(
        "sentence_length_max",
        sentence_lengths.iter().copied().fold(0.0, f64::max),
    );
    values.insert("ttr", unique as f64 / word_values.len().max(1) as f64);
    values.insert(
        "hapax_ratio",
        hapax as f64 / word_values.len().max(1) as f64,
    );
    values.insert("semicolons_per_sentence", per_sentence(';'));
    values.insert("colons_per_sentence", per_sentence(':'));
    values.insert("commas_per_sentence", per_sentence(','));
    values.insert(
        "parentheses_per_sentence",
        (text.matches('(').count() + text.matches(')').count()) as f64 / sentences as f64,
    );
    values.insert("question_marks_per_sentence", per_sentence('?'));
    values.insert("exclamation_marks_per_sentence", per_sentence('!'));
    values.insert(
        "dashes_per_sentence",
        (text.matches('-').count() + text.matches('—').count()) as f64 / sentences as f64,
    );

    let mut total = 0.0;
    let mut count = 0;
    for (feature, target) in &profile.targets {
        let Some(value) = values.get(feature.as_str()) else {
            continue;
        };
        let raw_distance = if value < &target.min {
            target.min - value
        } else if value > &target.max {
            value - target.max
        } else {
            0.0
        };
        let scale = (target.max - target.min)
            .max(((target.min + target.max) / 2.0).abs() * 0.10)
            .max(1e-6);
        total += raw_distance / scale;
        count += 1;
    }
    (count > 0).then(|| (total / count as f64, count))
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}
