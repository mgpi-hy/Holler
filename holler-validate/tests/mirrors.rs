use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use holler_validate::mirrors::{
    ChatMessage, DetectorBackend, DiagnosticText, InferenceBackend, InferenceOutput,
    InferenceRequest, METRIC_CONTRACT, MirrorValidationConfig, MirrorValidationError,
    evaluate_mirrors,
};
use holler_validate::types::{DetectorStats, ValidationStatus};
use serde::Serialize;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

const REFERENCE: &str = "Keep every detail intact.";

#[derive(Serialize)]
struct TestRegistry {
    adapters: Vec<TestAdapter>,
}

#[derive(Serialize)]
struct TestAdapter {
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
    training_config: Option<TestTrainingConfig>,
    status: String,
    provider_status: String,
    provider_diagnostics: Vec<String>,
    submitted_at: Option<String>,
    updated_at: Option<String>,
}

#[derive(Serialize)]
struct TestTrainingConfig {
    model: String,
    batch_size: TestBatchSize,
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum TestBatchSize {
    Max,
}

#[derive(Serialize)]
struct TestProfiles {
    profiles: BTreeMap<String, TestProfile>,
}

#[derive(Serialize)]
struct TestProfile {
    name: String,
    targets: BTreeMap<String, TestTarget>,
}

#[derive(Serialize)]
struct TestTarget {
    min: f64,
    max: f64,
}

struct Fixture {
    directory: TempDir,
    test_paths: Vec<PathBuf>,
}

impl Fixture {
    fn path(&self) -> &Path {
        self.directory.path()
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write_registry(run: &Path, adapters: Vec<TestAdapter>) {
    let ron = ron::ser::to_string(&TestRegistry { adapters }).unwrap();
    fs::write(run.join("adapters.ron"), ron).unwrap();
}

fn adapter(
    register_name: &str,
    base_model: &str,
    dataset_sha256: &str,
    dataset_manifest_path: &Path,
) -> TestAdapter {
    TestAdapter {
        register_name: register_name.to_string(),
        job_id: format!("job-{register_name}"),
        adapter_model_id: format!("adapter-{register_name}"),
        base_model: base_model.to_string(),
        lora_rank: 8,
        lora_alpha: 16,
        epochs: 1,
        training_file_id: format!("file-{register_name}"),
        validation_file_id: format!("validation-file-{register_name}"),
        dataset_sha256: dataset_sha256.to_string(),
        dataset_manifest_path: dataset_manifest_path.display().to_string(),
        config_sha256: digest(format!("config-{register_name}").as_bytes()),
        provider_api_version: "together-v1-test".to_string(),
        training_config: Some(TestTrainingConfig {
            model: base_model.to_string(),
            batch_size: TestBatchSize::Max,
        }),
        status: "completed".to_string(),
        provider_status: "completed".to_string(),
        provider_diagnostics: Vec::new(),
        submitted_at: None,
        updated_at: None,
    }
}

fn build_fixture(registers: &[(&str, &str, &str)]) -> Fixture {
    let directory = tempfile::tempdir().unwrap();
    let run = directory.path();
    let datasets = run.join("datasets");
    fs::create_dir_all(&datasets).unwrap();

    let mut global_registers = Vec::new();
    let mut global_files = Vec::new();
    let mut test_paths = Vec::new();
    let mut adapters = Vec::new();
    let mut profiles = BTreeMap::new();

    for (id, name, base_model) in registers {
        let register_dir = datasets.join(id);
        fs::create_dir_all(&register_dir).unwrap();
        let pair_id = format!("{id}-test-1");
        let test_relative = format!("{id}/test.jsonl");
        let test_path = datasets.join(&test_relative);
        let row = serde_json::json!({
            "messages": [
                {"role": "system", "content": "Preserve meaning and register."},
                {"role": "user", "content": format!("Rewrite held-out paragraph {pair_id}.")},
                {"role": "assistant", "content": REFERENCE}
            ]
        });
        let test_bytes = format!("{}\n", serde_json::to_string(&row).unwrap()).into_bytes();
        fs::write(&test_path, &test_bytes).unwrap();
        let test_sha = digest(&test_bytes);

        let sidecar_relative = format!("{id}/manifest.json");
        let sidecar_path = datasets.join(&sidecar_relative);
        let sidecar = serde_json::json!({
            "schema_version": 1,
            "compiler_contract_version": "mirror-compiler-v1",
            "revision_contract_version": "mirror-revision-v1",
            "register": {"id": id, "name": name},
            "splits": {
                "test": {
                    "path": test_relative,
                    "sha256": test_sha,
                    "count": 1,
                    "pair_ids": [pair_id],
                    "target_sha256": [digest(REFERENCE.as_bytes())]
                }
            }
        });
        let sidecar_bytes = serde_json::to_vec_pretty(&sidecar).unwrap();
        fs::write(&sidecar_path, &sidecar_bytes).unwrap();
        let sidecar_sha = digest(&sidecar_bytes);

        global_registers.push(serde_json::json!({
            "id": id,
            "name": name,
            "manifest": sidecar_relative,
            "manifest_sha256": sidecar_sha,
            "counts": {"train": 1, "validation": 1, "test": 1}
        }));
        global_files.push(serde_json::json!({
            "path": format!("{id}/manifest.json"),
            "sha256": sidecar_sha
        }));
        global_files.push(serde_json::json!({
            "path": format!("{id}/test.jsonl"),
            "sha256": test_sha
        }));
        test_paths.push(test_path);
        adapters.push(adapter(
            name,
            base_model,
            &sidecar_sha,
            &fs::canonicalize(&sidecar_path).unwrap(),
        ));

        profiles.insert(
            (*name).to_string(),
            TestProfile {
                name: (*name).to_string(),
                targets: BTreeMap::from([
                    (
                        "sentence_count".to_string(),
                        TestTarget { min: 1.0, max: 1.0 },
                    ),
                    ("ttr".to_string(), TestTarget { min: 1.0, max: 1.0 }),
                ]),
            },
        );
    }

    let global = serde_json::json!({
        "schema_version": 1,
        "compiler_contract_version": "mirror-compiler-v1",
        "revision_contract_version": "mirror-revision-v1",
        "registers": global_registers,
        "files": global_files
    });
    fs::write(
        datasets.join("manifest.json"),
        serde_json::to_vec_pretty(&global).unwrap(),
    )
    .unwrap();
    write_registry(run, adapters);

    let profile_dir = run.join("artifacts/clustering");
    fs::create_dir_all(&profile_dir).unwrap();
    fs::write(
        profile_dir.join("register_profiles.ron"),
        ron::ser::to_string(&TestProfiles { profiles }).unwrap(),
    )
    .unwrap();

    Fixture {
        directory,
        test_paths,
    }
}

#[derive(Default)]
struct StableBackend {
    calls: AtomicUsize,
    prompts: Mutex<Vec<Vec<ChatMessage>>>,
}

#[async_trait]
impl InferenceBackend for StableBackend {
    async fn generate(
        &self,
        request: &InferenceRequest,
    ) -> Result<InferenceOutput, MirrorValidationError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.prompts.lock().unwrap().push(request.messages.clone());
        let text = if request.model.starts_with("adapter-") {
            REFERENCE
        } else {
            "Keep detail intact."
        };
        Ok(InferenceOutput {
            text: text.to_string(),
            finish_reason: Some("stop".to_string()),
        })
    }
}

struct IncompleteBackend;

#[async_trait]
impl InferenceBackend for IncompleteBackend {
    async fn generate(
        &self,
        request: &InferenceRequest,
    ) -> Result<InferenceOutput, MirrorValidationError> {
        Ok(InferenceOutput {
            text: if request.model.starts_with("adapter-") {
                String::new()
            } else {
                REFERENCE.to_string()
            },
            finish_reason: Some("stop".to_string()),
        })
    }
}

struct RegressingBackend;

#[async_trait]
impl InferenceBackend for RegressingBackend {
    async fn generate(
        &self,
        request: &InferenceRequest,
    ) -> Result<InferenceOutput, MirrorValidationError> {
        Ok(InferenceOutput {
            text: if request.model.starts_with("adapter-") {
                "Entirely unrelated output."
            } else {
                REFERENCE
            }
            .to_string(),
            finish_reason: Some("stop".to_string()),
        })
    }
}

struct MutatingBackend {
    calls: AtomicUsize,
    test_path: PathBuf,
}

#[async_trait]
impl InferenceBackend for MutatingBackend {
    async fn generate(
        &self,
        _request: &InferenceRequest,
    ) -> Result<InferenceOutput, MirrorValidationError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            fs::write(&self.test_path, b"changed during evaluation\n").unwrap();
        }
        Ok(InferenceOutput {
            text: REFERENCE.to_string(),
            finish_reason: Some("stop".to_string()),
        })
    }
}

struct HighDetector;

#[async_trait]
impl DetectorBackend for HighDetector {
    async fn diagnose(
        &self,
        texts: &[DiagnosticText],
    ) -> Result<BTreeMap<String, DetectorStats>, MirrorValidationError> {
        Ok(BTreeMap::from([(
            "diagnostic-spy".to_string(),
            DetectorStats {
                mean_score: 1.0,
                max_score: 1.0,
                ai_detection_rate: 1.0,
                total_checked: texts.len() as u32,
            },
        )]))
    }
}

#[tokio::test]
async fn missing_adapter_fails_before_inference_and_writes_no_report() {
    let fixture = build_fixture(&[("register-a", "Register A", "base-model")]);
    write_registry(fixture.path(), Vec::new());
    let backend = StableBackend::default();

    let error = evaluate_mirrors(
        fixture.path(),
        &backend,
        None,
        &MirrorValidationConfig::default(),
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("missing completed"));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 0);
    assert!(!fixture.path().join("validation/report.json").exists());
}

#[tokio::test]
async fn stale_test_hash_fails_before_inference_and_writes_no_report() {
    let fixture = build_fixture(&[("register-a", "Register A", "base-model")]);
    fs::write(&fixture.test_paths[0], b"tampered\n").unwrap();
    let backend = StableBackend::default();

    let error = evaluate_mirrors(
        fixture.path(),
        &backend,
        None,
        &MirrorValidationConfig::default(),
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("dataset file hash is stale"));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 0);
    assert!(!fixture.path().join("validation/report.json").exists());
}

#[tokio::test]
async fn mismatched_base_models_fail_before_inference() {
    let fixture = build_fixture(&[
        ("register-a", "Register A", "base-one"),
        ("register-b", "Register B", "base-two"),
    ]);
    let backend = StableBackend::default();

    let error = evaluate_mirrors(
        fixture.path(),
        &backend,
        None,
        &MirrorValidationConfig::default(),
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("mismatched base model"));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 0);
    assert!(!fixture.path().join("validation/report.json").exists());
}

#[tokio::test]
async fn incomplete_outputs_fail_without_a_terminal_report() {
    let fixture = build_fixture(&[("register-a", "Register A", "base-model")]);

    let error = evaluate_mirrors(
        fixture.path(),
        &IncompleteBackend,
        None,
        &MirrorValidationConfig::default(),
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("empty completion"));
    assert!(!fixture.path().join("validation/report.json").exists());
}

#[tokio::test]
async fn frozen_input_change_stops_before_the_paired_paid_request() {
    let fixture = build_fixture(&[("register-a", "Register A", "base-model")]);
    let backend = MutatingBackend {
        calls: AtomicUsize::new(0),
        test_path: fixture.test_paths[0].clone(),
    };

    let error = evaluate_mirrors(
        fixture.path(),
        &backend,
        None,
        &MirrorValidationConfig::default(),
    )
    .await
    .unwrap_err();

    assert!(error.to_string().contains("changed during validation"));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
    assert!(!fixture.path().join("validation/report.json").exists());
}

#[tokio::test]
async fn completed_regression_writes_a_terminal_non_exportable_status() {
    let fixture = build_fixture(&[("register-a", "Register A", "base-model")]);
    let config = MirrorValidationConfig {
        sample_cap: 1,
        ..Default::default()
    };

    let report = evaluate_mirrors(fixture.path(), &RegressingBackend, None, &config)
        .await
        .unwrap();

    assert_eq!(report.status, ValidationStatus::Failed);
    assert!(report.terminal);
    assert!(!report.status.is_passed());
    assert!(!report.registers[0].gates.passed);
    assert!(fixture.path().join("validation/report.json").is_file());
}

#[tokio::test]
async fn successful_report_is_deterministic_blind_and_detector_non_gating() {
    let fixture = build_fixture(&[("register-a", "Register A", "base-model")]);
    let backend = StableBackend::default();
    let config = MirrorValidationConfig {
        sample_cap: 1,
        ..Default::default()
    };

    let first = evaluate_mirrors(fixture.path(), &backend, Some(&HighDetector), &config)
        .await
        .unwrap();
    let first_bytes = fs::read(fixture.path().join("validation/report.json")).unwrap();
    let second = evaluate_mirrors(fixture.path(), &backend, Some(&HighDetector), &config)
        .await
        .unwrap();
    let second_bytes = fs::read(fixture.path().join("validation/report.json")).unwrap();

    assert_eq!(first, second);
    assert_eq!(first_bytes, second_bytes);
    assert_eq!(first.status, ValidationStatus::Passed);
    assert!(first.terminal);
    assert_eq!(first.metric_contract, METRIC_CONTRACT);
    assert_eq!(first.samples_evaluated, 1);
    assert_eq!(first.registers[0].samples_evaluated, 1);
    assert!(first.registers[0].adapter.register_style_distance.is_some());
    assert!(first.detector_diagnostics.diagnostic_only);
    assert_eq!(first.detector_diagnostics.status, "complete");
    assert_eq!(
        first.detector_diagnostics.detectors["diagnostic-spy"].ai_detection_rate,
        1.0
    );
    assert_eq!(first.blind_samples.len(), 1);
    assert_eq!(
        first.blind_samples[0].assignment_commitment_sha256.len(),
        64
    );
    let blind_json = serde_json::to_value(&first.blind_samples[0]).unwrap();
    assert!(blind_json.get("assignment").is_none());

    let prompts = backend.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 4);
    assert!(prompts.iter().all(|messages| {
        messages.len() == 2
            && messages[0].role == "system"
            && messages[1].role == "user"
            && messages.iter().all(|message| message.role != "assistant")
    }));
}

#[test]
fn cli_requires_explicit_live_authorization_before_credentials() {
    let output = Command::new(env!("CARGO_BIN_EXE_holler-validate"))
        .args(["mirrors", "--run", "/path/that/does/not/exist"])
        .env_remove("TOGETHER_API_KEY")
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("explicit --live authorization"));
    assert!(!stderr.contains("TOGETHER_API_KEY"));
}
