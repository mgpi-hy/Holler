use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use holler_lora::digest::{sha256_bytes, sha256_file};
use holler_lora::runtime_export::{export_runtime_bundle, verify_runtime_bundle};
use holler_lora::store::{AdapterRegistry, TrainedAdapter};
use holler_lora::types::{PROVIDER_API_VERSION, TrainingConfig};

const BASE_MODEL: &str = "Qwen/Qwen3.5-27B";

struct Fixture {
    root: PathBuf,
    run: PathBuf,
}

impl Fixture {
    fn create(label: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "holler-runtime-export-{}-{label}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let run = root.join("run");
        fs::create_dir_all(run.join("artifacts/clustering")).unwrap();
        fs::create_dir_all(run.join("artifacts/pacing")).unwrap();
        fs::create_dir_all(run.join("artifacts/beats")).unwrap();
        fs::create_dir_all(run.join("datasets/reg-spare")).unwrap();
        fs::create_dir_all(run.join("validation")).unwrap();

        write(
            &run.join("artifacts/clustering/registers.json"),
            br#"{
  "schema_version": 1,
  "registers": [{
    "id": "reg-spare",
    "name": "spare",
    "description": "short declarative sentences",
    "base_model": "Qwen/Qwen3.5-27B",
    "lora_rank": 32,
    "lora_alpha": 64,
    "epochs": 3,
    "learning_rate": 0.0002,
    "paragraph_ids": ["p-train", "p-test"],
    "fit_paragraph_ids": ["p-train"]
  }]
}
"#,
        );
        write(
            &run.join("artifacts/clustering/register_profiles.ron"),
            br#"RegisterProfiles(
    profiles: {
        "spare": RegisterProfile(
            name: "spare",
            targets: {
                "sentence_length_mean": FeatureTarget(min: 4.0, max: 8.0),
            },
        ),
    },
)
"#,
        );

        let pacing = run
            .join("artifacts/pacing")
            .join("pacing_profile_cluster_0.json");
        write(
            &pacing,
            br#"{"schema_version":1,"source_cluster":"pacing_cluster:0","targets":[{"normalized_position":0.0,"sentence_length":8.0,"vocabulary_richness":0.6,"syntactic_complexity":1.0},{"normalized_position":1.0,"sentence_length":6.0,"vocabulary_richness":0.7,"syntactic_complexity":0.8}]}
"#,
        );
        let pacing_manifest = serde_json::json!({
            "schema_version": 1,
            "artifact": "hoot.pacing",
            "outputs": [{
                "path": "pacing_profile_cluster_0.json",
                "sha256": sha256_file(&pacing).unwrap()
            }],
            "runtime_profiles": [{
                "cluster": "0",
                "source_cluster": "pacing_cluster:0",
                "path": "pacing_profile_cluster_0.json"
            }]
        });
        write_json(
            &run.join("artifacts/pacing/manifest.json"),
            &pacing_manifest,
        );

        let beat = run.join("artifacts/beats").join("beat_template_being.json");
        write(
            &beat,
            br#"{"schema_version":1,"source_cluster":"desire_type:Being","desire_type":"Being","beats":[{"beat_type":"Recognition","normalized_position":0.25,"description":"the truth becomes visible","layer":"Surface"}]}
"#,
        );
        let beat_manifest = serde_json::json!({
            "schema_version": 1,
            "artifact": "hoot.beat_templates",
            "outputs": [{
                "path": "beat_template_being.json",
                "sha256": sha256_file(&beat).unwrap()
            }],
            "runtime_templates": ["beat_template_being.json"]
        });
        write_json(&run.join("artifacts/beats/manifest.json"), &beat_manifest);

        write(
            &run.join("datasets/manifest.json"),
            br#"{"schema_version":1}
"#,
        );
        write(
            &run.join("datasets/reg-spare/manifest.json"),
            br#"{"schema_version":1,"register":"reg-spare"}
"#,
        );
        write(
            &run.join("datasets/reg-spare/test.jsonl"),
            br#"{"messages":[]}
"#,
        );

        let fixture = Self { root, run };
        fixture.save_registry(Some(BASE_MODEL));
        fixture.save_report("passed", true);
        fixture
    }

    fn output(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    fn save_registry(&self, base_model: Option<&str>) {
        let mut config = TrainingConfig::recommended("reg-spare");
        config.model = base_model.unwrap_or(BASE_MODEL).to_string();
        let config_sha256 = config.sha256().unwrap();
        let registry = if let Some(base_model) = base_model {
            AdapterRegistry {
                adapters: vec![TrainedAdapter {
                    register_name: "reg-spare".to_string(),
                    job_id: "ft-spare".to_string(),
                    adapter_model_id: "adapter-spare-v1".to_string(),
                    base_model: base_model.to_string(),
                    lora_rank: 32,
                    lora_alpha: 64,
                    epochs: 3,
                    training_file_id: "file-train".to_string(),
                    validation_file_id: "file-validation".to_string(),
                    dataset_sha256: sha256_bytes(b"per-register-sidecar"),
                    dataset_manifest_path: "datasets/reg-spare/manifest.json".to_string(),
                    config_sha256,
                    provider_api_version: PROVIDER_API_VERSION.to_string(),
                    training_config: Some(config),
                    status: "completed".to_string(),
                    provider_status: "completed".to_string(),
                    provider_diagnostics: Vec::new(),
                    submitted_at: Some("2026-08-17T12:00:00Z".to_string()),
                    updated_at: Some("2026-08-17T13:00:00Z".to_string()),
                }],
            }
        } else {
            AdapterRegistry::default()
        };
        registry.save(&self.run.join("adapters.ron")).unwrap();
    }

    fn save_report(&self, status: &str, terminal: bool) {
        let dataset = self.run.join("datasets/manifest.json");
        let registry = self.run.join("adapters.ron");
        let sidecar = self.run.join("datasets/reg-spare/manifest.json");
        let test = self.run.join("datasets/reg-spare/test.jsonl");
        write_json(
            &self.run.join("validation/report.json"),
            &serde_json::json!({
                "schema_version": 1,
                "contract_version": "mirror-validation-v1",
                "status": status,
                "terminal": terminal,
                "dataset_manifest": {
                    "path": "datasets/manifest.json",
                    "sha256": sha256_file(&dataset).unwrap()
                },
                "adapter_registry": {
                    "path": "adapters.ron",
                    "sha256": sha256_file(&registry).unwrap()
                },
                "frozen_test_artifacts": [
                    {
                        "path": "datasets/reg-spare/manifest.json",
                        "sha256": sha256_file(&sidecar).unwrap()
                    },
                    {
                        "path": "datasets/reg-spare/test.jsonl",
                        "sha256": sha256_file(&test).unwrap()
                    }
                ],
                "base_model": BASE_MODEL,
                "samples_evaluated": 1,
                "registers": [{
                    "register_id": "reg-spare",
                    "register_name": "spare",
                    "adapter_model_id": "adapter-spare-v1",
                    "samples_evaluated": 1,
                    "gates": {"passed": true}
                }]
            }),
        );
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn exports_byte_identical_runtime_bundles_and_real_types_load() {
    let fixture = Fixture::create("deterministic");
    let first = fixture.output("bundle-a");
    let second = fixture.output("bundle-b");

    let manifest = export_runtime_bundle(&fixture.run, &first).unwrap();
    export_runtime_bundle(&fixture.run, &second).unwrap();
    assert_eq!(manifest.registers[0].name, "spare");
    assert_eq!(manifest.base_model, BASE_MODEL);

    for name in [
        "registers.ron",
        "register_profiles.ron",
        "pacing_profiles.ron",
        "beat_templates.ron",
        "adapters.ron",
        "bundle-manifest.json",
    ] {
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(second.join(name)).unwrap(),
            "{name} was not deterministic"
        );
    }
    verify_runtime_bundle(&first).unwrap();
}

#[test]
fn rejects_stage_artifact_corruption_before_publishing() {
    let fixture = Fixture::create("corrupt-source");
    write(
        &fixture
            .run
            .join("artifacts/pacing/pacing_profile_cluster_0.json"),
        b"{}\n",
    );
    let output = fixture.output("bundle");
    let error = export_runtime_bundle(&fixture.run, &output).unwrap_err();
    assert!(error.to_string().contains("stage output hash mismatch"));
    assert!(!output.join("bundle-manifest.json").exists());
}

#[test]
fn rejects_missing_completed_adapter_even_with_a_fresh_report_hash() {
    let fixture = Fixture::create("missing-adapter");
    fixture.save_registry(None);
    fixture.save_report("passed", true);
    let error = export_runtime_bundle(&fixture.run, &fixture.output("bundle")).unwrap_err();
    assert!(error.to_string().contains("exactly one completed adapter"));
}

#[test]
fn rejects_base_model_drift_between_discovery_validation_and_adapter() {
    let fixture = Fixture::create("base-model-drift");
    fixture.save_registry(Some("Qwen/Other-Model"));
    fixture.save_report("passed", true);
    let error = export_runtime_bundle(&fixture.run, &fixture.output("bundle")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("metadata/configuration mismatch")
    );
}

#[test]
fn rejects_incomplete_or_failed_validation() {
    let fixture = Fixture::create("failed-validation");
    fixture.save_report("failed", true);
    let error = export_runtime_bundle(&fixture.run, &fixture.output("bundle")).unwrap_err();
    assert!(error.to_string().contains("not a passed terminal"));
}

#[test]
fn rejects_malformed_runtime_profile_ron() {
    let fixture = Fixture::create("malformed-ron");
    write(
        &fixture
            .run
            .join("artifacts/clustering/register_profiles.ron"),
        b"this is not RON\n",
    );
    let error = export_runtime_bundle(&fixture.run, &fixture.output("bundle")).unwrap_err();
    assert!(error.to_string().contains("runtime export RON error"));
}

#[test]
fn verifier_detects_bundle_hash_mismatch_after_export() {
    let fixture = Fixture::create("bundle-corruption");
    let output = fixture.output("bundle");
    export_runtime_bundle(&fixture.run, &output).unwrap();
    write(
        &output.join("registers.ron"),
        b"RegisterMap(registers: {})\n",
    );

    let error = verify_runtime_bundle(&output).unwrap_err();
    assert!(error.to_string().contains("runtime bundle hash mismatch"));
}

#[test]
fn cli_refuses_runtime_export_without_an_explicit_destination() {
    let fixture = Fixture::create("explicit-destination");
    let result = Command::new(env!("CARGO_BIN_EXE_holler-lora"))
        .args(["export-runtime", "--run"])
        .arg(&fixture.run)
        .output()
        .unwrap();
    assert!(!result.status.success());
    let stderr = String::from_utf8(result.stderr).unwrap();
    assert!(stderr.contains("--output <OUTPUT>"), "{stderr}");
    assert!(!fixture.run.join("runtime-bundle").exists());
}

fn write(path: &Path, bytes: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

fn write_json(path: &Path, value: &serde_json::Value) {
    let mut bytes = serde_json::to_vec_pretty(value).unwrap();
    bytes.push(b'\n');
    write(path, &bytes);
}
