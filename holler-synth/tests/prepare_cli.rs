use std::fs;
use std::process::Command;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use chrono::Utc;
use holler_common::types::{
    CorpusExportRow, CorpusId, CorpusParagraphId, CorpusSource, DiscoveredRegister, IngestFormat,
    RegisterDiscoveryMap, RegisterId, RightsMetadata,
};

fn fixture_run() -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    let artifacts = directory.path().join("artifacts");
    fs::create_dir_all(artifacts.join("clustering")).unwrap();

    let text = "A human target paragraph with enough words for the preparation boundary.";
    let row = CorpusExportRow {
        schema_version: 1,
        corpus_id: CorpusId::from("corpus-fixture"),
        paragraph_id: CorpusParagraphId::from("paragraph-fixture"),
        text: text.to_string(),
        text_sha256: holler_synth::pair_store::sha256_hex(text.as_bytes()),
        author: "Fixture Author".to_string(),
        work: "Fixture Work".to_string(),
        work_id: "work-fixture".to_string(),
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
    };
    let mut value = serde_json::to_value(row).unwrap();
    value["component_id"] = serde_json::json!("component-fixture");
    value["split"] = serde_json::json!("train");
    fs::write(
        artifacts.join("split-manifest.jsonl"),
        format!("{}\n", serde_json::to_string(&value).unwrap()),
    )
    .unwrap();

    let register_map = RegisterDiscoveryMap {
        registers: vec![DiscoveredRegister {
            id: RegisterId::from("register-fixture"),
            name: "fixture".to_string(),
            description: "Fixture register".to_string(),
            base_model: "fixture-model".to_string(),
            lora_rank: 8,
            lora_alpha: 16,
            epochs: 1,
            learning_rate: 0.001,
            paragraph_ids: vec![CorpusParagraphId::from("paragraph-fixture")],
        }],
    };
    fs::write(
        artifacts.join("clustering/registers.json"),
        serde_json::to_vec_pretty(&register_map).unwrap(),
    )
    .unwrap();
    directory
}

#[test]
fn prepare_snapshots_inputs_and_refuses_drift() {
    let run = fixture_run();
    let binary = env!("CARGO_BIN_EXE_holler-synth");
    let first = Command::new(binary)
        .args(["prepare", "--run"])
        .arg(run.path())
        .args(["--backend", "api"])
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(run.path().join("mirrors/run-manifest.json").is_file());
    assert!(run.path().join("mirrors/source-manifest.jsonl").is_file());
    assert!(run.path().join("mirrors/registers.json").is_file());

    fs::write(
        run.path().join("artifacts/split-manifest.jsonl"),
        b"changed source bytes\n",
    )
    .unwrap();
    let drift = Command::new(binary)
        .args(["prepare", "--run"])
        .arg(run.path())
        .args(["--backend", "api"])
        .output()
        .unwrap();
    assert!(!drift.status.success());
    assert!(String::from_utf8_lossy(&drift.stderr).contains("different bytes"));
}

#[cfg(unix)]
#[test]
fn generation_manifest_hashes_complete_pristine_pair_files() {
    let run = fixture_run();
    let fake = run.path().join("fake-claude");
    fs::write(
        &fake,
        r#"#!/bin/sh
set -eu
if [ "${1:-}" = "--version" ]; then
  printf '%s\n' '2.1.233 (fixture)'
  exit 0
fi
prompt=$(cat)
case "$prompt" in
  *"CONTENT REPRESENTATION"*)
    printf '%s' '{"type":"result","is_error":false,"result":"Someone composed a simple passage so the data process could continue reliably.","session_id":"render-fixture","usage":{"input_tokens":5,"output_tokens":11}}'
    ;;
  *)
    printf '%s' '{"type":"result","is_error":false,"result":"{\"point_of_view\":\"third\",\"tense\":\"past\",\"facts\":[\"a passage exists\"],\"actions\":[],\"entities\":[],\"dialogue\":[],\"numerals\":[],\"sensory_details\":[],\"approximate_word_count\":10}","session_id":"extract-fixture","usage":{"input_tokens":7,"output_tokens":13}}'
    ;;
esac
"#,
    )
    .unwrap();
    let mut permissions = fs::metadata(&fake).unwrap().permissions();
    permissions.set_mode(0o700);
    fs::set_permissions(&fake, permissions).unwrap();

    let binary = env!("CARGO_BIN_EXE_holler-synth");
    let prepared = Command::new(binary)
        .args(["prepare", "--run"])
        .arg(run.path())
        .args(["--backend", "cli", "--claude-cmd"])
        .arg(&fake)
        .output()
        .unwrap();
    assert!(
        prepared.status.success(),
        "{}",
        String::from_utf8_lossy(&prepared.stderr)
    );
    let generated = Command::new(binary)
        .args(["generate", "--run"])
        .arg(run.path())
        .args(["--resume", "--claude-cmd"])
        .arg(&fake)
        .output()
        .unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );

    let manifest_path = run.path().join("mirrors/generation-manifest.json");
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(manifest_path).unwrap()).unwrap();
    let entries = manifest["pairs"].as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(manifest["pair_count"], 1);
    let entry = entries[0].as_object().unwrap();
    let pair_path = run.path().join("mirrors").join(
        entry["path"]
            .as_str()
            .expect("pair path must be a manifest string"),
    );
    let actual_pair_sha = holler_synth::pair_store::sha256_hex(&fs::read(pair_path).unwrap());
    assert_eq!(entry["sha256"], actual_pair_sha);
    assert_eq!(
        manifest["generator_contract_sha256"],
        serde_json::from_slice::<serde_json::Value>(
            &fs::read(run.path().join("mirrors/run-manifest.json")).unwrap()
        )
        .unwrap()["generator_contract_sha256"]
    );

    let material = format!(
        "{}\0{}\0{}\n",
        entry["pair_id"].as_str().unwrap(),
        entry["path"].as_str().unwrap(),
        entry["sha256"].as_str().unwrap()
    );
    assert_eq!(
        manifest["pair_set_sha256"],
        holler_synth::pair_store::sha256_hex(material.as_bytes())
    );
}
