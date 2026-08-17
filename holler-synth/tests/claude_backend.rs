#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;

use holler_synth::claude::CliRewriteClient;

fn executable_script(directory: &tempfile::TempDir, body: &str) -> std::path::PathBuf {
    let path = directory.path().join("fake-claude");
    fs::write(&path, format!("#!/bin/sh\nset -eu\n{body}\n")).unwrap();
    let mut permissions = fs::metadata(&path).unwrap().permissions();
    permissions.set_mode(0o700);
    fs::set_permissions(&path, permissions).unwrap();
    path
}

#[tokio::test]
async fn cli_backend_is_isolated_structured_and_preserves_usage() {
    let directory = tempfile::tempdir().unwrap();
    let arguments = directory.path().join("arguments.log");
    let body = format!(
        r#"
printf '%s\n' "$@" >> '{}'
prompt=$(cat)
case "$prompt" in
  *"CONTENT REPRESENTATION"*)
    printf '%s' '{{"type":"result","is_error":false,"result":"A neutral draft preserved the event.","session_id":"render-id","total_cost_usd":0.002,"usage":{{"input_tokens":7,"output_tokens":5}}}}'
    ;;
  *)
    printf '%s' '{{"type":"result","is_error":false,"result":"{{\"point_of_view\":\"third\",\"tense\":\"past\",\"facts\":[\"event\"],\"actions\":[],\"entities\":[],\"dialogue\":[],\"numerals\":[],\"sensory_details\":[],\"approximate_word_count\":7}}","session_id":"extract-id","total_cost_usd":0.001,"usage":{{"input_tokens":11,"output_tokens":13}}}}'
    ;;
esac
"#,
        arguments.display()
    );
    let command = executable_script(&directory, &body);
    let client = CliRewriteClient::new()
        .with_command(command.to_str().unwrap())
        .with_model("claude-opus-4-1-20250805");

    let generation = client
        .generate_mirror("The event happened.", None, None)
        .await
        .unwrap();
    assert_eq!(
        generation.input_text,
        "A neutral draft preserved the event."
    );
    assert_eq!(
        generation.request_id.as_deref(),
        Some("extract:extract-id;render:render-id")
    );
    assert_eq!(generation.usage.input_tokens, Some(18));
    assert_eq!(generation.usage.output_tokens, Some(18));
    assert_eq!(generation.usage.cost_microusd, Some(3000));

    let arguments = fs::read_to_string(arguments).unwrap();
    for required in [
        "--no-session-persistence",
        "--max-turns",
        "--tools",
        "--safe-mode",
        "--permission-mode",
        "--json-schema",
    ] {
        assert!(arguments.lines().any(|argument| argument == required));
    }
}

#[tokio::test]
async fn nontransient_cli_failure_is_not_retried() {
    let directory = tempfile::tempdir().unwrap();
    let attempts = directory.path().join("attempts.log");
    let body = format!(
        "printf 'attempt\\n' >> '{}'\ncat >/dev/null\nprintf 'authentication failed' >&2\nexit 1",
        attempts.display()
    );
    let command = executable_script(&directory, &body);
    let client = CliRewriteClient::new().with_command(command.to_str().unwrap());

    let error = client
        .generate_mirror("The event happened.", None, None)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("authentication failed"));
    assert_eq!(fs::read_to_string(attempts).unwrap().lines().count(), 1);
}
