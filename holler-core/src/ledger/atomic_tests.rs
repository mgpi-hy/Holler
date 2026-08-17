#[tokio::test]
async fn concurrent_atomic_writes_use_independent_temp_files() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("state.ron");
    let payloads: Vec<String> = (0..32)
        .map(|index| format!("payload-{index}-{}", "x".repeat(4096)))
        .collect();

    let results = futures::future::join_all(
        payloads
            .iter()
            .map(|payload| super::atomic_write(&target, payload)),
    )
    .await;

    assert!(results.iter().all(Result::is_ok));
    let final_content = std::fs::read_to_string(target).unwrap();
    assert!(payloads.contains(&final_content));
}
