use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use holler_lora::client::{LoraClient, LoraError};
use holler_lora::digest::sha256_bytes;
use holler_lora::store::{AdapterRegistry, TrainedAdapter};
use holler_lora::types::{PROVIDER_API_VERSION, TrainingConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

#[derive(Debug)]
struct ObservedRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

struct MockResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl MockResponse {
    fn json(status: u16, body: impl Into<String>) -> Self {
        Self {
            status,
            headers: vec![("Content-Type".to_string(), "application/json".to_string())],
            body: body.into(),
        }
    }

    fn redirect(location: String, file_id: &str) -> Self {
        Self {
            status: 302,
            headers: vec![
                ("Location".to_string(), location),
                ("X-Together-File-Id".to_string(), file_id.to_string()),
            ],
            body: String::new(),
        }
    }
}

struct MockServer {
    base_url: String,
    requests: Arc<Mutex<Vec<ObservedRequest>>>,
    task: JoinHandle<()>,
}

impl MockServer {
    async fn start(build: impl FnOnce(&str) -> Vec<MockResponse>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let responses = build(&base_url);
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&requests);
        let task = tokio::spawn(async move {
            for response in responses {
                let (mut stream, _) = listener.accept().await.unwrap();
                let request = read_request(&mut stream).await;
                captured.lock().await.push(request);
                write_response(&mut stream, response).await;
            }
        });
        Self {
            base_url,
            requests,
            task,
        }
    }

    async fn finish(self) -> Vec<ObservedRequest> {
        self.task.await.unwrap();
        let mut requests = self.requests.lock().await;
        std::mem::take(&mut *requests)
    }
}

async fn read_request(stream: &mut TcpStream) -> ObservedRequest {
    let mut bytes = Vec::new();
    let header_end = loop {
        let mut buffer = [0_u8; 4096];
        let count = stream.read(&mut buffer).await.unwrap();
        assert!(count > 0, "client closed before sending request headers");
        bytes.extend_from_slice(&buffer[..count]);
        if let Some(index) = find_bytes(&bytes, b"\r\n\r\n") {
            break index + 4;
        }
    };
    let headers_text = String::from_utf8(bytes[..header_end].to_vec()).unwrap();
    let mut lines = headers_text.split("\r\n");
    let mut request_line = lines.next().unwrap().split_whitespace();
    let method = request_line.next().unwrap().to_string();
    let path = request_line.next().unwrap().to_string();
    let mut headers = BTreeMap::new();
    for line in lines.filter(|line| !line.is_empty()) {
        let (name, value) = line.split_once(':').unwrap();
        headers.insert(name.to_ascii_lowercase(), value.trim().to_string());
    }
    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    while bytes.len() < header_end + content_length {
        let mut buffer = [0_u8; 4096];
        let count = stream.read(&mut buffer).await.unwrap();
        assert!(count > 0, "client closed before sending request body");
        bytes.extend_from_slice(&buffer[..count]);
    }
    ObservedRequest {
        method,
        path,
        headers,
        body: bytes[header_end..header_end + content_length].to_vec(),
    }
}

async fn write_response(stream: &mut TcpStream, response: MockResponse) {
    let reason = match response.status {
        200 => "OK",
        302 => "Found",
        401 => "Unauthorized",
        409 => "Conflict",
        _ => "Mock",
    };
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        response.status,
        reason,
        response.body.len()
    );
    for (name, value) in response.headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(response.body.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn temp_dataset() -> (PathBuf, Vec<u8>, Vec<u8>) {
    let suffix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("holler-lora-provider-{suffix}"));
    fs::create_dir_all(&root).unwrap();
    let training = b"{\"messages\":[{\"role\":\"assistant\",\"content\":\"train\"}]}\n".to_vec();
    let validation =
        b"{\"messages\":[{\"role\":\"assistant\",\"content\":\"validate\"}]}\n".to_vec();
    fs::write(root.join("train.jsonl"), &training).unwrap();
    fs::write(root.join("validation.jsonl"), &validation).unwrap();
    (root, training, validation)
}

fn file_metadata(id: &str, filename: &str, status: &str) -> String {
    serde_json::json!({
        "id": id,
        "bytes": 64,
        "filename": filename,
        "Processed": status == "COMPLETED",
        "processing_status": status
    })
    .to_string()
}

#[tokio::test]
async fn upload_poll_and_submit_match_the_current_provider_contract() {
    let server = MockServer::start(|base| {
        vec![
            MockResponse::redirect(format!("{base}/signed/train"), "file-train"),
            MockResponse::json(200, "{}"),
            MockResponse::json(200, file_metadata("file-train", "train.jsonl", "PENDING")),
            MockResponse::json(200, file_metadata("file-train", "train.jsonl", "RUNNING")),
            MockResponse::json(200, file_metadata("file-train", "train.jsonl", "COMPLETED")),
            MockResponse::redirect(format!("{base}/signed/validation"), "file-validation"),
            MockResponse::json(200, "{}"),
            MockResponse::json(
                200,
                file_metadata("file-validation", "validation.jsonl", "PENDING"),
            ),
            MockResponse::json(
                200,
                file_metadata("file-validation", "validation.jsonl", "RUNNING"),
            ),
            MockResponse::json(
                200,
                file_metadata("file-validation", "validation.jsonl", "COMPLETED"),
            ),
            MockResponse::json(
                200,
                r#"{"id":"ft-1","model":"Qwen/Qwen3.5-27B","status":"pending"}"#,
            ),
        ]
    })
    .await;
    let (root, training, validation) = temp_dataset();
    let client = LoraClient::new("test-key".to_string()).with_base_url(&server.base_url);

    let training_upload = client
        .upload_file(&root.join("train.jsonl"), &sha256_bytes(&training))
        .await
        .unwrap();
    client
        .poll_file_until_ready(&training_upload.id, Duration::ZERO, 2)
        .await
        .unwrap();
    let validation_upload = client
        .upload_file(&root.join("validation.jsonl"), &sha256_bytes(&validation))
        .await
        .unwrap();
    client
        .poll_file_until_ready(&validation_upload.id, Duration::ZERO, 2)
        .await
        .unwrap();
    let config = TrainingConfig::recommended("formal");
    let job = client
        .create_fine_tune(&config.request(&training_upload.id, &validation_upload.id))
        .await
        .unwrap();
    assert_eq!(job.id, "ft-1");

    let requests = server.finish().await;
    assert_eq!(requests.len(), 11);
    assert_eq!(
        (&requests[0].method, &requests[0].path),
        (&"POST".to_string(), &"/v1/files".to_string())
    );
    assert_eq!(requests[0].headers["authorization"], "Bearer test-key");
    let upload_form = String::from_utf8_lossy(&requests[0].body);
    assert!(upload_form.contains("name=\"checksum\""));
    assert!(upload_form.contains(&sha256_bytes(&training)));
    assert_eq!(requests[1].method, "PUT");
    assert_eq!(requests[1].path, "/signed/train");
    assert!(!requests[1].headers.contains_key("authorization"));
    assert_eq!(requests[1].body, training);
    assert_eq!(requests[2].path, "/v1/files/file-train/preprocess");
    assert_eq!(requests[3].path, "/v1/files/file-train");
    assert_eq!(requests[8].path, "/v1/files/file-validation");

    let submission: serde_json::Value = serde_json::from_slice(&requests[10].body).unwrap();
    assert_eq!(submission["training_file"], "file-train");
    assert_eq!(submission["validation_file"], "file-validation");
    assert_eq!(submission["model"], "Qwen/Qwen3.5-27B");
    assert_eq!(submission["n_evals"], 3);
    assert_eq!(submission["random_seed"], 42);
    assert_eq!(submission["training_method"]["method"], "sft");
    assert_eq!(submission["training_method"]["train_on_inputs"], false);
    assert!(submission.get("train_on_inputs").is_none());
    assert_eq!(submission["training_type"]["type"], "Lora");
    assert_eq!(submission["training_type"]["lora_r"], 32);
    assert_eq!(submission["training_type"]["lora_alpha"], 64);
    assert_eq!(submission["training_type"]["lora_dropout"], 0.0);
    assert_eq!(
        submission["training_type"]["lora_trainable_modules"],
        "all-linear"
    );
    assert_eq!(submission["learning_rate"], 2e-4);
    assert_eq!(submission["n_epochs"], 3);
    assert_eq!(submission["max_seq_length"], 32_768);
    assert_eq!(submission["batch_size"], "max");
    assert_eq!(submission["gradient_accumulation_steps"], 1);
    let _ = fs::remove_dir_all(root);
}

#[tokio::test]
async fn preprocessing_failure_is_terminal_and_redacts_provider_diagnostic() {
    let server = MockServer::start(|_| {
        vec![MockResponse::json(
            200,
            r#"{"id":"file-bad","bytes":1,"filename":"bad.jsonl","Processed":false,"processing_status":"INVALID_FORMAT","validation_report":{"valid":false,"error":"Bearer secret-key rejected","error_type":"INVALID_FORMAT"}}"#,
        )]
    })
    .await;
    let client = LoraClient::new("secret-key".to_string()).with_base_url(&server.base_url);
    let error = client
        .poll_file_until_ready("file-bad", Duration::ZERO, 3)
        .await
        .unwrap_err()
        .to_string();
    assert!(!error.contains("secret-key"));
    assert!(error.contains("[REDACTED]"));
    assert!(error.contains("INVALID_FORMAT"));
    assert_eq!(server.finish().await.len(), 1);
}

#[tokio::test]
async fn preprocessing_poll_has_a_bounded_timeout() {
    let server = MockServer::start(|_| {
        vec![
            MockResponse::json(200, file_metadata("file-slow", "slow.jsonl", "RUNNING")),
            MockResponse::json(200, file_metadata("file-slow", "slow.jsonl", "RUNNING")),
        ]
    })
    .await;
    let client = LoraClient::new("test-key".to_string()).with_base_url(&server.base_url);
    let error = client
        .poll_file_until_ready("file-slow", Duration::ZERO, 2)
        .await
        .unwrap_err();
    assert!(matches!(error, LoraError::Timeout(_)));
    assert_eq!(server.finish().await.len(), 2);
}

#[tokio::test]
async fn authentication_errors_do_not_expose_the_api_key() {
    let server = MockServer::start(|_| {
        vec![MockResponse::json(
            401,
            r#"{"error":{"message":"token secret-key is invalid"}}"#,
        )]
    })
    .await;
    let client = LoraClient::new("secret-key".to_string()).with_base_url(&server.base_url);
    let config = TrainingConfig::recommended("formal");
    let error = client
        .create_fine_tune(&config.request("file-train", "file-validation"))
        .await
        .unwrap_err()
        .to_string();
    assert!(!error.contains("secret-key"));
    assert!(error.contains("[REDACTED]"));
    server.finish().await;
}

#[test]
fn duplicate_submission_key_is_refused_unless_the_caller_forces_resubmit() {
    let config = TrainingConfig::recommended("formal");
    let config_sha256 = config.sha256().unwrap();
    let mut registry = AdapterRegistry::default();
    registry.add(TrainedAdapter {
        register_name: "formal".to_string(),
        job_id: "ft-existing".to_string(),
        adapter_model_id: String::new(),
        base_model: config.model.clone(),
        lora_rank: 32,
        lora_alpha: 64,
        epochs: 3,
        training_file_id: "file-train".to_string(),
        validation_file_id: "file-validation".to_string(),
        dataset_sha256: "dataset-hash".to_string(),
        dataset_manifest_path: "datasets/formal/manifest.json".to_string(),
        config_sha256: config_sha256.clone(),
        provider_api_version: PROVIDER_API_VERSION.to_string(),
        training_config: Some(config),
        status: "submitted".to_string(),
        provider_status: "queued".to_string(),
        provider_diagnostics: Vec::new(),
        submitted_at: None,
        updated_at: None,
    });
    let duplicate = registry.find_submission("dataset-hash", &config_sha256);
    assert_eq!(duplicate.unwrap().job_id, "ft-existing");
    assert!(
        registry
            .ensure_submission_allowed("dataset-hash", &config_sha256, false)
            .is_err()
    );
    assert!(
        registry
            .ensure_submission_allowed("dataset-hash", &config_sha256, true)
            .is_ok()
    );
    assert!(
        registry
            .find_submission("changed-data", &config_sha256)
            .is_none()
    );
}

#[test]
fn partial_resume_skips_completed_prefix_and_submits_only_missing_registers() {
    let first_config = TrainingConfig::recommended("alpha");
    let first_hash = first_config.sha256().unwrap();
    let second_config = TrainingConfig::recommended("zeta");
    let second_hash = second_config.sha256().unwrap();
    let mut registry = AdapterRegistry::default();
    let make_adapter =
        |register: &str, job: &str, dataset: &str, config_hash: &str, config: TrainingConfig| {
            TrainedAdapter {
                register_name: register.to_string(),
                job_id: job.to_string(),
                adapter_model_id: String::new(),
                base_model: config.model.clone(),
                lora_rank: 32,
                lora_alpha: 64,
                epochs: 3,
                training_file_id: format!("file-{register}-train"),
                validation_file_id: format!("file-{register}-validation"),
                dataset_sha256: dataset.to_string(),
                dataset_manifest_path: format!("datasets/{register}/manifest.json"),
                config_sha256: config_hash.to_string(),
                provider_api_version: PROVIDER_API_VERSION.to_string(),
                training_config: Some(config),
                status: "submitted".to_string(),
                provider_status: "queued".to_string(),
                provider_diagnostics: Vec::new(),
                submitted_at: None,
                updated_at: None,
            }
        };
    registry.add(make_adapter(
        "alpha",
        "ft-alpha",
        "dataset-alpha",
        &first_hash,
        first_config,
    ));

    let first = registry
        .submission_decision("dataset-alpha", &first_hash, true, false)
        .unwrap();
    let second = registry
        .submission_decision("dataset-zeta", &second_hash, true, false)
        .unwrap();
    assert!(matches!(
        first,
        holler_lora::store::SubmissionDecision::SkipExact { .. }
    ));
    assert_eq!(second, holler_lora::store::SubmissionDecision::Submit);

    registry.add(make_adapter(
        "zeta",
        "ft-zeta",
        "dataset-zeta",
        &second_hash,
        second_config,
    ));
    assert!(matches!(
        registry
            .submission_decision("dataset-zeta", &second_hash, true, false)
            .unwrap(),
        holler_lora::store::SubmissionDecision::SkipExact { .. }
    ));
}

#[test]
fn global_train_manifest_is_a_network_free_preview_without_submit() {
    let suffix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("holler-lora-dry-run-{suffix}"));
    let datasets = root.join("datasets");
    let register = datasets.join("formal");
    fs::create_dir_all(&register).unwrap();
    let train = b"{\"messages\":[]}\n";
    let validation = b"{\"messages\":[{\"role\":\"assistant\",\"content\":\"v\"}]}\n";
    let test = b"\n";
    fs::write(register.join("train.jsonl"), train).unwrap();
    fs::write(register.join("validation.jsonl"), validation).unwrap();
    fs::write(register.join("test.jsonl"), test).unwrap();
    let manifest = serde_json::json!({
        "schema_version": 1,
        "compiler_contract_version": "mirror-compiler-v1",
        "revision_contract_version": "revision-envelope-v1",
        "register": {"id": "formal", "name": "Formal"},
        "splits": {
            "train": {"path": "formal/train.jsonl", "sha256": sha256_bytes(train), "count": 1},
            "validation": {"path": "formal/validation.jsonl", "sha256": sha256_bytes(validation), "count": 1},
            "test": {"path": "formal/test.jsonl", "sha256": sha256_bytes(test), "count": 0}
        }
    });
    let manifest_path = register.join("manifest.json");
    let sidecar_bytes = serde_json::to_vec(&manifest).unwrap();
    fs::write(&manifest_path, &sidecar_bytes).unwrap();
    let global = serde_json::json!({
        "schema_version": 1,
        "compiler_contract_version": "mirror-compiler-v1",
        "revision_contract_version": "revision-envelope-v1",
        "registers": [{
            "id": "formal",
            "name": "Formal",
            "manifest": "formal/manifest.json",
            "manifest_sha256": sha256_bytes(&sidecar_bytes),
            "counts": {"train": 1, "validation": 1, "test": 0}
        }],
        "files": [
            {"path": "formal/train.jsonl", "sha256": sha256_bytes(train), "count": 1},
            {"path": "formal/validation.jsonl", "sha256": sha256_bytes(validation), "count": 1},
            {"path": "formal/test.jsonl", "sha256": sha256_bytes(test), "count": 0},
            {"path": "formal/manifest.json", "sha256": sha256_bytes(&sidecar_bytes)}
        ],
        "counts": {"registers": 1, "accepted_pairs": 2}
    });
    let global_path = datasets.join("manifest.json");
    fs::write(&global_path, serde_json::to_vec(&global).unwrap()).unwrap();
    let registry = root.join("adapters.ron");

    let output = Command::new(env!("CARGO_BIN_EXE_holler-lora"))
        .env_remove("TOGETHER_API_KEY")
        .args([
            "train-manifest",
            "--manifest",
            global_path.to_str().unwrap(),
            "--registry",
            registry.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("Dry run only"));
    assert!(!registry.exists());
    let _ = fs::remove_dir_all(root);
}
