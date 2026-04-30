use serde::{Deserialize, Serialize};

/// Response from file upload endpoint (`POST /v1/files`).
#[derive(Debug, Deserialize)]
pub struct FileUploadResponse {
    pub id: String,
    pub bytes: u64,
    pub filename: String,
}

/// Request body for creating a fine-tune job (`POST /v1/fine-tunes`).
#[derive(Debug, Serialize)]
pub struct CreateFineTuneRequest {
    pub training_file: String,
    pub model: String,
    pub n_epochs: u32,
    pub learning_rate: f64,
    pub training_type: TrainingType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,
}

/// LoRA training configuration, nested under `training_type` in the API request.
#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub enum TrainingType {
    /// LoRA fine-tuning with rank, alpha, and dropout parameters.
    Lora {
        lora_r: u32,
        lora_alpha: u32,
        lora_dropout: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        lora_trainable_modules: Option<String>,
    },
}

/// Response from creating or polling a fine-tune job.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FineTuneJob {
    pub id: String,
    pub model: String,
    pub status: String,
    /// Set when status is "completed". The adapter model ID used for inference.
    #[serde(default)]
    pub output_name: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub updated_at: Option<String>,
}

impl FineTuneJob {
    /// True for completed, failed, or cancelled.
    pub fn is_terminal(&self) -> bool {
        let terminal = matches!(self.status.as_str(), "completed" | "failed" | "cancelled");
        if !terminal
            && !matches!(
                self.status.as_str(),
                "pending" | "queued" | "running" | "training"
            )
        {
            tracing::warn!(status = %self.status, "unknown fine-tune job status");
        }
        terminal
    }

    pub fn is_completed(&self) -> bool {
        self.status == "completed"
    }
}

/// List response from `GET /v1/fine-tunes`.
#[derive(Debug, Deserialize)]
pub struct ListFineTunesResponse {
    pub data: Vec<FineTuneJob>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_terminal_completed() {
        let job = FineTuneJob {
            id: "ft-1".into(),
            model: "Qwen/Qwen2.5-7B".into(),
            status: "completed".into(),
            output_name: Some("ft-model-id".into()),
            created_at: None,
            updated_at: None,
        };
        assert!(job.is_terminal());
        assert!(job.is_completed());
    }

    #[test]
    fn test_is_terminal_failed() {
        let job = FineTuneJob {
            id: "ft-2".into(),
            model: "Qwen/Qwen2.5-7B".into(),
            status: "failed".into(),
            output_name: None,
            created_at: None,
            updated_at: None,
        };
        assert!(job.is_terminal());
        assert!(!job.is_completed());
    }

    #[test]
    fn test_is_terminal_cancelled() {
        let job = FineTuneJob {
            id: "ft-3".into(),
            model: "Qwen/Qwen2.5-7B".into(),
            status: "cancelled".into(),
            output_name: None,
            created_at: None,
            updated_at: None,
        };
        assert!(job.is_terminal());
        assert!(!job.is_completed());
    }

    #[test]
    fn test_is_not_terminal_pending() {
        let job = FineTuneJob {
            id: "ft-4".into(),
            model: "Qwen/Qwen2.5-7B".into(),
            status: "pending".into(),
            output_name: None,
            created_at: None,
            updated_at: None,
        };
        assert!(!job.is_terminal());
        assert!(!job.is_completed());
    }

    #[test]
    fn test_is_not_terminal_running() {
        let job = FineTuneJob {
            id: "ft-5".into(),
            model: "Qwen/Qwen2.5-7B".into(),
            status: "running".into(),
            output_name: None,
            created_at: None,
            updated_at: None,
        };
        assert!(!job.is_terminal());
        assert!(!job.is_completed());
    }

    #[test]
    fn test_create_fine_tune_request_serializes() {
        let req = CreateFineTuneRequest {
            training_file: "file-abc".into(),
            model: "Qwen/Qwen2.5-7B".into(),
            n_epochs: 3,
            learning_rate: 1e-4,
            training_type: TrainingType::Lora {
                lora_r: 32,
                lora_alpha: 64,
                lora_dropout: 0.0,
                lora_trainable_modules: None,
            },
            suffix: Some("register-formal".into()),
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["training_file"], "file-abc");
        assert_eq!(json["model"], "Qwen/Qwen2.5-7B");
        assert_eq!(json["n_epochs"], 3);
        assert!((json["learning_rate"].as_f64().unwrap() - 1e-4).abs() < 1e-10);
        // LoRA params nested under training_type
        assert_eq!(json["training_type"]["type"], "Lora");
        assert_eq!(json["training_type"]["lora_r"], 32);
        assert_eq!(json["training_type"]["lora_alpha"], 64);
        assert_eq!(json["training_type"]["lora_dropout"], 0.0);
        assert!(
            json["training_type"]
                .get("lora_trainable_modules")
                .is_none()
        );
        assert_eq!(json["suffix"], "register-formal");
    }

    #[test]
    fn test_create_fine_tune_request_omits_none_suffix() {
        let req = CreateFineTuneRequest {
            training_file: "file-abc".into(),
            model: "Qwen/Qwen2.5-7B".into(),
            n_epochs: 3,
            learning_rate: 1e-4,
            training_type: TrainingType::Lora {
                lora_r: 32,
                lora_alpha: 64,
                lora_dropout: 0.0,
                lora_trainable_modules: None,
            },
            suffix: None,
        };
        let json = serde_json::to_value(&req).unwrap();
        assert!(json.get("suffix").is_none());
    }
}
