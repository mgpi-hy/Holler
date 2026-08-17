use serde::{Deserialize, Serialize};

use crate::digest::sha256_bytes;

pub const PROVIDER_API_VERSION: &str = "together-v1-2026-08-17";
pub const DEFAULT_BASE_MODEL: &str = "Qwen/Qwen3.5-27B";

/// Metadata returned by Together's file upload and preprocessing endpoints.
#[derive(Debug, Clone, Deserialize)]
pub struct FileUploadResponse {
    pub id: String,
    #[serde(default)]
    pub bytes: u64,
    #[serde(default)]
    pub filename: String,
    #[serde(default, rename = "Processed")]
    pub processed: bool,
    #[serde(default)]
    pub processing_status: Option<String>,
    #[serde(default)]
    pub validation_report: Option<ValidationReport>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ValidationReport {
    #[serde(default)]
    pub valid: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub error_type: Option<String>,
    #[serde(default)]
    pub nlines: Option<u64>,
}

impl FileUploadResponse {
    pub fn is_ready(&self) -> bool {
        self.processing_status.as_deref() == Some("COMPLETED")
    }

    pub fn is_terminal_failure(&self) -> bool {
        matches!(
            self.processing_status.as_deref(),
            Some("FAILED" | "INVALID_FORMAT")
        )
    }

    pub fn diagnostic(&self) -> Option<&str> {
        self.validation_report
            .as_ref()
            .and_then(|report| report.error.as_deref())
    }
}

/// Fully pinned and content-addressed training configuration persisted locally.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub provider_api_version: String,
    pub model: String,
    pub packing: bool,
    pub n_epochs: u32,
    pub learning_rate: f64,
    pub lr_scheduler: LearningRateScheduler,
    pub warmup_ratio: f64,
    pub max_grad_norm: f64,
    pub weight_decay: f64,
    pub n_checkpoints: u32,
    pub n_evals: u32,
    pub max_seq_length: u32,
    pub batch_size: BatchSize,
    pub gradient_accumulation_steps: u32,
    pub random_seed: u64,
    pub training_type: TrainingType,
    pub training_method: TrainingMethod,
    pub suffix: String,
}

impl TrainingConfig {
    pub fn recommended(register_id: impl Into<String>) -> Self {
        Self {
            provider_api_version: PROVIDER_API_VERSION.to_string(),
            model: DEFAULT_BASE_MODEL.to_string(),
            packing: true,
            n_epochs: 3,
            learning_rate: 2e-4,
            lr_scheduler: LearningRateScheduler::Cosine {
                lr_scheduler_args: LearningRateSchedulerArgs { min_lr_ratio: 0.0 },
            },
            warmup_ratio: 0.0,
            max_grad_norm: 1.0,
            weight_decay: 0.0,
            n_checkpoints: 1,
            n_evals: 3,
            max_seq_length: 32_768,
            batch_size: BatchSize::Max,
            gradient_accumulation_steps: 1,
            random_seed: 42,
            training_type: TrainingType::Lora {
                lora_r: 32,
                lora_alpha: 64,
                lora_dropout: 0.0,
                lora_trainable_modules: "all-linear".to_string(),
            },
            training_method: TrainingMethod::Sft {
                train_on_inputs: false,
            },
            suffix: register_id.into(),
        }
    }

    pub fn sha256(&self) -> Result<String, serde_json::Error> {
        serde_json::to_vec(self).map(|bytes| sha256_bytes(&bytes))
    }

    pub fn request(
        &self,
        training_file: impl Into<String>,
        validation_file: impl Into<String>,
    ) -> CreateFineTuneRequest {
        CreateFineTuneRequest {
            training_file: training_file.into(),
            validation_file: validation_file.into(),
            model: self.model.clone(),
            packing: self.packing,
            n_epochs: self.n_epochs,
            learning_rate: self.learning_rate,
            lr_scheduler: self.lr_scheduler.clone(),
            warmup_ratio: self.warmup_ratio,
            max_grad_norm: self.max_grad_norm,
            weight_decay: self.weight_decay,
            n_checkpoints: self.n_checkpoints,
            n_evals: self.n_evals,
            max_seq_length: self.max_seq_length,
            batch_size: self.batch_size.clone(),
            gradient_accumulation_steps: self.gradient_accumulation_steps,
            random_seed: self.random_seed,
            training_type: self.training_type.clone(),
            training_method: self.training_method.clone(),
            suffix: Some(self.suffix.clone()),
        }
    }
}

/// Current Together request body for supervised fine-tuning.
#[derive(Debug, Clone, Serialize)]
pub struct CreateFineTuneRequest {
    pub training_file: String,
    pub validation_file: String,
    pub model: String,
    pub packing: bool,
    pub n_epochs: u32,
    pub learning_rate: f64,
    pub lr_scheduler: LearningRateScheduler,
    pub warmup_ratio: f64,
    pub max_grad_norm: f64,
    pub weight_decay: f64,
    pub n_checkpoints: u32,
    pub n_evals: u32,
    pub max_seq_length: u32,
    pub batch_size: BatchSize,
    pub gradient_accumulation_steps: u32,
    pub random_seed: u64,
    pub training_type: TrainingType,
    pub training_method: TrainingMethod,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suffix: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BatchSize {
    Max,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "lr_scheduler_type", rename_all = "lowercase")]
pub enum LearningRateScheduler {
    Cosine {
        lr_scheduler_args: LearningRateSchedulerArgs,
    },
    Linear {
        lr_scheduler_args: LearningRateSchedulerArgs,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearningRateSchedulerArgs {
    pub min_lr_ratio: f64,
}

/// LoRA training configuration, nested under `training_type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum TrainingType {
    Lora {
        lora_r: u32,
        lora_alpha: u32,
        lora_dropout: f64,
        lora_trainable_modules: String,
    },
}

/// The modern API places loss masking under `training_method`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "lowercase")]
pub enum TrainingMethod {
    Sft { train_on_inputs: bool },
}

/// Response from creating or polling a fine-tune job.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FineTuneJob {
    pub id: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub model: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub status: String,
    #[serde(default, alias = "model_output_name")]
    pub output_name: Option<String>,
    #[serde(default)]
    pub adapter_output_name: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub updated_at: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub events: Vec<serde_json::Value>,
}

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

impl FineTuneJob {
    pub fn is_terminal(&self) -> bool {
        let terminal = matches!(
            self.status.as_str(),
            "completed" | "error" | "user_error" | "failed" | "cancelled"
        );
        if !terminal
            && !matches!(
                self.status.as_str(),
                "pending" | "queued" | "running" | "compressing" | "uploading" | "cancel_requested"
            )
        {
            tracing::warn!(status = %self.status, "unknown fine-tune job status");
        }
        terminal
    }

    pub fn is_completed(&self) -> bool {
        self.status == "completed"
    }

    pub fn lifecycle_status(&self) -> &'static str {
        match self.status.as_str() {
            "completed" => "completed",
            "error" | "user_error" | "failed" => "failed",
            "cancelled" => "cancelled",
            "running" | "compressing" | "uploading" | "cancel_requested" => "running",
            _ => "submitted",
        }
    }

    pub fn adapter_id(&self) -> Option<&str> {
        self.adapter_output_name
            .as_deref()
            .or(self.output_name.as_deref())
    }

    pub fn diagnostics(&self) -> Vec<String> {
        self.events
            .iter()
            .filter_map(|event| {
                event
                    .as_str()
                    .map(ToOwned::to_owned)
                    .or_else(|| event.get("message")?.as_str().map(ToOwned::to_owned))
            })
            .collect()
    }
}

#[derive(Debug, Deserialize)]
pub struct ListFineTunesResponse {
    pub data: Vec<FineTuneJob>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommended_request_matches_current_provider_contract() {
        let config = TrainingConfig::recommended("formal");
        let json = serde_json::to_value(config.request("file-train", "file-validation")).unwrap();
        assert_eq!(json["model"], DEFAULT_BASE_MODEL);
        assert_eq!(json["validation_file"], "file-validation");
        assert_eq!(json["n_evals"], 3);
        assert_eq!(json["random_seed"], 42);
        assert_eq!(json["training_method"]["method"], "sft");
        assert_eq!(json["training_method"]["train_on_inputs"], false);
        assert_eq!(json["training_type"]["type"], "Lora");
        assert_eq!(json["training_type"]["lora_r"], 32);
        assert_eq!(json["training_type"]["lora_alpha"], 64);
        assert_eq!(json["batch_size"], "max");
        assert!(json.get("provider_api_version").is_none());
    }

    #[test]
    fn provider_error_statuses_map_to_persisted_failed() {
        let job: FineTuneJob = serde_json::from_value(serde_json::json!({
            "id": "ft-1", "status": "user_error", "events": [{"message": "bad data"}]
        }))
        .unwrap();
        assert!(job.is_terminal());
        assert_eq!(job.lifecycle_status(), "failed");
        assert_eq!(job.diagnostics(), ["bad data"]);
    }

    #[test]
    fn every_provider_status_maps_to_one_persisted_lifecycle() {
        let cases = [
            ("pending", "submitted"),
            ("queued", "submitted"),
            ("running", "running"),
            ("compressing", "running"),
            ("uploading", "running"),
            ("cancel_requested", "running"),
            ("completed", "completed"),
            ("error", "failed"),
            ("user_error", "failed"),
            ("cancelled", "cancelled"),
        ];
        for (provider, expected) in cases {
            let job: FineTuneJob = serde_json::from_value(serde_json::json!({
                "id": "ft-1", "status": provider
            }))
            .unwrap();
            assert_eq!(job.lifecycle_status(), expected, "provider={provider}");
        }
    }
}
