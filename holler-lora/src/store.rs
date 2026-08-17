use std::fmt;
use std::fs;
use std::path::Path;

use holler_common::ron_config::holler_pretty_config;
use serde::{Deserialize, Serialize};

use crate::types::{FineTuneJob, TrainingConfig};

// --- Error ---

#[derive(Debug)]
pub enum StoreError {
    Io(std::io::Error),
    Ron(String),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {}", e),
            Self::Ron(msg) => write!(f, "RON error: {}", msg),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<std::io::Error> for StoreError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateSubmission {
    pub job_id: String,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmissionDecision {
    Submit,
    SkipExact { job_id: String, status: String },
}

impl fmt::Display for DuplicateSubmission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "duplicate dataset+config submission already exists as job {} ({})",
            self.job_id, self.status
        )
    }
}

impl std::error::Error for DuplicateSubmission {}

// --- Types ---

/// A single trained LoRA adapter with its Together AI artifact IDs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainedAdapter {
    pub register_name: String,
    /// Together AI fine-tune job ID (e.g. "ft-xxx").
    pub job_id: String,
    /// The model string to pass for inference (set when job completes).
    pub adapter_model_id: String,
    pub base_model: String,
    pub lora_rank: u32,
    pub lora_alpha: u32,
    pub epochs: u32,
    pub training_file_id: String,
    #[serde(default)]
    pub validation_file_id: String,
    /// Exact SHA-256 of the immutable Task 15 per-register sidecar.
    #[serde(default)]
    pub dataset_sha256: String,
    #[serde(default)]
    pub dataset_manifest_path: String,
    /// SHA-256 of the canonical serialized `training_config`.
    #[serde(default)]
    pub config_sha256: String,
    #[serde(default)]
    pub provider_api_version: String,
    #[serde(default)]
    pub training_config: Option<TrainingConfig>,
    /// Stable local lifecycle: submitted/running/completed/failed/cancelled.
    pub status: String,
    #[serde(default)]
    pub provider_status: String,
    #[serde(default)]
    pub provider_diagnostics: Vec<String>,
    #[serde(default)]
    pub submitted_at: Option<String>,
    #[serde(default)]
    pub updated_at: Option<String>,
}

/// Flat registry of all trained adapters, persisted as a RON file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdapterRegistry {
    pub adapters: Vec<TrainedAdapter>,
}

impl AdapterRegistry {
    /// Load from a RON file. Returns an empty registry if the file does not exist.
    pub fn load(path: &Path) -> Result<Self, StoreError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)?;
        ron::from_str::<Self>(&raw).map_err(|e| StoreError::Ron(e.to_string()))
    }

    /// Serialize to a RON file, creating parent directories as needed.
    /// Uses atomic write-to-tmp-then-rename to prevent corruption on crash.
    pub fn save(&self, path: &Path) -> Result<(), StoreError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let serialized = ron::ser::to_string_pretty(self, holler_pretty_config())
            .map_err(|e| StoreError::Ron(e.to_string()))?;
        let tmp = path.with_extension("ron.tmp");
        fs::write(&tmp, &serialized)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Append an adapter to the registry (no dedup check; callers decide).
    pub fn add(&mut self, adapter: TrainedAdapter) {
        self.adapters.push(adapter);
    }

    /// A training submission is identified by immutable dataset and config bytes.
    pub fn find_submission(
        &self,
        dataset_sha256: &str,
        config_sha256: &str,
    ) -> Option<&TrainedAdapter> {
        self.adapters.iter().rev().find(|adapter| {
            adapter.dataset_sha256 == dataset_sha256
                && adapter.config_sha256 == config_sha256
                && !dataset_sha256.is_empty()
                && !config_sha256.is_empty()
        })
    }

    pub fn ensure_submission_allowed(
        &self,
        dataset_sha256: &str,
        config_sha256: &str,
        force_resubmit: bool,
    ) -> Result<(), DuplicateSubmission> {
        if force_resubmit {
            return Ok(());
        }
        if let Some(existing) = self.find_submission(dataset_sha256, config_sha256) {
            return Err(DuplicateSubmission {
                job_id: existing.job_id.clone(),
                status: existing.status.clone(),
            });
        }
        Ok(())
    }

    /// Resolve an exact duplicate without weakening the default refusal.
    /// `resume` skips only exact content/config keys; `force_resubmit` always submits.
    pub fn submission_decision(
        &self,
        dataset_sha256: &str,
        config_sha256: &str,
        resume: bool,
        force_resubmit: bool,
    ) -> Result<SubmissionDecision, DuplicateSubmission> {
        if force_resubmit {
            return Ok(SubmissionDecision::Submit);
        }
        match self.find_submission(dataset_sha256, config_sha256) {
            Some(existing) if resume => Ok(SubmissionDecision::SkipExact {
                job_id: existing.job_id.clone(),
                status: existing.status.clone(),
            }),
            Some(existing) => Err(DuplicateSubmission {
                job_id: existing.job_id.clone(),
                status: existing.status.clone(),
            }),
            None => Ok(SubmissionDecision::Submit),
        }
    }

    /// Update the status and adapter_model_id of an existing entry by job_id.
    /// Returns true if an entry was found and updated.
    pub fn update_job_status(
        &mut self,
        job_id: &str,
        status: &str,
        adapter_model_id: Option<&str>,
    ) -> bool {
        for adapter in &mut self.adapters {
            if adapter.job_id == job_id {
                adapter.status = status.to_string();
                if let Some(model_id) = adapter_model_id {
                    adapter.adapter_model_id = model_id.to_string();
                }
                return true;
            }
        }
        false
    }

    /// Persist the provider state, normalized lifecycle, output, and diagnostics.
    pub fn update_from_job(&mut self, job: &FineTuneJob) -> bool {
        let Some(adapter) = self
            .adapters
            .iter_mut()
            .find(|adapter| adapter.job_id == job.id)
        else {
            return false;
        };
        adapter.status = job.lifecycle_status().to_string();
        adapter.provider_status = job.status.clone();
        adapter.provider_diagnostics = job.diagnostics();
        adapter.updated_at = job.updated_at.clone();
        if let Some(model_id) = job.adapter_id() {
            adapter.adapter_model_id = model_id.to_string();
        }
        true
    }

    /// Look up the most recent adapter for a given register name.
    pub fn get_by_register(&self, register: &str) -> Option<&TrainedAdapter> {
        self.adapters
            .iter()
            .rev()
            .find(|a| a.register_name == register)
    }

    /// All adapters whose status is "completed".
    pub fn list_completed(&self) -> Vec<&TrainedAdapter> {
        self.adapters
            .iter()
            .filter(|a| a.status == "completed")
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_adapter(register: &str, job_id: &str, status: &str) -> TrainedAdapter {
        TrainedAdapter {
            register_name: register.to_string(),
            job_id: job_id.to_string(),
            adapter_model_id: format!("{}-model", job_id),
            base_model: "Qwen/Qwen2.5-7B".to_string(),
            lora_rank: 32,
            lora_alpha: 64,
            epochs: 3,
            training_file_id: "file-abc".to_string(),
            validation_file_id: "file-validation".to_string(),
            dataset_sha256: "dataset-digest".to_string(),
            dataset_manifest_path: "datasets/formal/manifest.json".to_string(),
            config_sha256: format!("config-{job_id}"),
            provider_api_version: "together-v1-test".to_string(),
            training_config: None,
            status: status.to_string(),
            provider_status: status.to_string(),
            provider_diagnostics: Vec::new(),
            submitted_at: None,
            updated_at: None,
        }
    }

    #[test]
    fn test_registry_save_load_roundtrip() {
        let dir = std::env::temp_dir()
            .join("holler_lora_tests")
            .join("registry_roundtrip");
        let _ = std::fs::remove_dir_all(&dir);

        let path = dir.join("adapters.ron");

        let mut registry = AdapterRegistry::default();
        registry.add(make_adapter("formal", "ft-001", "completed"));
        registry.add(make_adapter("informal", "ft-002", "pending"));

        registry.save(&path).unwrap();

        let loaded = AdapterRegistry::load(&path).unwrap();
        assert_eq!(loaded.adapters.len(), 2);
        assert_eq!(loaded.adapters[0].register_name, "formal");
        assert_eq!(loaded.adapters[0].job_id, "ft-001");
        assert_eq!(loaded.adapters[1].register_name, "informal");
        assert_eq!(loaded.adapters[1].status, "pending");
    }

    #[test]
    fn test_registry_load_nonexistent_returns_empty() {
        let path = std::env::temp_dir()
            .join("holler_lora_tests")
            .join("nonexistent_registry.ron");
        let _ = std::fs::remove_file(&path);

        let registry = AdapterRegistry::load(&path).unwrap();
        assert!(registry.adapters.is_empty());
    }

    #[test]
    fn test_get_by_register_returns_latest() {
        let mut registry = AdapterRegistry::default();
        registry.add(make_adapter("formal", "ft-001", "completed"));
        registry.add(make_adapter("formal", "ft-003", "completed"));

        let result = registry.get_by_register("formal").unwrap();
        assert_eq!(result.job_id, "ft-003");
    }

    #[test]
    fn test_list_completed() {
        let mut registry = AdapterRegistry::default();
        registry.add(make_adapter("formal", "ft-001", "completed"));
        registry.add(make_adapter("informal", "ft-002", "pending"));
        registry.add(make_adapter("academic", "ft-003", "failed"));

        let completed = registry.list_completed();
        assert_eq!(completed.len(), 1);
        assert_eq!(completed[0].register_name, "formal");
    }

    #[test]
    fn test_update_job_status() {
        let mut registry = AdapterRegistry::default();
        registry.add(make_adapter("formal", "ft-001", "running"));

        let updated = registry.update_job_status("ft-001", "completed", Some("ft-001-model-v2"));
        assert!(updated);
        assert_eq!(registry.adapters[0].status, "completed");
        assert_eq!(registry.adapters[0].adapter_model_id, "ft-001-model-v2");

        let not_found = registry.update_job_status("ft-999", "completed", None);
        assert!(!not_found);
    }

    #[test]
    fn duplicate_key_matches_dataset_and_config_together() {
        let mut registry = AdapterRegistry::default();
        registry.add(make_adapter("formal", "ft-001", "submitted"));
        let config = registry.adapters[0].config_sha256.clone();
        assert!(
            registry
                .find_submission("dataset-digest", &config)
                .is_some()
        );
        assert!(registry.find_submission("different", &config).is_none());
        assert!(
            registry
                .ensure_submission_allowed("dataset-digest", &config, false)
                .is_err()
        );
        assert!(
            registry
                .ensure_submission_allowed("dataset-digest", &config, true)
                .is_ok()
        );
    }

    #[test]
    fn provider_error_is_persisted_as_failed_with_diagnostics() {
        let mut registry = AdapterRegistry::default();
        registry.add(make_adapter("formal", "ft-001", "submitted"));
        let job: FineTuneJob = serde_json::from_value(serde_json::json!({
            "id": "ft-001",
            "status": "error",
            "updated_at": "2026-08-17T12:00:00Z",
            "events": [{"message": "dataset rejected"}]
        }))
        .unwrap();
        assert!(registry.update_from_job(&job));
        assert_eq!(registry.adapters[0].status, "failed");
        assert_eq!(registry.adapters[0].provider_status, "error");
        assert_eq!(
            registry.adapters[0].provider_diagnostics,
            ["dataset rejected"]
        );
    }

    #[test]
    fn resume_skips_only_exact_duplicates_and_force_never_skips() {
        let mut registry = AdapterRegistry::default();
        registry.add(make_adapter("formal", "ft-001", "submitted"));
        let config = registry.adapters[0].config_sha256.clone();
        assert_eq!(
            registry
                .submission_decision("dataset-digest", &config, true, false)
                .unwrap(),
            SubmissionDecision::SkipExact {
                job_id: "ft-001".to_string(),
                status: "submitted".to_string()
            }
        );
        assert!(
            registry
                .submission_decision("dataset-digest", &config, false, false)
                .is_err()
        );
        assert_eq!(
            registry
                .submission_decision("dataset-digest", &config, false, true)
                .unwrap(),
            SubmissionDecision::Submit
        );
        assert_eq!(
            registry
                .submission_decision("other-dataset", &config, true, false)
                .unwrap(),
            SubmissionDecision::Submit
        );
    }
}
