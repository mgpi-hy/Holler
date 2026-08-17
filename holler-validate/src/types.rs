use std::collections::{BTreeMap, HashMap};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Detection result from the Python detection module.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DetectionReport {
    pub paragraphs: Vec<ParagraphDetection>,
    pub summary: DetectionSummary,
    #[serde(default = "Utc::now")]
    pub timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParagraphDetection {
    pub id: String,
    pub detections: Vec<SingleDetection>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SingleDetection {
    pub detector: String,
    pub score: f64,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DetectionSummary {
    pub detectors: HashMap<String, DetectorStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DetectorStats {
    pub mean_score: f64,
    pub max_score: f64,
    pub ai_detection_rate: f64,
    pub total_checked: u32,
}

/// Calibration sweep result for a single register.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CalibrationResult {
    pub register: String,
    pub adapter_id: String,
    pub sweeps: Vec<ParameterSweep>,
    pub optimal: OptimalParams,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParameterSweep {
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub detection_summary: DetectionSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OptimalParams {
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub mean_detection_score: f64,
}

pub const VALIDATION_REPORT_SCHEMA_VERSION: u32 = 1;
pub const MIRROR_VALIDATION_CONTRACT_VERSION: &str = "mirror-validation-v1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ValidationStatus {
    Passed,
    Failed,
}

impl ValidationStatus {
    pub fn is_terminal(&self) -> bool {
        true
    }

    pub fn is_passed(&self) -> bool {
        matches!(self, Self::Passed)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FrozenArtifact {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ValidationThresholds {
    pub semantic_floor: f64,
    pub semantic_regression_tolerance: f64,
    pub length_structure_regression_tolerance: f64,
    pub style_regression_tolerance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricAggregate {
    pub semantic_preservation: f64,
    pub length_fidelity: f64,
    pub structure_fidelity: f64,
    pub register_style_distance: Option<f64>,
    pub style_features_evaluated: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricDelta {
    /// Positive values mean the adapter improved semantic preservation.
    pub semantic_preservation: f64,
    /// Positive values mean the adapter improved length fidelity.
    pub length_fidelity: f64,
    /// Positive values mean the adapter improved structure fidelity.
    pub structure_fidelity: f64,
    /// Positive values mean the adapter moved closer to the register profile.
    pub register_style_distance: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RegisterGates {
    pub semantic_preserved: bool,
    pub length_structure_preserved: bool,
    pub style_preserved: Option<bool>,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RegisterValidation {
    pub register_id: String,
    pub register_name: String,
    pub adapter_model_id: String,
    pub samples_evaluated: usize,
    pub base: MetricAggregate,
    pub adapter: MetricAggregate,
    pub delta: MetricDelta,
    pub gates: RegisterGates,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlindSample {
    pub sample_id: String,
    pub register_id: String,
    pub prompt_sha256: String,
    pub response_a: String,
    pub response_b: String,
    /// Hash of the hidden A/B assignment plus the frozen dataset digest. The
    /// report intentionally does not reveal which response used the adapter.
    pub assignment_commitment_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DetectorDiagnostic {
    pub diagnostic_only: bool,
    pub status: String,
    pub detectors: BTreeMap<String, DetectorStats>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MirrorValidationReport {
    pub schema_version: u32,
    pub contract_version: String,
    pub status: ValidationStatus,
    pub terminal: bool,
    pub tool_version: String,
    pub dataset_manifest: FrozenArtifact,
    pub adapter_registry: FrozenArtifact,
    pub register_profiles: Option<FrozenArtifact>,
    pub frozen_test_artifacts: Vec<FrozenArtifact>,
    pub base_model: String,
    pub sample_cap: usize,
    pub samples_evaluated: usize,
    /// Names the deterministic metric algorithms so consumers do not mistake
    /// the lexical semantic proxy for a learned or embedding-based evaluator.
    pub metric_contract: String,
    pub thresholds: ValidationThresholds,
    pub registers: Vec<RegisterValidation>,
    pub blind_samples: Vec<BlindSample>,
    pub detector_diagnostics: DetectorDiagnostic,
    /// Human-readable strict reader contract for the independently-owned
    /// adapter registry. Runtime export can surface this verbatim on mismatch.
    pub adapter_registry_contract: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    fn round_trip_json<T>(value: &T)
    where
        T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let json = serde_json::to_string_pretty(value).unwrap();
        let deserialized: T = serde_json::from_str(&json).unwrap();
        assert_eq!(*value, deserialized, "JSON round-trip failed:\n{json}");
    }

    #[test]
    fn detection_report_round_trip() {
        let mut detectors = HashMap::new();
        detectors.insert(
            "pangram".to_string(),
            DetectorStats {
                mean_score: 0.23,
                max_score: 0.45,
                ai_detection_rate: 0.1,
                total_checked: 10,
            },
        );

        let report = DetectionReport {
            paragraphs: vec![ParagraphDetection {
                id: "p_001".to_string(),
                detections: vec![SingleDetection {
                    detector: "pangram".to_string(),
                    score: 0.23,
                    label: "human".to_string(),
                }],
            }],
            summary: DetectionSummary { detectors },
            timestamp: Utc::now(),
        };
        round_trip_json(&report);
    }

    #[test]
    fn calibration_result_round_trip() {
        let result = CalibrationResult {
            register: "sparse-paratactic".to_string(),
            adapter_id: "ft-abc123".to_string(),
            sweeps: vec![ParameterSweep {
                temperature: 0.7,
                repetition_penalty: 1.08,
                detection_summary: DetectionSummary {
                    detectors: HashMap::new(),
                },
            }],
            optimal: OptimalParams {
                temperature: 0.7,
                repetition_penalty: 1.08,
                mean_detection_score: 0.15,
            },
        };
        round_trip_json(&result);
    }

    #[test]
    fn optimal_params_round_trip() {
        let params = OptimalParams {
            temperature: 0.85,
            repetition_penalty: 1.12,
            mean_detection_score: 0.22,
        };
        round_trip_json(&params);
    }
}
