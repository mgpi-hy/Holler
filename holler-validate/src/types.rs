use std::collections::HashMap;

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
