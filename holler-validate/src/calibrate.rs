use std::path::Path;

use tracing::info;

use crate::runner::{DetectionRunner, ValidateError};
use crate::types::{CalibrationResult, OptimalParams, ParameterSweep};

/// Test text for calibration runs.
#[derive(Debug, Clone)]
pub struct TestText {
    pub id: String,
    pub text: String,
}

/// Calibration sweep: vary temperature and repetition_penalty,
/// measure detection rates, find optimal parameters per register.
pub struct Calibrator {
    runner: DetectionRunner,
}

impl Calibrator {
    pub fn new(runner: DetectionRunner) -> Self {
        Self { runner }
    }

    /// Default temperature range for calibration.
    pub fn default_temperature_range() -> Vec<f32> {
        vec![0.6, 0.7, 0.8, 0.9]
    }

    /// Default repetition_penalty range for calibration.
    pub fn default_repetition_penalty_range() -> Vec<f32> {
        vec![1.05, 1.08, 1.10, 1.12, 1.15]
    }

    /// Sweep parameters for a single register.
    ///
    /// NOTE: This requires the HOLLER runtime to generate text with each
    /// (temperature, repetition_penalty) combination via the LoRA adapter.
    /// Currently, this function takes pre-generated test texts and runs
    /// detection on them. Full parameter sweep integration with the runtime
    /// is deferred until the main HOLLER pipeline is built.
    pub async fn sweep(
        &self,
        register: &str,
        adapter_id: &str,
        test_texts: &[TestText],
        temperature_range: &[f32],
        repetition_penalty_range: &[f32],
        work_dir: &Path,
    ) -> Result<CalibrationResult, ValidateError> {
        info!(register, adapter_id, "starting calibration sweep");

        if temperature_range.is_empty() || repetition_penalty_range.is_empty() {
            return Err(ValidateError::Pipeline(
                "calibration parameter ranges must not be empty".into(),
            ));
        }
        tracing::warn!(
            "calibration sweep is a stub: detection parameters are not varied per combination"
        );

        let mut sweeps = Vec::new();
        let mut best_score = f64::MAX;
        let mut best_temp = temperature_range[0];
        let mut best_rep = repetition_penalty_range[0];

        // Write test texts to input file
        let input_path = work_dir.join("calibration_input.json");
        let texts_json: Vec<serde_json::Value> = test_texts
            .iter()
            .map(|t| {
                serde_json::json!({
                    "id": t.id,
                    "text": t.text,
                })
            })
            .collect();
        std::fs::write(&input_path, serde_json::to_string_pretty(&texts_json)?)?;

        for &temp in temperature_range {
            for &rep_penalty in repetition_penalty_range {
                // Use enough decimal places to avoid collisions (e.g. 1.10 vs 1.1)
                let output_path =
                    work_dir.join(format!("detect_t{:.2}_r{:.3}.json", temp, rep_penalty));

                info!(temp, rep_penalty, "running detection sweep point");

                let report = self.runner.detect(&input_path, &output_path).await?;

                let mean_score = report
                    .summary
                    .detectors
                    .values()
                    .map(|s| s.mean_score)
                    .sum::<f64>()
                    / report.summary.detectors.len().max(1) as f64;

                if mean_score < best_score {
                    best_score = mean_score;
                    best_temp = temp;
                    best_rep = rep_penalty;
                }

                sweeps.push(ParameterSweep {
                    temperature: temp,
                    repetition_penalty: rep_penalty,
                    detection_summary: report.summary,
                });
            }
        }

        Ok(CalibrationResult {
            register: register.to_string(),
            adapter_id: adapter_id.to_string(),
            sweeps,
            optimal: OptimalParams {
                temperature: best_temp,
                repetition_penalty: best_rep,
                mean_detection_score: best_score,
            },
        })
    }
}
