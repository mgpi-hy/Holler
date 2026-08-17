use std::path::Path;

use crate::runner::{DetectionRunner, ValidateError};
use crate::types::CalibrationResult;

/// Test text for calibration runs.
#[derive(Debug, Clone)]
pub struct TestText {
    pub id: String,
    pub text: String,
}

/// Calibration support. Parameter optimization remains unavailable until
/// Holler can generate a fresh sample for each parameter combination.
pub struct Calibrator {
    _runner: DetectionRunner,
}

impl Calibrator {
    pub fn new(runner: DetectionRunner) -> Self {
        Self { _runner: runner }
    }

    pub fn default_temperature_range() -> Vec<f32> {
        vec![0.6, 0.7, 0.8, 0.9]
    }

    pub fn default_repetition_penalty_range() -> Vec<f32> {
        vec![1.05, 1.08, 1.10, 1.12, 1.15]
    }

    /// Return an explicit error rather than reporting the first parameter pair
    /// as an "optimum" after repeatedly detecting the same pre-generated text.
    pub async fn sweep(
        &self,
        _register: &str,
        _adapter_id: &str,
        _test_texts: &[TestText],
        _temperature_range: &[f32],
        _repetition_penalty_range: &[f32],
        _work_dir: &Path,
    ) -> Result<CalibrationResult, ValidateError> {
        Err(ValidateError::Pipeline(
            "calibration is not implemented: generation must vary temperature and repetition penalty for every sweep point"
                .to_string(),
        ))
    }
}
