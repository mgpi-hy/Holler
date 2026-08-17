use std::fmt;
use std::path::Path;

use chrono::Utc;
use serde::Deserialize;
use tracing::info;

use crate::types::{DetectionReport, DetectionSummary, ParagraphDetection};

fn default_python_command() -> String {
    if cfg!(target_os = "windows") {
        "python".to_string()
    } else {
        "python3".to_string()
    }
}

/// Intermediate struct for deserializing Python detection output.
#[derive(Deserialize)]
struct PythonDetectionOutput {
    paragraphs: Vec<ParagraphDetection>,
    #[serde(default, rename = "summary")]
    _summary: Option<serde_json::Value>,
}

/// Errors from the validation pipeline.
#[derive(Debug)]
pub enum ValidateError {
    Io(std::io::Error),
    Json(serde_json::Error),
    PythonFailed { code: Option<i32>, stderr: String },
    MissingOutput(String),
    Pipeline(String),
}

impl fmt::Display for ValidateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON error: {e}"),
            Self::PythonFailed { code, stderr } => {
                write!(f, "Python process failed (exit {:?}): {}", code, stderr)
            }
            Self::MissingOutput(path) => write!(f, "Expected output not found: {path}"),
            Self::Pipeline(msg) => write!(f, "Pipeline error: {msg}"),
        }
    }
}

impl std::error::Error for ValidateError {}

impl From<std::io::Error> for ValidateError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for ValidateError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

/// Runs the Python detection module via subprocess.
pub struct DetectionRunner {
    python_cmd: String,
}

impl Default for DetectionRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl DetectionRunner {
    pub fn new() -> Self {
        Self {
            python_cmd: default_python_command(),
        }
    }

    pub fn with_python(python_cmd: &str) -> Self {
        Self {
            python_cmd: python_cmd.to_string(),
        }
    }

    /// Build the subprocess command for detection.
    /// Useful for testing without actually running Python.
    pub fn build_command(&self, input_json: &Path, output_json: &Path) -> tokio::process::Command {
        let mut cmd = tokio::process::Command::new(&self.python_cmd);
        cmd.args([
            "-m",
            "holler_ml.detection",
            "detect",
            &input_json.display().to_string(),
            &output_json.display().to_string(),
        ]);
        // Prevent deadlock: if Python fills stderr pipe buffer before stdout
        // closes, the process hangs. Piping stdin/stderr explicitly avoids this.
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        cmd
    }

    /// Run detection on a JSON file of paragraphs.
    /// Input: JSON array of `[{"id": "...", "text": "..."}]`
    /// Output: detection results JSON
    pub async fn detect(
        &self,
        input_json: &Path,
        output_json: &Path,
    ) -> Result<DetectionReport, ValidateError> {
        info!(input = %input_json.display(), "running Python detection");

        let subprocess = self.build_command(input_json, output_json).output();

        let output = tokio::time::timeout(std::time::Duration::from_secs(600), subprocess)
            .await
            .map_err(|_| {
                ValidateError::Pipeline("detection subprocess timed out after 600s".to_string())
            })??;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            return Err(ValidateError::PythonFailed {
                code: output.status.code(),
                stderr,
            });
        }

        if !output_json.exists() {
            return Err(ValidateError::MissingOutput(
                output_json.display().to_string(),
            ));
        }

        let raw = tokio::fs::read_to_string(output_json).await?;
        let output: PythonDetectionOutput = serde_json::from_str(&raw)?;
        let paragraphs = output.paragraphs;

        // Build summary from paragraph results
        let summary = build_summary(&paragraphs);

        Ok(DetectionReport {
            paragraphs,
            summary,
            timestamp: Utc::now(),
        })
    }
}

/// Compute aggregate stats from per-paragraph detection results.
fn build_summary(paragraphs: &[ParagraphDetection]) -> DetectionSummary {
    use std::collections::HashMap;

    let mut detector_data: HashMap<String, (Vec<f64>, u32)> = HashMap::new();

    for para in paragraphs {
        for det in &para.detections {
            let entry = detector_data
                .entry(det.detector.clone())
                .or_insert_with(|| (Vec::new(), 0));
            entry.0.push(det.score);
            if det.label == "ai" {
                entry.1 += 1;
            }
        }
    }

    let mut detectors = HashMap::new();
    for (name, (scores, ai_count)) in &detector_data {
        let total = scores.len() as u32;
        let mean = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
        let max = scores.iter().cloned().fold(0.0_f64, f64::max);
        let rate = *ai_count as f64 / total.max(1) as f64;
        detectors.insert(
            name.clone(),
            crate::types::DetectorStats {
                mean_score: mean,
                max_score: max,
                ai_detection_rate: rate,
                total_checked: total,
            },
        );
    }

    DetectionSummary { detectors }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SingleDetection;

    #[test]
    fn build_command_has_correct_args() {
        let runner = DetectionRunner::new();
        let cmd = runner.build_command(Path::new("input.json"), Path::new("output.json"));
        // Command is constructed correctly (we can't easily inspect args,
        // but at least verify it doesn't panic)
        let _ = format!("{cmd:?}");
    }

    #[test]
    fn build_summary_computes_stats() {
        let paragraphs = vec![
            ParagraphDetection {
                id: "p1".to_string(),
                detections: vec![SingleDetection {
                    detector: "pangram".to_string(),
                    score: 0.2,
                    label: "human".to_string(),
                }],
            },
            ParagraphDetection {
                id: "p2".to_string(),
                detections: vec![SingleDetection {
                    detector: "pangram".to_string(),
                    score: 0.8,
                    label: "ai".to_string(),
                }],
            },
        ];

        let summary = build_summary(&paragraphs);
        let stats = summary.detectors.get("pangram").unwrap();
        assert_eq!(stats.total_checked, 2);
        assert!((stats.mean_score - 0.5).abs() < 0.01);
        assert!((stats.max_score - 0.8).abs() < 0.01);
        assert!((stats.ai_detection_rate - 0.5).abs() < 0.01);
    }

    #[test]
    fn build_summary_empty_input() {
        let summary = build_summary(&[]);
        assert!(summary.detectors.is_empty());
    }
}
