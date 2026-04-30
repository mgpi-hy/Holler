use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::prompts::revision as rev_prompts;
use crate::types::ModelId;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Stylometric target profile for a discovered register.
/// Each feature has a target range derived from HOOT clustering
/// (typically centroid +/- 1 standard deviation).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegisterProfile {
    pub name: String,
    pub targets: HashMap<String, FeatureTarget>,
}

/// Target range for a single stylometric feature.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FeatureTarget {
    pub min: f64,
    pub max: f64,
}

/// Collection of register profiles, keyed by register name.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegisterProfiles {
    pub profiles: HashMap<String, RegisterProfile>,
}

/// Configuration for the stylometric revision loop.
#[derive(Clone, Debug)]
pub struct StylometricConfig {
    /// Max revision iterations per paragraph.
    pub max_iterations: u32,
    /// Fraction of features that must be in bounds to accept (0.0-1.0).
    /// 1.0 = all features must be in bounds. 0.8 = 80% is enough.
    pub convergence_threshold: f64,
    /// Path to Python executable.
    pub python_command: String,
    /// Model to use for stylometric revision calls.
    pub author_model: ModelId,
}

/// Measured stylometric features for a paragraph.
#[derive(Clone, Debug)]
pub struct MeasuredFeatures {
    pub features: HashMap<String, f64>,
}

/// A single feature deviation from the target range.
#[derive(Clone, Debug)]
pub struct FeatureDeviation {
    pub feature: String,
    pub value: f64,
    pub target_min: f64,
    pub target_max: f64,
    pub direction: Direction,
}

#[derive(Clone, Debug)]
pub enum Direction {
    TooHigh,
    TooLow,
}

/// Result of comparing measured features against a profile.
#[derive(Clone, Debug)]
pub struct ComparisonResult {
    pub within_bounds: bool,
    pub deviations: Vec<FeatureDeviation>,
    /// Fraction of checked features within bounds (0.0-1.0).
    pub score: f64,
}

/// Result of the stylometric revision loop.
#[derive(Clone, Debug)]
pub struct RevisionResult {
    pub text: String,
    pub iterations: u32,
    pub final_score: f64,
    pub converged: bool,
}

// ---------------------------------------------------------------------------
// Profile loading
// ---------------------------------------------------------------------------

impl RegisterProfiles {
    pub fn load(path: &Path) -> Result<Self, HollerError> {
        let raw = std::fs::read_to_string(path)?;
        // Try RON first, then JSON
        if let Ok(profiles) = ron::from_str::<Self>(&raw) {
            return Ok(profiles);
        }
        let profiles: Self = serde_json::from_str(&raw)?;
        Ok(profiles)
    }

    pub fn get(&self, register: &str) -> Option<&RegisterProfile> {
        self.profiles.get(register)
    }

    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Measurement (Python subprocess)
// ---------------------------------------------------------------------------

/// Measure stylometric features of a text by calling the Python analyzer.
/// Uses holler_ml.stylometry via subprocess with JSON exchange.
pub async fn measure_features(
    text: &str,
    python_command: &str,
) -> Result<MeasuredFeatures, HollerError> {
    let input = serde_json::json!([{"id": "p", "text": text}]);
    let input_str = serde_json::to_string(&input)?;

    let tmp_dir = tempfile::tempdir()
        .map_err(|e| HollerError::Pipeline(format!("failed to create temp dir: {e}")))?;
    let input_path = tmp_dir.path().join("input.json");
    let output_path = tmp_dir.path().join("output.json");

    tokio::fs::write(&input_path, &input_str).await?;

    let subprocess = tokio::process::Command::new(python_command)
        .args([
            "-m",
            "holler_ml.stylometry",
            "analyze",
            input_path.to_str().unwrap(),
            output_path.to_str().unwrap(),
        ])
        .output();

    let output = tokio::time::timeout(std::time::Duration::from_secs(300), subprocess)
        .await
        .map_err(|_| {
            HollerError::Pipeline("stylometry subprocess timed out after 300s".to_string())
        })?
        .map_err(|e| HollerError::Pipeline(format!("failed to run stylometry analyzer: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(HollerError::Pipeline(format!(
            "stylometry analyzer failed: {}",
            stderr.trim()
        )));
    }

    let output_str = tokio::fs::read_to_string(&output_path).await?;
    let results: Vec<serde_json::Value> = serde_json::from_str(&output_str)?;

    let entry = results
        .first()
        .ok_or_else(|| HollerError::Pipeline("empty stylometry output".to_string()))?;

    // Features are a parallel array with feature_names
    let feature_values = entry
        .get("features")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            HollerError::Pipeline("no features array in stylometry output".to_string())
        })?;

    let feature_names = entry
        .get("feature_names")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            HollerError::Pipeline("no feature_names in stylometry output".to_string())
        })?;

    let features: HashMap<String, f64> = feature_names
        .iter()
        .zip(feature_values.iter())
        .filter_map(|(name, val)| {
            let n = name.as_str()?.to_string();
            let v = val.as_f64()?;
            Some((n, v))
        })
        .collect();

    Ok(MeasuredFeatures { features })
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

/// Compare measured features against a register profile.
/// Only checks features that exist in both the measurement and the profile.
pub fn compare_to_profile(
    measured: &MeasuredFeatures,
    profile: &RegisterProfile,
) -> ComparisonResult {
    let mut deviations = Vec::new();
    let mut in_bounds = 0;
    let mut total = 0;

    for (feature, target) in &profile.targets {
        if let Some(&value) = measured.features.get(feature) {
            total += 1;
            if value < target.min {
                deviations.push(FeatureDeviation {
                    feature: feature.clone(),
                    value,
                    target_min: target.min,
                    target_max: target.max,
                    direction: Direction::TooLow,
                });
            } else if value > target.max {
                deviations.push(FeatureDeviation {
                    feature: feature.clone(),
                    value,
                    target_min: target.min,
                    target_max: target.max,
                    direction: Direction::TooHigh,
                });
            } else {
                in_bounds += 1;
            }
        }
    }

    let score = if total > 0 {
        in_bounds as f64 / total as f64
    } else {
        1.0
    };

    ComparisonResult {
        within_bounds: deviations.is_empty(),
        deviations,
        score,
    }
}

// ---------------------------------------------------------------------------
// Feedback generation
// ---------------------------------------------------------------------------

/// Convert feature deviations into actionable natural language feedback.
/// The feedback tells Claude exactly what to change and in what direction.
pub fn generate_feedback(deviations: &[FeatureDeviation]) -> String {
    if deviations.is_empty() {
        return String::new();
    }

    let mut feedback = String::from(
        "Revise to match the target register. \
         Preserve meaning, plot, and character actions. \
         Change only prose style. Specific adjustments:\n\n",
    );

    for dev in deviations {
        let instruction = deviation_to_instruction(dev);
        feedback.push_str("- ");
        feedback.push_str(&instruction);
        feedback.push('\n');
    }

    feedback
}

fn deviation_to_instruction(dev: &FeatureDeviation) -> String {
    let dir = match dev.direction {
        Direction::TooHigh => "too high",
        Direction::TooLow => "too low",
    };

    match (dev.feature.as_str(), &dev.direction) {
        // Sentence structure
        ("sentence_length_mean", Direction::TooHigh) => format!(
            "Sentences too long (avg {:.1} words, target {:.0}-{:.0}). \
             Break into shorter independent clauses.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("sentence_length_mean", Direction::TooLow) => format!(
            "Sentences too short (avg {:.1} words, target {:.0}-{:.0}). \
             Let sentences run longer; combine clauses.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("sentence_length_variance", Direction::TooLow) => format!(
            "Sentence length too uniform (var {:.1}, target {:.1}-{:.1}). \
             Vary rhythm: mix short and long sentences.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("sentence_length_variance", Direction::TooHigh) => format!(
            "Sentence length varies too wildly (var {:.1}, target {:.1}-{:.1}). \
             Moderate the extremes.",
            dev.value, dev.target_min, dev.target_max
        ),

        // Syntactic complexity
        ("subordination_ratio", Direction::TooHigh) => format!(
            "Too many subordinate clauses ({:.3}, target {:.3}-{:.3}). \
             Flatten. Replace because/although/when with parataxis: \
             semicolons, periods, 'and.'",
            dev.value, dev.target_min, dev.target_max
        ),
        ("subordination_ratio", Direction::TooLow) => format!(
            "Not enough syntactic complexity ({:.3}, target {:.3}-{:.3}). \
             Add subordinate clauses for hierarchical structure.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("mean_dependency_distance", Direction::TooHigh) => format!(
            "Syntactic distance too high ({:.1}, target {:.1}-{:.1}). \
             Keep related words closer together.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("mean_dependency_distance", Direction::TooLow) => format!(
            "Syntactic distance too low ({:.1}, target {:.1}-{:.1}). \
             Allow more complex constructions.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("clause_count_per_sentence", Direction::TooHigh) => format!(
            "Too many clauses per sentence ({:.1}, target {:.1}-{:.1}). \
             Simplify sentence structure.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("clause_count_per_sentence", Direction::TooLow) => format!(
            "Too few clauses per sentence ({:.1}, target {:.1}-{:.1}). \
             Build more complex, multi-clause sentences.",
            dev.value, dev.target_min, dev.target_max
        ),

        // Vocabulary
        ("ttr", Direction::TooLow) => format!(
            "Vocabulary too repetitive (TTR {:.3}, target {:.3}-{:.3}). \
             Use more varied word choices.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("ttr", Direction::TooHigh) => format!(
            "Vocabulary too scattered (TTR {:.3}, target {:.3}-{:.3}). \
             Allow deliberate repetition for cohesion and rhythm.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("hapax_ratio", Direction::TooLow) => format!(
            "Not enough unique words (hapax {:.3}, target {:.3}-{:.3}). \
             Introduce more one-off words.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("hapax_ratio", Direction::TooHigh) => format!(
            "Too many one-off words (hapax {:.3}, target {:.3}-{:.3}). \
             Repeat key terms for cohesion.",
            dev.value, dev.target_min, dev.target_max
        ),

        // Punctuation
        ("semicolons_per_sentence", Direction::TooLow) => format!(
            "Use more semicolons ({:.2}/sent, target {:.2}-{:.2}). \
             Connect independent clauses with semicolons.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("semicolons_per_sentence", Direction::TooHigh) => format!(
            "Too many semicolons ({:.2}/sent, target {:.2}-{:.2}). \
             Use periods or commas instead.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("commas_per_sentence", Direction::TooLow) => format!(
            "Not enough commas ({:.1}/sent, target {:.1}-{:.1}). \
             Add comma-separated phrases or serial constructions.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("commas_per_sentence", Direction::TooHigh) => format!(
            "Too many commas ({:.1}/sent, target {:.1}-{:.1}). \
             Simplify; remove unnecessary pauses.",
            dev.value, dev.target_min, dev.target_max
        ),

        // Rhythm
        ("mean_syllables_per_word", Direction::TooHigh) => format!(
            "Words too long ({:.2} syl/word, target {:.2}-{:.2}). \
             Prefer shorter, Anglo-Saxon-derived words.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("mean_syllables_per_word", Direction::TooLow) => format!(
            "Words too short ({:.2} syl/word, target {:.2}-{:.2}). \
             Use more polysyllabic, precise vocabulary.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("sentence_rhythm_variance", Direction::TooLow) => format!(
            "Rhythm too flat (CV {:.3}, target {:.3}-{:.3}). \
             Vary syllable density across sentences.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("sentence_rhythm_variance", Direction::TooHigh) => format!(
            "Rhythm too erratic (CV {:.3}, target {:.3}-{:.3}). \
             Smooth syllable density transitions.",
            dev.value, dev.target_min, dev.target_max
        ),

        // Lexical density
        ("lexical_density", Direction::TooHigh) => format!(
            "Too content-heavy ({:.3}, target {:.3}-{:.3}). \
             Add function words; let the prose breathe.",
            dev.value, dev.target_min, dev.target_max
        ),
        ("lexical_density", Direction::TooLow) => format!(
            "Too many function words ({:.3}, target {:.3}-{:.3}). \
             Tighten prose; more nouns, verbs, adjectives.",
            dev.value, dev.target_min, dev.target_max
        ),

        // Generic fallback
        (name, _) => format!(
            "{} is {} ({:.3}, target {:.3}-{:.3}).",
            name, dir, dev.value, dev.target_min, dev.target_max
        ),
    }
}

// ---------------------------------------------------------------------------
// Stylometric Revisor
// ---------------------------------------------------------------------------

/// Revises paragraphs using a measure-compare-revise loop.
/// No LoRAs needed; uses Claude with specific stylometric feedback
/// until the paragraph converges on the register's target profile.
pub struct StylometricRevisor {
    harness: Arc<Harness>,
    profiles: RegisterProfiles,
    config: StylometricConfig,
}

impl StylometricRevisor {
    pub fn new(
        harness: Arc<Harness>,
        profiles: RegisterProfiles,
        config: StylometricConfig,
    ) -> Self {
        Self {
            harness,
            profiles,
            config,
        }
    }

    /// Revise a paragraph to match its register's stylometric profile.
    /// Returns the revised text and convergence info.
    ///
    /// Returns None if no profile exists for the register (skip).
    pub async fn revise_paragraph(
        &self,
        text: &str,
        register: &str,
    ) -> Result<Option<RevisionResult>, HollerError> {
        let profile = match self.profiles.get(register) {
            Some(p) => p,
            None => {
                debug!(register = register, "no stylometric profile, skipping");
                return Ok(None);
            }
        };

        let mut current_text = text.to_string();

        for iteration in 0..self.config.max_iterations {
            // Measure
            let measured = measure_features(&current_text, &self.config.python_command).await?;

            // Compare
            let comparison = compare_to_profile(&measured, profile);

            info!(
                iteration = iteration,
                score = format!("{:.2}", comparison.score),
                deviations = comparison.deviations.len(),
                register = register,
                "stylometric check"
            );

            if comparison.within_bounds || comparison.score >= self.config.convergence_threshold {
                return Ok(Some(RevisionResult {
                    text: current_text,
                    iterations: iteration + 1,
                    final_score: comparison.score,
                    converged: comparison.within_bounds
                        || comparison.score >= self.config.convergence_threshold,
                }));
            }

            // Generate feedback and revise
            let feedback = generate_feedback(&comparison.deviations);

            debug!(feedback = feedback.as_str(), "revision feedback");

            current_text = self
                .revise_with_feedback(&current_text, register, &feedback)
                .await?;
        }

        // Final measurement after max iterations
        let final_measured = measure_features(&current_text, &self.config.python_command).await?;
        let final_comparison = compare_to_profile(&final_measured, profile);

        warn!(
            register = register,
            score = format!("{:.2}", final_comparison.score),
            "max iterations reached"
        );

        Ok(Some(RevisionResult {
            text: current_text,
            iterations: self.config.max_iterations,
            final_score: final_comparison.score,
            converged: false,
        }))
    }

    async fn revise_with_feedback(
        &self,
        text: &str,
        register: &str,
        feedback: &str,
    ) -> Result<String, HollerError> {
        let system_prompt = rev_prompts::stylometric_revision_system(register);

        let user_message = format!("PARAGRAPH:\n{}\n\n{}", text, feedback);

        let request = CompletionRequest {
            model: self.config.author_model.clone(),
            system_prompt: Some(system_prompt),
            messages: vec![Message {
                role: Role::User,
                content: user_message,
            }],
            temperature: 0.6,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 512,
            lora_adapter: None,
            effort: Some("high".into()),
        };

        let call_context = CallContext {
            stage: "Revision".to_string(),
            module: "stylometric_revision".to_string(),
        };

        let response = self.harness.complete(&request, &call_context).await?;
        Ok(response.text.trim().to_string())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_profile() -> RegisterProfile {
        let mut targets = HashMap::new();
        targets.insert(
            "sentence_length_mean".to_string(),
            FeatureTarget {
                min: 5.0,
                max: 12.0,
            },
        );
        targets.insert(
            "subordination_ratio".to_string(),
            FeatureTarget {
                min: 0.0,
                max: 0.10,
            },
        );
        targets.insert(
            "commas_per_sentence".to_string(),
            FeatureTarget { min: 1.0, max: 3.0 },
        );
        RegisterProfile {
            name: "sparse".to_string(),
            targets,
        }
    }

    #[test]
    fn comparison_all_in_bounds() {
        let profile = sample_profile();
        let measured = MeasuredFeatures {
            features: HashMap::from([
                ("sentence_length_mean".to_string(), 8.0),
                ("subordination_ratio".to_string(), 0.05),
                ("commas_per_sentence".to_string(), 2.0),
            ]),
        };

        let result = compare_to_profile(&measured, &profile);
        assert!(result.within_bounds);
        assert!(result.deviations.is_empty());
        assert!((result.score - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn comparison_detects_deviations() {
        let profile = sample_profile();
        let measured = MeasuredFeatures {
            features: HashMap::from([
                ("sentence_length_mean".to_string(), 25.0), // too high
                ("subordination_ratio".to_string(), 0.05),  // ok
                ("commas_per_sentence".to_string(), 0.2),   // too low
            ]),
        };

        let result = compare_to_profile(&measured, &profile);
        assert!(!result.within_bounds);
        assert_eq!(result.deviations.len(), 2);
        assert!((result.score - 1.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn comparison_ignores_unmeasured_features() {
        let profile = sample_profile();
        let measured = MeasuredFeatures {
            features: HashMap::from([("sentence_length_mean".to_string(), 8.0)]),
        };

        let result = compare_to_profile(&measured, &profile);
        // Only 1 feature checked, and it's in bounds
        assert_eq!(result.score, 1.0);
    }

    #[test]
    fn feedback_is_actionable() {
        let deviations = vec![
            FeatureDeviation {
                feature: "subordination_ratio".to_string(),
                value: 0.35,
                target_min: 0.0,
                target_max: 0.10,
                direction: Direction::TooHigh,
            },
            FeatureDeviation {
                feature: "semicolons_per_sentence".to_string(),
                value: 0.0,
                target_min: 0.1,
                target_max: 0.3,
                direction: Direction::TooLow,
            },
        ];

        let feedback = generate_feedback(&deviations);
        assert!(feedback.contains("subordinate clauses"));
        assert!(feedback.contains("semicolons"));
        assert!(feedback.contains("parataxis"));
    }

    #[test]
    fn empty_deviations_produce_no_feedback() {
        let feedback = generate_feedback(&[]);
        assert!(feedback.is_empty());
    }

    #[test]
    fn profiles_round_trip_ron() {
        let mut profiles = HashMap::new();
        let mut targets = HashMap::new();
        targets.insert(
            "sentence_length_mean".to_string(),
            FeatureTarget {
                min: 5.0,
                max: 12.0,
            },
        );
        profiles.insert(
            "sparse".to_string(),
            RegisterProfile {
                name: "sparse".to_string(),
                targets,
            },
        );
        let rp = RegisterProfiles { profiles };

        let pretty = ron::ser::PrettyConfig::default()
            .struct_names(true)
            .enumerate_arrays(true);
        let serialized = ron::ser::to_string_pretty(&rp, pretty).unwrap();
        let deserialized: RegisterProfiles = ron::from_str(&serialized).unwrap();

        assert!(deserialized.get("sparse").is_some());
        let t = &deserialized.get("sparse").unwrap().targets["sentence_length_mean"];
        assert!((t.min - 5.0).abs() < f64::EPSILON);
        assert!((t.max - 12.0).abs() < f64::EPSILON);
    }
}
