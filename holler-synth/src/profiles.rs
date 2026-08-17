//! Minimal loader for `register_profiles.ron` and formatter for stylometric prompt
//! context. Kept self-contained to avoid pulling in holler-core.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::claude::SynthError;

#[derive(Debug, Deserialize)]
pub struct FeatureTarget {
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Deserialize)]
pub struct RegisterProfile {
    pub name: String,
    pub targets: HashMap<String, FeatureTarget>,
}

#[derive(Debug, Deserialize)]
pub struct RegisterProfiles {
    pub profiles: HashMap<String, RegisterProfile>,
}

impl RegisterProfiles {
    pub fn load(path: &Path) -> Result<Self, SynthError> {
        let raw = std::fs::read_to_string(path)?;
        ron::from_str(&raw).map_err(|e| SynthError::Ron(e.to_string()))
    }
}

/// Render the stylometric targets for `register` into a prompt fragment.
/// Returns `None` if no profile exists for the register.
pub fn format_stylometric_guidance(profiles: &RegisterProfiles, register: &str) -> Option<String> {
    let profile = profiles.profiles.get(register)?;

    let picks: &[(&str, &str, &str)] = &[
        ("sentence_length_mean", "Sentence length (mean)", "words"),
        ("sentence_length_variance", "Sentence length variance", ""),
        (
            "sentence_length_min",
            "Shortest sentence (typical)",
            "words",
        ),
        ("sentence_length_max", "Longest sentence (typical)", "words"),
        ("commas_per_sentence", "Commas per sentence", ""),
        ("semicolons_per_sentence", "Semicolons per sentence", ""),
        ("dashes_per_sentence", "Dashes per sentence", ""),
        ("subordination_ratio", "Subordination ratio", ""),
        ("clause_count_per_sentence", "Clauses per sentence", ""),
        ("mean_syllables_per_word", "Mean syllables per word", ""),
        ("ttr", "Type-token ratio (vocabulary richness)", ""),
        ("lexical_density", "Lexical density", ""),
    ];

    let mut out = String::new();
    out.push_str("STYLOMETRIC TARGETS (corpus-derived for register \"");
    out.push_str(register);
    out.push_str("\"). Write prose whose measurable features land inside these ranges:\n");

    let mut any = false;
    for (key, label, unit) in picks {
        if let Some(target) = profile.targets.get(*key) {
            let midpoint = (target.min + target.max) / 2.0;
            let unit_suffix = if unit.is_empty() {
                String::new()
            } else {
                format!(" {}", unit)
            };
            out.push_str(&format!(
                "  - {}: target {:.2}{} (range {:.2} to {:.2})\n",
                label, midpoint, unit_suffix, target.min, target.max
            ));
            any = true;
        }
    }

    if !any {
        for (key, target) in profile.targets.iter().take(8) {
            let midpoint = (target.min + target.max) / 2.0;
            out.push_str(&format!(
                "  - {}: target {:.3} (range {:.3} to {:.3})\n",
                key, midpoint, target.min, target.max
            ));
        }
    }

    out.push_str(
        "These are NOT soft suggestions. They are the statistical fingerprint of the register. \
         Write sentences whose distribution converges on these numbers. \
         A paragraph that hits the targets is the register. A paragraph that does not is a different register.\n",
    );

    Some(out)
}
