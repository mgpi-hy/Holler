//! Versioned message contract shared by HOOT training and HOLLER inference.

use serde::{Deserialize, Serialize};

pub const REVISION_CONTRACT_VERSION: &str = "revision-v1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RevisionRole {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionMessage {
    pub role: RevisionRole,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RevisionEnvelope {
    pub contract_version: &'static str,
    pub system: String,
    pub user: String,
}

pub fn register_description(register: &str) -> &'static str {
    match register {
        "rhythmic" => {
            "Rhythmic register: prose with strong cadence, parallel constructions, \
             repetition as structural device, polysyndeton, staccato fragments alternating with \
             long accumulative sentences. Think literary-speculative's measured pacing, layered-density."
        }
        "spare" => {
            "Spare register: stripped-down declarative prose, short sentences, \
             concrete nouns, active verbs, minimal modification. Data and observation over \
             interpretation. Think spare-declarative compression, physical-direct prose."
        }
        "dialogue" => {
            "Dialogue register: naturalistic speech patterns, attribution integrated \
             with physical action, subtext carried by what is NOT said. Preserve all quotation \
             marks and formatting exactly. Do NOT wrap narration in quotes."
        }
        "complex" => {
            "Complex register: dense subordinate clauses, Latinate vocabulary, \
             interior consciousness, multiple embedded perspectives within single sentences. \
             Think unreliable surfaces, hard-SF's philosophical patience."
        }
        "exclamatory" => {
            "Exclamatory register: compressed impact, short sharp sentences, \
             strong verbs, emotional detonation through restraint then release. \
             Think O'Connor's grotesque precision, Tiptree's scientific devastation."
        }
        _ => "Rewrite to improve prose quality while preserving voice.",
    }
}

/// Build the fixed register contract plus an optional runtime-only constraint
/// section. Training uses `None`; runtime may append story/scene constraints.
pub fn revision_system_with_description(
    register: &str,
    description: Option<&str>,
    runtime_constraints: Option<&str>,
) -> String {
    let description = description
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| register_description(register));
    let mut prompt = format!(
        "{}\n\nRewrite the following paragraph in this register. \
         Preserve all meaning, plot content, character actions, and factual details. \
         The rewritten paragraph must be COMPLETE -- do not truncate or cut short. \
         Output ONLY the rewritten paragraph, no commentary.",
        description.trim()
    );
    if let Some(constraints) = runtime_constraints.filter(|value| !value.trim().is_empty()) {
        prompt.push_str("\n\nRUNTIME STORY CONSTRAINTS (preserve; do not mention):\n");
        prompt.push_str(constraints.trim());
    }
    prompt
}

pub fn revision_system(register: &str, runtime_constraints: Option<&str>) -> String {
    revision_system_with_description(register, None, runtime_constraints)
}

pub fn revision_envelope_with_description(
    register: &str,
    description: Option<&str>,
    input: &str,
    runtime_constraints: Option<&str>,
) -> RevisionEnvelope {
    RevisionEnvelope {
        contract_version: REVISION_CONTRACT_VERSION,
        system: revision_system_with_description(register, description, runtime_constraints),
        user: input.to_string(),
    }
}

pub fn revision_envelope(
    register: &str,
    input: &str,
    runtime_constraints: Option<&str>,
) -> RevisionEnvelope {
    revision_envelope_with_description(register, None, input, runtime_constraints)
}

pub fn training_messages_with_description(
    register: &str,
    description: Option<&str>,
    input: &str,
    target: &str,
) -> Vec<RevisionMessage> {
    let envelope = revision_envelope_with_description(register, description, input, None);
    vec![
        RevisionMessage {
            role: RevisionRole::System,
            content: envelope.system,
        },
        RevisionMessage {
            role: RevisionRole::User,
            content: envelope.user,
        },
        RevisionMessage {
            role: RevisionRole::Assistant,
            content: target.to_string(),
        },
    ]
}

pub fn training_messages(register: &str, input: &str, target: &str) -> Vec<RevisionMessage> {
    training_messages_with_description(register, None, input, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_and_runtime_share_base_envelope() {
        let runtime = revision_envelope("spare", "Draft text.", None);
        let training = training_messages("spare", "Draft text.", "Target text.");
        assert_eq!(training[0].content, runtime.system);
        assert_eq!(training[1].content, runtime.user);
        assert_eq!(training[2].role, RevisionRole::Assistant);
    }

    #[test]
    fn runtime_constraints_are_delimited_after_common_base() {
        let base = revision_envelope("spare", "Draft text.", None);
        let constrained = revision_envelope("spare", "Draft text.", Some("Keep the door locked."));
        assert!(constrained.system.starts_with(&base.system));
        assert!(constrained.system.contains("RUNTIME STORY CONSTRAINTS"));
        assert_eq!(constrained.user, base.user);
    }

    #[test]
    fn discovered_register_description_overrides_legacy_fallback() {
        let description = "High clause depth with restrained punctuation.";
        let runtime = revision_envelope_with_description(
            "dynamic-register",
            Some(description),
            "Draft text.",
            None,
        );
        let training = training_messages_with_description(
            "dynamic-register",
            Some(description),
            "Draft text.",
            "Target text.",
        );
        assert!(runtime.system.starts_with(description));
        assert_eq!(training[0].content, runtime.system);
        assert_eq!(training[1].content, runtime.user);
    }

    #[test]
    fn rust_and_python_share_the_exact_contract_fixture() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/hoot/revision-contract-v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["contract_version"], REVISION_CONTRACT_VERSION);
        for case in fixture["cases"].as_array().unwrap() {
            let register = case["register"].as_str().unwrap();
            let description = case["description"].as_str();
            let input = case["input"].as_str().unwrap();
            let target = case["target"].as_str().unwrap();
            let actual = training_messages_with_description(register, description, input, target);
            assert_eq!(serde_json::to_value(actual).unwrap(), case["messages"]);
        }
    }
}
