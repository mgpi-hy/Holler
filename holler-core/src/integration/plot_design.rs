//! PlotDesign sub-stage. Produces a PlotScaffold by four sequential
//! sub-calls: antagonist sheet, protagonist sheet, causal spine (Loom
//! fan-out), controlling idea. Runs between premise selection and
//! outline development inside the Outlining stage.
//!
//! The scaffold is frozen: once produced, it becomes non-editable
//! prefix context for every downstream call (outline development,
//! scene drafting, validators). This is Dramatron's plan-before-prose
//! discipline, adapted to HOLLER's scene-level pipeline.

use std::sync::Arc;

use tracing::info;

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::loom::{Loom, Selector};
use crate::prompts::outlining as prompts;
use crate::types::{ModelId, PlotScaffold, SceneRole, SpineNode};

/// Run the four-sub-call PlotDesign sequence. Returns a populated
/// PlotScaffold or an error if any sub-call's output cannot be parsed.
pub async fn run_plot_design(
    premise: &str,
    harness: Arc<Harness>,
    selector: Arc<dyn Selector>,
    author_model: &ModelId,
    spine_candidates: usize,
) -> Result<PlotScaffold, HollerError> {
    info!("PlotDesign: antagonist sheet");
    let antagonist = antagonist_sheet(premise, &harness, author_model).await?;

    info!(
        antagonist_name = %antagonist.name,
        "PlotDesign: protagonist sheet"
    );
    let protagonist = protagonist_sheet(premise, &antagonist, &harness, author_model).await?;

    info!(
        protagonist_name = %protagonist.name,
        "PlotDesign: causal spine (Loom fan-out)"
    );
    let spine = causal_spine(
        premise,
        &antagonist,
        &protagonist,
        Arc::clone(&harness),
        selector,
        author_model,
        spine_candidates,
    )
    .await?;

    info!("PlotDesign: controlling idea");
    let theme = controlling_idea(
        premise,
        &antagonist,
        &protagonist,
        &spine,
        &harness,
        author_model,
    )
    .await?;
    info!(
        irreversibility = %theme.irreversibility_test,
        "PlotDesign: irreversibility test captured for PlotCheck"
    );

    let scaffold = PlotScaffold {
        controlling_idea: theme.controlling_idea,
        forced_choice: theme.forced_choice,
        antagonist_name: antagonist.name,
        antagonist_incompatibility: antagonist.incompatibility,
        protagonist_name: protagonist.name,
        protagonist_misbelief: protagonist.misbelief,
        causal_spine: spine,
        irreversibility_test: theme.irreversibility_test,
    };

    info!(
        controlling_idea = %scaffold.controlling_idea,
        forced_choice = %scaffold.forced_choice,
        spine_nodes = scaffold.causal_spine.len(),
        "PlotDesign complete"
    );

    Ok(scaffold)
}

// --- Internal data types for each sub-call's parsed output ---

struct AntagonistSheet {
    name: String,
    desire_surface: String,
    plan: String,
    collision: String,
    incompatibility: String,
    belief_about_protagonist: String,
}

struct ProtagonistSheet {
    name: String,
    desire_surface: String,
    need_buried: String,
    misbelief: String,
    ghost: String,
    antagonist_exploits: String,
}

struct ControllingIdeaSheet {
    controlling_idea: String,
    forced_choice: String,
    irreversibility_test: String,
}

// --- Sub-call 1: antagonist ---

async fn antagonist_sheet(
    premise: &str,
    harness: &Harness,
    author_model: &ModelId,
) -> Result<AntagonistSheet, HollerError> {
    let request = CompletionRequest {
        model: author_model.clone(),
        system_prompt: Some(prompts::ANTAGONIST_SHEET_SYSTEM.to_string()),
        messages: vec![Message {
            role: Role::User,
            content: format!("Premise: {}", premise),
        }],
        temperature: 0.7,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        max_tokens: 1024,
        lora_adapter: None,
        effort: Some("high".into()),
    };

    let call_context = CallContext {
        stage: "Outlining".to_string(),
        module: "plot_design/antagonist".to_string(),
    };

    let response = harness.complete(&request, &call_context).await?;
    parse_antagonist(&response.text)
}

fn parse_antagonist(text: &str) -> Result<AntagonistSheet, HollerError> {
    let json_text = extract_json_object(text).unwrap_or(text);
    let value: serde_json::Value = serde_json::from_str(json_text)
        .map_err(|e| HollerError::Pipeline(format!("could not parse antagonist sheet: {}", e)))?;

    let name = require_str(&value, "antagonist_name")?;
    let desire_surface = require_str(&value, "desire_surface")?;
    let plan = require_str(&value, "plan")?;
    let collision = require_str(&value, "collision")?;
    let incompatibility = require_str(&value, "incompatibility")?;
    let belief_about_protagonist = require_str(&value, "belief_about_protagonist")?;

    Ok(AntagonistSheet {
        name,
        desire_surface,
        plan,
        collision,
        incompatibility,
        belief_about_protagonist,
    })
}

// --- Sub-call 2: protagonist ---

async fn protagonist_sheet(
    premise: &str,
    antagonist: &AntagonistSheet,
    harness: &Harness,
    author_model: &ModelId,
) -> Result<ProtagonistSheet, HollerError> {
    let user_content = format!(
        "Premise: {}\n\n\
         ANTAGONIST (frozen):\n\
         name: {}\n\
         desire_surface: {}\n\
         plan: {}\n\
         collision: {}\n\
         incompatibility: {}\n\
         belief_about_protagonist: {}\n\n\
         Design the protagonist whose misbelief makes this antagonist's plan effective.",
        premise,
        antagonist.name,
        antagonist.desire_surface,
        antagonist.plan,
        antagonist.collision,
        antagonist.incompatibility,
        antagonist.belief_about_protagonist,
    );

    let request = CompletionRequest {
        model: author_model.clone(),
        system_prompt: Some(prompts::PROTAGONIST_SHEET_SYSTEM.to_string()),
        messages: vec![Message {
            role: Role::User,
            content: user_content,
        }],
        temperature: 0.7,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        max_tokens: 1024,
        lora_adapter: None,
        effort: Some("high".into()),
    };

    let call_context = CallContext {
        stage: "Outlining".to_string(),
        module: "plot_design/protagonist".to_string(),
    };

    let response = harness.complete(&request, &call_context).await?;
    parse_protagonist(&response.text)
}

fn parse_protagonist(text: &str) -> Result<ProtagonistSheet, HollerError> {
    let json_text = extract_json_object(text).unwrap_or(text);
    let value: serde_json::Value = serde_json::from_str(json_text)
        .map_err(|e| HollerError::Pipeline(format!("could not parse protagonist sheet: {}", e)))?;

    let name = require_str(&value, "protagonist_name")?;
    let desire_surface = require_str(&value, "desire_surface")?;
    let need_buried = require_str(&value, "need_buried")?;
    let misbelief = require_str(&value, "misbelief")?;
    let ghost = require_str(&value, "ghost")?;
    let antagonist_exploits = require_str(&value, "antagonist_exploits")?;

    Ok(ProtagonistSheet {
        name,
        desire_surface,
        need_buried,
        misbelief,
        ghost,
        antagonist_exploits,
    })
}

// --- Sub-call 3: causal spine (Loom fan-out) ---

async fn causal_spine(
    premise: &str,
    antagonist: &AntagonistSheet,
    protagonist: &ProtagonistSheet,
    harness: Arc<Harness>,
    selector: Arc<dyn Selector>,
    author_model: &ModelId,
    candidates: usize,
) -> Result<Vec<SpineNode>, HollerError> {
    let user_content = format!(
        "Premise: {}\n\n\
         PROTAGONIST (frozen):\n\
         name: {}\n\
         misbelief: {}\n\
         desire_surface: {}\n\
         need_buried: {}\n\
         ghost: {}\n\n\
         ANTAGONIST (frozen):\n\
         name: {}\n\
         plan: {}\n\
         incompatibility: {}\n\
         exploits protagonist via: {}\n\n\
         Design the six-scene causal spine. The MIDPOINT must be caused by the \
         protagonist's misbelief. The CRISIS must state the binary. The CLIMAX \
         must be a physical action that cannot be undone.",
        premise,
        protagonist.name,
        protagonist.misbelief,
        protagonist.desire_surface,
        protagonist.need_buried,
        protagonist.ghost,
        antagonist.name,
        antagonist.plan,
        antagonist.incompatibility,
        protagonist.antagonist_exploits,
    );

    let request = CompletionRequest {
        model: author_model.clone(),
        system_prompt: Some(prompts::CAUSAL_SPINE_SYSTEM.to_string()),
        messages: vec![Message {
            role: Role::User,
            content: user_content,
        }],
        temperature: 0.8,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        max_tokens: 2048,
        lora_adapter: None,
        effort: Some("high".into()),
    };

    let call_context = CallContext {
        stage: "Outlining".to_string(),
        module: "plot_design/causal_spine".to_string(),
    };

    // Loom fan-out: generate N candidate spines, select best.
    let loom = Loom::new(harness, selector);
    let result = loom
        .weave(
            &request,
            candidates,
            prompts::CAUSAL_SPINE_SELECTION_CONTEXT,
            &call_context,
        )
        .await?;

    parse_causal_spine(&result.selected)
}

fn parse_causal_spine(text: &str) -> Result<Vec<SpineNode>, HollerError> {
    let json_text = extract_json_object(text).unwrap_or(text);
    let value: serde_json::Value = serde_json::from_str(json_text)
        .map_err(|e| HollerError::Pipeline(format!("could not parse causal spine: {}", e)))?;

    let arr = value
        .get("causal_spine")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            HollerError::Pipeline("causal_spine field missing or not an array".to_string())
        })?;

    let mut nodes = Vec::new();
    for n in arr {
        let role_str = n
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| HollerError::Pipeline("spine node missing role".to_string()))?;
        let role = match role_str.to_lowercase().as_str() {
            "inciting" => SceneRole::Inciting,
            "complication" => SceneRole::Complication,
            "midpoint" => SceneRole::Midpoint,
            "crisis" => SceneRole::Crisis,
            "climax" => SceneRole::Climax,
            "resolution" => SceneRole::Resolution,
            other => {
                return Err(HollerError::Pipeline(format!(
                    "unknown spine role: {}",
                    other
                )));
            }
        };
        let summary = n
            .get("summary")
            .and_then(|v| v.as_str())
            .ok_or_else(|| HollerError::Pipeline("spine node missing summary".to_string()))?
            .to_string();
        let causal_connector_to_next = n
            .get("causal_connector_to_next")
            .and_then(|v| v.as_str())
            .and_then(|s| match s.to_lowercase().as_str() {
                "therefore" => Some(crate::types::CausalConnector::Therefore),
                "but" => Some(crate::types::CausalConnector::But),
                _ => None,
            });

        nodes.push(SpineNode {
            role,
            summary,
            causal_connector_to_next,
        });
    }

    if nodes.len() < 5 {
        return Err(HollerError::Pipeline(format!(
            "causal spine has only {} nodes; expected 5-6",
            nodes.len()
        )));
    }

    Ok(nodes)
}

// --- Sub-call 4: controlling idea ---

async fn controlling_idea(
    premise: &str,
    antagonist: &AntagonistSheet,
    protagonist: &ProtagonistSheet,
    spine: &[SpineNode],
    harness: &Harness,
    author_model: &ModelId,
) -> Result<ControllingIdeaSheet, HollerError> {
    let mut spine_summary = String::new();
    for n in spine {
        spine_summary.push_str(&format!("- {:?}: {}\n", n.role, n.summary));
    }

    let user_content = format!(
        "Premise: {}\n\n\
         PROTAGONIST desire_surface: {}\n\
         PROTAGONIST need_buried: {}\n\
         ANTAGONIST incompatibility: {}\n\n\
         CAUSAL SPINE:\n{}\n\
         Name the controlling idea. State the forced choice the climax dramatizes.",
        premise,
        protagonist.desire_surface,
        protagonist.need_buried,
        antagonist.incompatibility,
        spine_summary,
    );

    let request = CompletionRequest {
        model: author_model.clone(),
        system_prompt: Some(prompts::CONTROLLING_IDEA_SYSTEM.to_string()),
        messages: vec![Message {
            role: Role::User,
            content: user_content,
        }],
        temperature: 0.5,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        max_tokens: 512,
        lora_adapter: None,
        effort: Some("high".into()),
    };

    let call_context = CallContext {
        stage: "Outlining".to_string(),
        module: "plot_design/controlling_idea".to_string(),
    };

    let response = harness.complete(&request, &call_context).await?;
    parse_controlling_idea(&response.text)
}

fn parse_controlling_idea(text: &str) -> Result<ControllingIdeaSheet, HollerError> {
    let json_text = extract_json_object(text).unwrap_or(text);
    let value: serde_json::Value = serde_json::from_str(json_text)
        .map_err(|e| HollerError::Pipeline(format!("could not parse controlling idea: {}", e)))?;

    let controlling_idea = require_str(&value, "controlling_idea")?;
    let forced_choice = require_str(&value, "forced_choice")?;
    let irreversibility_test = require_str(&value, "irreversibility_test")?;

    Ok(ControllingIdeaSheet {
        controlling_idea,
        forced_choice,
        irreversibility_test,
    })
}

// --- Helpers ---

fn require_str(value: &serde_json::Value, field: &str) -> Result<String, HollerError> {
    value
        .get(field)
        .and_then(|v| v.as_str())
        .map(String::from)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            HollerError::Pipeline(format!("required field '{}' missing or empty", field))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_antagonist_accepts_complete_json() {
        let json = r#"{
            "antagonist_name": "Hollis Treadwell",
            "desire_surface": "keep his salvage yard running",
            "plan": "sell only to men he knows by family name",
            "collision": "the part Dara's late husband's engine needs belongs to Hollis",
            "incompatibility": "Hollis's procedural rule and Dara's gender cannot both be honored",
            "belief_about_protagonist": "she's here to prove something rather than to fix a car"
        }"#;
        let result = parse_antagonist(json).unwrap();
        assert_eq!(result.name, "Hollis Treadwell");
        assert!(!result.incompatibility.is_empty());
    }

    #[test]
    fn parse_antagonist_rejects_missing_field() {
        let json = r#"{
            "antagonist_name": "Hollis",
            "desire_surface": "x",
            "plan": "y"
        }"#;
        assert!(parse_antagonist(json).is_err());
    }

    #[test]
    fn parse_causal_spine_accepts_six_nodes() {
        let json = r#"{
            "causal_spine": [
                {"role": "Inciting", "summary": "a", "causal_connector_to_next": "therefore"},
                {"role": "Complication", "summary": "b", "causal_connector_to_next": "but"},
                {"role": "Midpoint", "summary": "c (caused by misbelief)", "causal_connector_to_next": "therefore"},
                {"role": "Crisis", "summary": "d (binary)", "causal_connector_to_next": "therefore"},
                {"role": "Climax", "summary": "e (irreversible action)", "causal_connector_to_next": "therefore"},
                {"role": "Resolution", "summary": "f", "causal_connector_to_next": null}
            ]
        }"#;
        let spine = parse_causal_spine(json).unwrap();
        assert_eq!(spine.len(), 6);
        assert!(matches!(spine[0].role, SceneRole::Inciting));
        assert!(matches!(spine[5].role, SceneRole::Resolution));
        assert!(spine[5].causal_connector_to_next.is_none());
    }

    #[test]
    fn parse_causal_spine_rejects_too_few_nodes() {
        let json = r#"{
            "causal_spine": [
                {"role": "Inciting", "summary": "a"},
                {"role": "Climax", "summary": "b"}
            ]
        }"#;
        assert!(parse_causal_spine(json).is_err());
    }
}
