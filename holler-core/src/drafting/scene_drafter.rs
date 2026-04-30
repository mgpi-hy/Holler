use std::sync::Arc;

use chrono::Utc;
use tracing::{info, warn};

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::ledger::Ledger;
use crate::types::{
    Annotations, MotifId, ParagraphId, ParagraphRecord, ThreadId, Version, VersionSource,
};

use super::context::{ParagraphContext, SceneContext};
use super::prompts;
use super::types::{DraftedParagraph, DraftingConfig, ParagraphPlan, ScenePlan};

/// Handles scene planning and individual paragraph drafting.
/// Does NOT handle dialogue; that's DialogueDrafter's job.
pub struct SceneDrafter {
    harness: Arc<Harness>,
    config: DraftingConfig,
}

impl SceneDrafter {
    pub fn new(harness: Arc<Harness>, config: DraftingConfig) -> Self {
        Self { harness, config }
    }

    /// Ask Opus to plan the paragraph breakdown for a scene.
    /// Returns a ScenePlan with per-paragraph instructions and thread/motif assignments.
    pub async fn plan_scene(&self, scene_ctx: &SceneContext) -> Result<ScenePlan, HollerError> {
        let system_prompt = prompts::build_planning_prompt(scene_ctx);
        let user_message = prompts::build_planning_user_message(scene_ctx);

        let request = CompletionRequest {
            model: self.config.author_model.clone(),
            system_prompt: Some(system_prompt),
            messages: vec![Message {
                role: Role::User,
                content: user_message,
            }],
            temperature: 0.4,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 2048,
            lora_adapter: None,
            effort: Some("high".into()),
        };

        let call_context = CallContext {
            stage: "Drafting".to_string(),
            module: format!("plan_scene[{}]", scene_ctx.scene.id),
        };

        let response = self.harness.complete(&request, &call_context).await?;

        match parse_scene_plan(&response.text, scene_ctx) {
            Ok(plan) => {
                info!(
                    scene = %scene_ctx.scene.id,
                    paragraphs = plan.paragraph_plans.len(),
                    "scene plan generated"
                );
                Ok(plan)
            }
            Err(e) => {
                warn!(
                    scene = %scene_ctx.scene.id,
                    error = %e,
                    "failed to parse scene plan, using fallback"
                );
                Ok(fallback_scene_plan(scene_ctx))
            }
        }
    }

    /// Draft a single narrative paragraph using Opus.
    pub async fn draft_paragraph(
        &self,
        scene_ctx: &SceneContext,
        para_ctx: &ParagraphContext,
        ledger: &Ledger,
    ) -> Result<DraftedParagraph, HollerError> {
        let system_prompt = prompts::build_drafting_prompt(
            scene_ctx,
            ledger,
            self.config.register_profiles.as_deref(),
        );
        let user_message = prompts::build_drafting_user_message(scene_ctx, para_ctx);

        let request = CompletionRequest {
            model: self.config.author_model.clone(),
            system_prompt: Some(system_prompt),
            messages: vec![Message {
                role: Role::User,
                content: user_message,
            }],
            temperature: 0.7,
            top_k: None,
            top_p: None,
            repetition_penalty: Some(1.1),
            // Per-paragraph drafting. 512 was truncating dense paragraphs
            // (200+ words ≈ 280+ output tokens) mid-sentence, leaving
            // paragraphs ending with a trailing comma. 1024 gives slack.
            max_tokens: 1024,
            lora_adapter: None,
            effort: None, // drafting: medium
        };

        let call_context = CallContext {
            stage: "Drafting".to_string(),
            module: format!(
                "draft_para[{}/{}]",
                scene_ctx.scene.id,
                para_ctx.paragraph_index + 1
            ),
        };

        let response = self.harness.complete(&request, &call_context).await?;

        let record = ParagraphRecord {
            id: ParagraphId::new(),
            scene_id: scene_ctx.scene.id.clone(),
            register: para_ctx.plan.register.clone(),
            is_dialogue: para_ctx.plan.is_dialogue,
            is_disposable: false,
            annotations: Annotations {
                foreshadowing: para_ctx.plan.active_threads.clone(),
                motifs: para_ctx.plan.active_motifs.clone(),
                purpose: para_ctx.plan.purpose.clone(),
            },
            versions: vec![Version {
                number: 1,
                text: response.text.trim().to_string(),
                source: VersionSource::Drafted,
                timestamp: Utc::now(),
            }],
            current_version: 1,
        };

        Ok(DraftedParagraph {
            record,
            plan: para_ctx.plan.clone(),
        })
    }
}

// ---------------------------------------------------------------------------
// Scene plan parsing
// ---------------------------------------------------------------------------

/// Parse Opus's JSON response into a ScenePlan.
fn parse_scene_plan(text: &str, ctx: &SceneContext) -> Result<ScenePlan, HollerError> {
    // Try to find a JSON array in the response
    let json_text = extract_json_array(text).ok_or_else(|| {
        HollerError::Pipeline("no JSON array found in scene plan response".to_string())
    })?;

    let values: Vec<serde_json::Value> = serde_json::from_str(json_text)
        .map_err(|e| HollerError::Pipeline(format!("invalid JSON in scene plan: {}", e)))?;

    if values.is_empty() {
        return Err(HollerError::Pipeline("empty scene plan".to_string()));
    }

    let mut plans = Vec::with_capacity(values.len());
    for (i, val) in values.iter().enumerate() {
        let purpose = val
            .get("purpose")
            .and_then(|v| v.as_str())
            .unwrap_or("continue the scene")
            .to_string();

        let is_dialogue = val
            .get("is_dialogue")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let active_threads: Vec<ThreadId> = val
            .get("active_threads")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ThreadId::from))
                    .collect()
            })
            .unwrap_or_default();

        let active_motifs: Vec<MotifId> = val
            .get("active_motifs")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(MotifId::from))
                    .collect()
            })
            .unwrap_or_default();

        let instruction = val
            .get("instruction")
            .and_then(|v| v.as_str())
            .unwrap_or("Write this paragraph.")
            .to_string();

        let delta = val
            .get("delta")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        plans.push(ParagraphPlan {
            index: i,
            purpose,
            register: ctx.scene.register.clone(),
            is_dialogue,
            active_threads,
            active_motifs,
            instruction,
            delta,
        });
    }

    Ok(ScenePlan {
        scene_id: ctx.scene.id.clone(),
        paragraph_plans: plans,
        dialogue_segments: Vec::new(), // populated later by DialogueDrafter
    })
}

/// Extract a JSON array from text that may have surrounding prose.
fn extract_json_array(text: &str) -> Option<&str> {
    let start = text.find('[')?;
    // Find the matching closing bracket
    let mut depth = 0;
    for (i, ch) in text[start..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..=start + i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Generate a fallback plan when Opus's response can't be parsed.
/// Creates `estimated_paragraphs` generic plans with evenly distributed
/// thread and motif assignments.
fn fallback_scene_plan(ctx: &SceneContext) -> ScenePlan {
    let count = ctx.scene.estimated_paragraphs.max(1) as usize;
    let mut plans = Vec::with_capacity(count);

    for i in 0..count {
        // Distribute threads evenly: assign each thread to ~2 paragraphs
        let active_threads: Vec<ThreadId> = ctx
            .threads
            .iter()
            .enumerate()
            .filter(|(tidx, _)| {
                if ctx.threads.is_empty() {
                    return false;
                }
                // Spread threads across paragraphs using modular arithmetic
                let paragraphs_per_thread = (count / ctx.threads.len().max(1)).max(1);
                (i + tidx) % paragraphs_per_thread == 0
            })
            .map(|(_, t)| t.id.clone())
            .collect();

        // Distribute motifs similarly
        let active_motifs: Vec<MotifId> = ctx
            .motifs
            .iter()
            .enumerate()
            .filter(|(midx, _)| {
                if ctx.motifs.is_empty() {
                    return false;
                }
                let paragraphs_per_motif = (count / ctx.motifs.len().max(1)).max(1);
                (i + midx) % paragraphs_per_motif == 0
            })
            .map(|(_, m)| m.id.clone())
            .collect();

        plans.push(ParagraphPlan {
            index: i,
            purpose: format!("Continue the scene (paragraph {} of {})", i + 1, count),
            register: ctx.scene.register.clone(),
            is_dialogue: false,
            active_threads,
            active_motifs,
            instruction: "Write the next paragraph of the scene.".to_string(),
            delta: String::new(),
        });
    }

    ScenePlan {
        scene_id: ctx.scene.id.clone(),
        paragraph_plans: plans,
        dialogue_segments: Vec::new(),
    }
}

#[cfg(test)]
mod plan_parsing_tests {
    use super::*;

    #[test]
    fn extract_json_array_from_clean_response() {
        let text = r#"[{"index": 0, "purpose": "open"}]"#;
        let result = extract_json_array(text);
        assert!(result.is_some());
        assert!(result.unwrap().starts_with('['));
    }

    #[test]
    fn extract_json_array_from_wrapped_response() {
        let text = r#"Here is the plan: [{"index": 0, "purpose": "open"}] done."#;
        let result = extract_json_array(text);
        assert!(result.is_some());
        let parsed: Vec<serde_json::Value> = serde_json::from_str(result.unwrap()).unwrap();
        assert_eq!(parsed.len(), 1);
    }

    #[test]
    fn extract_json_array_nested_brackets() {
        let text = r#"[{"active_threads": ["t1", "t2"]}, {"active_threads": []}]"#;
        let result = extract_json_array(text);
        assert!(result.is_some());
        let parsed: Vec<serde_json::Value> = serde_json::from_str(result.unwrap()).unwrap();
        assert_eq!(parsed.len(), 2);
    }

    #[test]
    fn extract_json_array_no_array() {
        assert!(extract_json_array("no json here").is_none());
    }
}
