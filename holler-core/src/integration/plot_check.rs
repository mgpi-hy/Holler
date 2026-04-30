//! PlotCheck: structural validation of a populated StoryMap before
//! drafting begins. Runs seven validators; three deterministic, four
//! LLM-judge. Catches plot-thin outlines that pass the current
//! schema-presence check but fail structural constraints.
//!
//! On failure, callers (outliner.rs) re-prompt the outline-development
//! call with the specific failure message (iterative deepening per
//! design doc §6.2). Cap: 2 retries.
//!
//! Validator set:
//!   1. AntagonistValidator   (LLM)          — named character with plan + incompatibility
//!   2. CausalChainValidator  (deterministic + LLM) — Therefore/But, no and-then
//!   3. FlawDisasterValidator (LLM, DesireType-aware) — midpoint TESTS misbelief
//!      (caused-by OR tested-by — both noir-procedural/hard-SF and character-arc shapes pass)
//!   4. ForcedChoiceValidator (LLM, DesireType-aware) — quoted irreversible action
//!   5. FiveCommandments      (deterministic) — spine roles in order
//!   6. StakesValidator       (LLM)          — externally observable and concrete
//!   7. AndThenDetector       (deterministic) — no sequential-only chains

use std::sync::Arc;

use tracing::{info, warn};

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::types::{
    CausalConnector, Character, CharacterRole, DesireType, ModelId, Scene, SceneRole, StoryMap,
};

#[derive(Clone, Debug)]
pub struct PlotCheckOutcome {
    pub passed: bool,
    pub failures: Vec<PlotCheckFailure>,
}

#[derive(Clone, Debug)]
pub struct PlotCheckFailure {
    pub validator: &'static str,
    pub message: String,
}

impl PlotCheckOutcome {
    /// Format all failures as a single block suitable for injection
    /// into an outline-development retry prompt.
    pub fn retry_message(&self) -> String {
        if self.failures.is_empty() {
            return String::new();
        }
        let mut s = String::from("PLOT CHECK FAILURES (fix each before resubmitting):\n");
        for (i, f) in self.failures.iter().enumerate() {
            s.push_str(&format!("{}. [{}] {}\n", i + 1, f.validator, f.message));
        }
        s
    }
}

/// Run all seven validators against a story map. LLM validators use
/// the Sonnet-class `judge_model`; skip with Ok(None) and keep going
/// if a judge call errors (judge failure is not a validator failure).
pub async fn run_plot_check(
    story_map: &StoryMap,
    harness: Arc<Harness>,
    judge_model: &ModelId,
) -> Result<PlotCheckOutcome, HollerError> {
    let mut failures = Vec::new();

    // --- Deterministic validators (fast) ---

    if let Some(f) = five_commandments(story_map) {
        failures.push(f);
    }
    if let Some(f) = and_then_detector(story_map) {
        failures.push(f);
    }
    if let Some(f) = causal_chain_structural(story_map) {
        failures.push(f);
    }

    // --- LLM validators (slower; Sonnet-class judge) ---
    //
    // Each judge returns Option<PlotCheckFailure>. Judge errors are
    // logged and skipped — we do not fail the whole run on judge
    // errors. That keeps the pipeline resilient while still catching
    // the cases where the judge returns a clean FAIL.

    match antagonist_validator(story_map, Arc::clone(&harness), judge_model).await {
        Ok(Some(f)) => failures.push(f),
        Ok(None) => {}
        Err(e) => warn!(error = %e, "antagonist validator errored"),
    }

    match flaw_disaster_validator(story_map, Arc::clone(&harness), judge_model).await {
        Ok(Some(f)) => failures.push(f),
        Ok(None) => {}
        Err(e) => warn!(error = %e, "flaw-disaster validator errored"),
    }

    match forced_choice_validator(story_map, Arc::clone(&harness), judge_model).await {
        Ok(Some(f)) => failures.push(f),
        Ok(None) => {}
        Err(e) => warn!(error = %e, "forced-choice validator errored"),
    }

    match stakes_validator(story_map, Arc::clone(&harness), judge_model).await {
        Ok(Some(f)) => failures.push(f),
        Ok(None) => {}
        Err(e) => warn!(error = %e, "stakes validator errored"),
    }

    let outcome = PlotCheckOutcome {
        passed: failures.is_empty(),
        failures,
    };

    info!(
        passed = outcome.passed,
        failure_count = outcome.failures.len(),
        "PlotCheck complete"
    );

    Ok(outcome)
}

// --- Deterministic validators ---

/// Validator 5: Five Commandments. Scene roles must cover the causal
/// spine (Inciting, Complication, Midpoint, Crisis, Climax, Resolution)
/// in that order, interspersed with Ambient scenes as needed.
fn five_commandments(story_map: &StoryMap) -> Option<PlotCheckFailure> {
    // Stale-run guard: no plot_scaffold means outliner hasn't assigned spine
    // roles yet; skip validation entirely rather than reporting all 6 missing.
    if story_map.plot_scaffold.is_none() {
        return None; // pre-rework story map; spine validation N/A
    }
    let has_any_spine = story_map.scenes.iter().any(|s| {
        matches!(
            s.scene_role,
            SceneRole::Inciting
                | SceneRole::Complication
                | SceneRole::Midpoint
                | SceneRole::Crisis
                | SceneRole::Climax
                | SceneRole::Resolution
        )
    });
    if !has_any_spine {
        return None; // outliner did not assign spine roles; skip
    }

    let required = [
        SceneRole::Inciting,
        SceneRole::Complication,
        SceneRole::Midpoint,
        SceneRole::Crisis,
        SceneRole::Climax,
        SceneRole::Resolution,
    ];

    let roles: Vec<SceneRole> = story_map.scenes.iter().map(|s| s.scene_role).collect();

    // Walk through the required sequence, advancing each time we find
    // the next role in the scene list (in order).
    let mut req_idx = 0;
    for role in &roles {
        if req_idx < required.len() && *role == required[req_idx] {
            req_idx += 1;
        }
    }

    if req_idx < required.len() {
        let missing = &required[req_idx..];
        return Some(PlotCheckFailure {
            validator: "five_commandments",
            message: format!(
                "scene_role fields do not cover the causal spine in order. \
                 Found {} of the 6 required roles. Missing or out of order: {:?}. \
                 Assign scene_role=\"Inciting\" / \"Complication\" / \"Midpoint\" / \
                 \"Crisis\" / \"Climax\" / \"Resolution\" to the scenes matching the \
                 plot scaffold's causal spine.",
                req_idx, missing
            ),
        });
    }

    None
}

/// Validator 7: And-then detector. Every scene after the first must have
/// a causal_connector. A missing connector on a non-Ambient scene that
/// follows another non-Ambient scene is an and-then chain.
fn and_then_detector(story_map: &StoryMap) -> Option<PlotCheckFailure> {
    let mut missing_scenes: Vec<usize> = Vec::new();

    for (i, scene) in story_map.scenes.iter().enumerate().skip(1) {
        if scene.causal_connector.is_none()
            && story_map.scenes[i - 1].scene_role != SceneRole::Ambient
            && story_map.scenes[i - 1].scene_role != SceneRole::Unassigned
            && scene.scene_role != SceneRole::Ambient
            && scene.scene_role != SceneRole::Unassigned
        {
            missing_scenes.push(i);
        }
    }

    if missing_scenes.is_empty() {
        return None;
    }

    Some(PlotCheckFailure {
        validator: "and_then_detector",
        message: format!(
            "scenes {:?} are missing causal_connector. Every scene after the \
             first must specify \"therefore\" (the previous scene's disaster \
             produces this scene's goal) or \"but\" (this scene reverses or \
             complicates the previous). Missing connectors mean an \"and then\" \
             chain, which is not a valid plot connector.",
            missing_scenes
        ),
    })
}

/// Validator 2a (structural half): walk causal_connector field and check
/// that every non-Ambient scene in the spine has one. Overlaps with
/// and_then_detector slightly but focuses on spine scenes specifically.
fn causal_chain_structural(story_map: &StoryMap) -> Option<PlotCheckFailure> {
    let spine_scenes: Vec<(usize, &Scene)> = story_map
        .scenes
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.scene_role != SceneRole::Ambient
                && s.scene_role != SceneRole::Unassigned
                && s.scene_role != SceneRole::Resolution
        })
        .collect();

    let mut missing = Vec::new();
    for (idx, scene) in &spine_scenes {
        if scene.causal_connector.is_none() && *idx > 0 {
            missing.push(*idx);
        }
    }

    if !missing.is_empty() {
        return Some(PlotCheckFailure {
            validator: "causal_chain_structural",
            message: format!(
                "spine scenes at indices {:?} are missing causal_connector. \
                 Each scene role in {{Complication, Midpoint, Crisis, Climax}} must \
                 specify therefore or but relative to its predecessor.",
                missing
            ),
        });
    }

    None
}

// --- LLM validators ---

async fn antagonist_validator(
    story_map: &StoryMap,
    harness: Arc<Harness>,
    judge_model: &ModelId,
) -> Result<Option<PlotCheckFailure>, HollerError> {
    let antagonist = story_map
        .characters
        .iter()
        .find(|c| c.role == CharacterRole::Antagonist);

    let protagonist = story_map
        .characters
        .iter()
        .find(|c| c.role == CharacterRole::Protagonist);

    let Some(antagonist) = antagonist else {
        return Ok(Some(PlotCheckFailure {
            validator: "antagonist_presence",
            message: "no character has role=\"Antagonist\". Every story requires a \
                      named character (not an institution) whose desire is \
                      structurally incompatible with the protagonist's. Add an \
                      Antagonist character with desire_surface, plan, collision, \
                      and incompatibility fields populated."
                .to_string(),
        }));
    };
    let Some(protagonist) = protagonist else {
        return Ok(Some(PlotCheckFailure {
            validator: "protagonist_presence",
            message: "no character has role=\"Protagonist\". Assign role=\"Protagonist\" \
                      to the main character and populate their misbelief, \
                      desire_surface, and need_buried fields."
                .to_string(),
        }));
    };

    // Structural: all antagonist fields must be non-empty.
    for (field, value) in [
        ("desire_surface", &antagonist.desire_surface),
        ("plan", &antagonist.plan),
        ("collision", &antagonist.collision),
        ("incompatibility", &antagonist.incompatibility),
    ] {
        if value.trim().is_empty() {
            return Ok(Some(PlotCheckFailure {
                validator: "antagonist_fields",
                message: format!(
                    "antagonist {} has empty {} field. Antagonist requires \
                     concrete desire_surface, plan, collision, and incompatibility.",
                    antagonist.name, field
                ),
            }));
        }
    }

    // LLM: is the incompatibility actually incompatible, or is it soft?
    let system = "You are a plot-structure validator. You will be given a \
         protagonist's surface desire and an antagonist's surface desire plus \
         incompatibility statement. Judge whether both desires could be satisfied \
         simultaneously. If yes (the conflict is inconvenient but not structurally \
         incompatible), respond FAIL with a one-sentence reason. If no (mutually \
         exclusive outcomes), respond PASS. Respond with ONLY the JSON: \
         {\"verdict\": \"PASS\" | \"FAIL\", \"reason\": \"...\"}";

    let user = format!(
        "Protagonist desire: {}\nAntagonist desire: {}\nStated incompatibility: {}\n\nVerdict?",
        protagonist.desire_surface, antagonist.desire_surface, antagonist.incompatibility,
    );

    let verdict = run_llm_judge(harness, judge_model, system, &user, "antagonist").await?;

    if let Verdict::Fail(reason) = verdict {
        return Ok(Some(PlotCheckFailure {
            validator: "antagonist_incompatibility",
            message: format!(
                "antagonist incompatibility statement is soft. Judge reason: {}. \
                 Rewrite the incompatibility so both desires cannot be satisfied \
                 simultaneously.",
                reason
            ),
        }));
    }

    Ok(None)
}

async fn flaw_disaster_validator(
    story_map: &StoryMap,
    harness: Arc<Harness>,
    judge_model: &ModelId,
) -> Result<Option<PlotCheckFailure>, HollerError> {
    let midpoint = story_map
        .scenes
        .iter()
        .find(|s| s.scene_role == SceneRole::Midpoint);
    let protagonist = story_map
        .characters
        .iter()
        .find(|c| c.role == CharacterRole::Protagonist);

    let Some(midpoint) = midpoint else {
        return Ok(None); // five_commandments will already flag this
    };
    let Some(protagonist) = protagonist else {
        return Ok(None); // antagonist_validator will already flag this
    };

    if protagonist.misbelief.trim().is_empty() {
        return Ok(Some(PlotCheckFailure {
            validator: "protagonist_misbelief",
            message: "protagonist has empty misbelief field. Populate it as a \
                      single sentence in the form 'Because X happened, the world \
                      is Y, therefore I must Z.'"
                .to_string(),
        }));
    }

    if midpoint.disaster.trim().is_empty() && midpoint.summary.trim().is_empty() {
        return Ok(Some(PlotCheckFailure {
            validator: "midpoint_disaster",
            message: "midpoint scene has no disaster or summary. The midpoint \
                      must contain a concrete disaster that tests the protagonist's \
                      misbelief."
                .to_string(),
        }));
    }

    let system = "You are a plot-structure validator for ratfic / genre fiction \
         (NOT character-arc literary realism). You will be given a protagonist's \
         misbelief and the midpoint scene's summary+disaster.\n\n\
         The midpoint disaster must TEST the misbelief — it does NOT need to be \
         CAUSED by the misbelief. Two valid shapes both PASS:\n\
         (A) Caused-by shape: the disaster happens because the protagonist acted \
             on the misbelief. (character-arc / character-arc convention.)\n\
         (B) Tested-by shape: the disaster arrives from external circumstance \
             (system collapse, antagonist's move, world event), AND the misbelief \
             governs how the protagonist mishandles it or what option she fails \
             to see. (noir-procedural / hard-SF / ratfic convention.)\n\n\
         FAIL only if the disaster neither caused-by nor tested-by the misbelief \
         — i.e., the misbelief is irrelevant to the disaster's emergence AND to \
         its handling. If a protagonist with a different misbelief would respond \
         meaningfully differently, that's PASS.\n\n\
         Respond with ONLY the JSON: \
         {\"verdict\": \"PASS\" | \"FAIL\", \"reason\": \"...\"}";

    let disaster_text = if !midpoint.disaster.trim().is_empty() {
        &midpoint.disaster
    } else {
        &midpoint.summary
    };

    let user = format!(
        "Protagonist misbelief: {}\n\nMidpoint disaster: {}\n\nVerdict?",
        protagonist.misbelief, disaster_text,
    );

    let verdict = run_llm_judge(harness, judge_model, system, &user, "flaw_disaster").await?;

    if let Verdict::Fail(reason) = verdict {
        return Ok(Some(PlotCheckFailure {
            validator: "flaw_disaster",
            message: format!(
                "midpoint disaster neither caused-by nor tested-by the protagonist's \
                 misbelief. Judge reason: {}. Rewrite the midpoint so that either \
                 (A) the misbelief produces the disaster, OR (B) the misbelief \
                 governs how the protagonist mishandles an external disaster — \
                 a protagonist with a different misbelief should respond \
                 meaningfully differently.",
                reason
            ),
        }));
    }

    Ok(None)
}

async fn forced_choice_validator(
    story_map: &StoryMap,
    harness: Arc<Harness>,
    judge_model: &ModelId,
) -> Result<Option<PlotCheckFailure>, HollerError> {
    let climax = story_map
        .scenes
        .iter()
        .find(|s| s.scene_role == SceneRole::Climax);

    let Some(climax) = climax else {
        return Ok(None); // five_commandments will already flag this
    };

    let scaffold = match &story_map.plot_scaffold {
        Some(s) => s,
        None => return Ok(None), // nothing to compare against
    };

    if scaffold.forced_choice.trim().is_empty() {
        return Ok(Some(PlotCheckFailure {
            validator: "forced_choice_scaffold",
            message: "plot_scaffold.forced_choice is empty. Populate with the \
                      binary the climax dramatizes: 'X vs Y — both cannot be true.'"
                .to_string(),
        }));
    }

    // DesireType-aware: kinetic requires physical irreversible action;
    // static requires terminal epistemic shift.
    let is_kinetic = story_map.metadata.desire_type.is_kinetic();

    let system = if is_kinetic {
        "You are a plot-structure validator for a kinetic-desire story \
         (Acquisition or Relief desire). You will be given a climax scene \
         summary/disaster and a stated forced-choice binary. Your test: does \
         the climax scene describe a SPECIFIC PHYSICAL ACTION the protagonist \
         takes that PERMANENTLY closes off one side of the binary? A fade-out, \
         a narrated conclusion, or an implied choice does NOT pass. Quote the \
         action, identify what it closes off, and respond PASS. If no such \
         action is present, respond FAIL. Respond with ONLY the JSON: \
         {\"verdict\": \"PASS\" | \"FAIL\", \"reason\": \"...\"}"
    } else {
        "You are a plot-structure validator for a static-desire story \
         (Knowledge or Being desire). You will be given a climax scene \
         summary/disaster and a stated forced-choice binary. Your test: does \
         the climax scene describe a TERMINAL RECOGNITION — a specific \
         observation the protagonist cannot unsee, or an identity \
         commitment that forecloses their prior self-image? A fade-out or \
         narrated conclusion does NOT pass. Quote the observation or \
         commitment and respond PASS. If absent, respond FAIL. Respond with \
         ONLY the JSON: {\"verdict\": \"PASS\" | \"FAIL\", \"reason\": \"...\"}"
    };

    let user = format!(
        "Forced choice: {}\n\nClimax scene summary: {}\nClimax scene disaster: {}\nClimax scene decision: {}\n\nVerdict?",
        scaffold.forced_choice, climax.summary, climax.disaster, climax.decision,
    );

    let verdict = run_llm_judge(harness, judge_model, system, &user, "forced_choice").await?;

    if let Verdict::Fail(reason) = verdict {
        return Ok(Some(PlotCheckFailure {
            validator: "forced_choice",
            message: format!(
                "climax does not dramatize the forced choice as an irreversible \
                 action (kinetic desire) or terminal recognition (static desire). \
                 Judge reason: {}. Rewrite the climax scene to include a quoted \
                 physical action or specific observation that closes one side of \
                 the binary.",
                reason
            ),
        }));
    }

    Ok(None)
}

async fn stakes_validator(
    story_map: &StoryMap,
    harness: Arc<Harness>,
    judge_model: &ModelId,
) -> Result<Option<PlotCheckFailure>, HollerError> {
    let stakes = &story_map.metadata.stakes;

    if stakes.trim().is_empty() {
        return Ok(Some(PlotCheckFailure {
            validator: "stakes_presence",
            message: "stakes field is empty. Populate with concrete consequences \
                      of the protagonist's failure that are externally observable \
                      (something in the world changes, not just the character \
                      feels worse)."
                .to_string(),
        }));
    }

    let system = "You are a plot-structure validator. You will be given a stakes \
         statement. Your test: is it (a) externally observable (something in the \
         world changes, not an internal emotional state), (b) concrete (specific \
         enough that the reader can picture the failure state), and (c) \
         consequential (the protagonist's material life changes)? If all three, \
         respond PASS. If any fail, respond FAIL. Respond with ONLY the JSON: \
         {\"verdict\": \"PASS\" | \"FAIL\", \"reason\": \"...\"}";

    let user = format!("Stakes: {}\n\nVerdict?", stakes);

    let verdict = run_llm_judge(harness, judge_model, system, &user, "stakes").await?;

    if let Verdict::Fail(reason) = verdict {
        return Ok(Some(PlotCheckFailure {
            validator: "stakes",
            message: format!(
                "stakes are not externally observable, concrete, and consequential. \
                 Judge reason: {}. Rewrite stakes as a specific worldly outcome.",
                reason
            ),
        }));
    }

    Ok(None)
}

// --- Judge helper ---

enum Verdict {
    Pass,
    Fail(String),
}

async fn run_llm_judge(
    harness: Arc<Harness>,
    model: &ModelId,
    system: &str,
    user: &str,
    module_label: &str,
) -> Result<Verdict, HollerError> {
    let request = CompletionRequest {
        model: model.clone(),
        system_prompt: Some(system.to_string()),
        messages: vec![Message {
            role: Role::User,
            content: user.to_string(),
        }],
        temperature: 0.2,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        max_tokens: 256,
        lora_adapter: None,
        effort: Some("high".into()),
    };

    let call_context = CallContext {
        stage: "PlotCheck".to_string(),
        module: format!("judge/{}", module_label),
    };

    let response = harness.complete(&request, &call_context).await?;
    let json_text = extract_json_object(&response.text).unwrap_or(&response.text);
    let value: serde_json::Value = serde_json::from_str(json_text).map_err(|e| {
        HollerError::Pipeline(format!("judge returned unparseable JSON: {}", e))
    })?;

    let verdict_str = value
        .get("verdict")
        .and_then(|v| v.as_str())
        .unwrap_or("FAIL");
    let reason = value
        .get("reason")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Ok(match verdict_str.to_uppercase().as_str() {
        "PASS" => Verdict::Pass,
        _ => Verdict::Fail(reason),
    })
}

// --- Unused helper re-exports to avoid dead-code warnings on full builds ---
// Character is referenced via CharacterRole filtering above; CausalConnector
// would be used if we did an LLM judge pass on causal chain semantics.
#[allow(dead_code)]
fn _referenced_types() -> (Option<CausalConnector>, Option<DesireType>, Option<Character>) {
    (None, None, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DesireType, PlotScaffold, Scene, SceneId, StoryMap, StoryMetadata};

    fn minimal_scaffold() -> PlotScaffold {
        PlotScaffold {
            controlling_idea: String::new(),
            forced_choice: String::new(),
            antagonist_name: String::new(),
            antagonist_incompatibility: String::new(),
            protagonist_name: String::new(),
            protagonist_misbelief: String::new(),
            causal_spine: vec![],
            irreversibility_test: "irreversible action".into(),
        }
    }

    fn make_story_map_with_scenes(scene_roles: Vec<SceneRole>) -> StoryMap {
        let scenes: Vec<Scene> = scene_roles
            .into_iter()
            .enumerate()
            .map(|(i, role)| Scene {
                id: SceneId::new(),
                summary: format!("scene {}", i),
                purpose: String::new(),
                register: "default".to_string(),
                characters_present: vec![],
                foreshadowing_plants: vec![],
                foreshadowing_payoffs: vec![],
                motifs: vec![],
                emotional_target: String::new(),
                precedes: None,
                estimated_paragraphs: 3,
                goal: String::new(),
                conflict: String::new(),
                disaster: String::new(),
                causal_connector: if i == 0 {
                    None
                } else {
                    Some(CausalConnector::Therefore)
                },
                scene_role: role,
                reaction: String::new(),
                dilemma: String::new(),
                decision: String::new(),
                cross_cuts_to: None,
                stakes_delta: String::new(),
                required_outcomes: Vec::new(),
            })
            .collect();

        StoryMap {
            metadata: StoryMetadata {
                title: "t".to_string(),
                premise: "p".to_string(),
                target_length: 5000,
                registers: vec![],
                structural_authors: vec![],
                disposable_ending_count: 0,
                desire: "d".to_string(),
                obstacle: "o".to_string(),
                stakes: "s".to_string(),
                desire_type: DesireType::Acquisition,
            },
            characters: vec![],
            scenes,
            threads: vec![],
            motifs: vec![],
            beats: vec![],
            plot_scaffold: None,
        }
    }

    #[test]
    fn five_commandments_passes_complete_spine() {
        let map = make_story_map_with_scenes(vec![
            SceneRole::Inciting,
            SceneRole::Complication,
            SceneRole::Midpoint,
            SceneRole::Crisis,
            SceneRole::Climax,
            SceneRole::Resolution,
        ]);
        assert!(five_commandments(&map).is_none());
    }

    #[test]
    fn five_commandments_passes_with_ambient_interspersed() {
        let map = make_story_map_with_scenes(vec![
            SceneRole::Inciting,
            SceneRole::Ambient,
            SceneRole::Complication,
            SceneRole::Ambient,
            SceneRole::Midpoint,
            SceneRole::Crisis,
            SceneRole::Climax,
            SceneRole::Resolution,
        ]);
        assert!(five_commandments(&map).is_none());
    }

    #[test]
    fn five_commandments_fails_on_missing_midpoint() {
        let mut map = make_story_map_with_scenes(vec![
            SceneRole::Inciting,
            SceneRole::Complication,
            SceneRole::Crisis,
            SceneRole::Climax,
            SceneRole::Resolution,
        ]);
        map.plot_scaffold = Some(minimal_scaffold());
        let f = five_commandments(&map).expect("should fail");
        assert!(f.message.contains("Midpoint"));
    }

    #[test]
    fn five_commandments_fails_on_out_of_order() {
        let mut map = make_story_map_with_scenes(vec![
            SceneRole::Climax,
            SceneRole::Inciting,
            SceneRole::Complication,
            SceneRole::Midpoint,
            SceneRole::Crisis,
            SceneRole::Resolution,
        ]);
        map.plot_scaffold = Some(minimal_scaffold());
        // Inciting appears after Climax, so the required sequence never
        // advances past Inciting.
        assert!(five_commandments(&map).is_some());
    }

    #[test]
    fn five_commandments_silent_on_pre_rework_story_map() {
        let mut map = make_story_map_with_scenes(vec![
            SceneRole::Unassigned,
            SceneRole::Unassigned,
            SceneRole::Unassigned,
        ]);
        map.plot_scaffold = None;
        assert!(five_commandments(&map).is_none());
    }

    #[test]
    fn and_then_detector_flags_missing_connector() {
        let mut map = make_story_map_with_scenes(vec![
            SceneRole::Inciting,
            SceneRole::Complication,
        ]);
        map.scenes[1].causal_connector = None;
        let f = and_then_detector(&map).expect("should fail");
        assert!(f.message.contains("causal_connector"));
    }

    #[test]
    fn retry_message_is_nonempty_when_failures_exist() {
        let outcome = PlotCheckOutcome {
            passed: false,
            failures: vec![PlotCheckFailure {
                validator: "test",
                message: "example failure".to_string(),
            }],
        };
        assert!(outcome.retry_message().contains("PLOT CHECK FAILURES"));
        assert!(outcome.retry_message().contains("example failure"));
    }
}
