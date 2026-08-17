//! PlotCoherence: post-drafting pass that checks whether the finished
//! prose dramatized the plot scaffold produced by PlotDesign.
//!
//! Runs alongside artifact / lexical / ending reviewer in the editor
//! pipeline's test-reader fan-out. Reads the full draft plus the
//! StoryMap's plot_scaffold and asks a Sonnet judge: did the midpoint
//! disaster actually appear? Did the climax contain the forced-choice
//! action? Did the prose show the protagonist's misbelief as an
//! observable action pattern rather than narrator commentary?
//!
//! Flagged issues flow through the standard AggregatedIssue +
//! TargetedRevision path.

use std::sync::Arc;

use tracing::warn;

use crate::frames::ClimaxMode;
use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::ledger::Ledger;
use crate::types::{CharacterRole, Issue, IssueId, ModelId, ReaderFeedback, SceneRole, Severity};

/// Run the coherence pass. Requires a StoryMap with a populated
/// plot_scaffold; returns an empty feedback otherwise.
///
/// `climax_mode` controls which climax-check criterion is sent to the judge.
/// Callers that don't yet know the frame should pass `ClimaxMode::PhysicalAction`
/// (the Bebop default) for backward-compatible behaviour.
pub async fn run_plot_coherence(
    ledger: &Ledger,
    harness: Arc<Harness>,
    judge_model: &ModelId,
    climax_mode: ClimaxMode,
) -> Result<ReaderFeedback, HollerError> {
    let story_text = ledger.export_plain_text().await?;
    if story_text.is_empty() {
        return Ok(empty_feedback("no story text"));
    }

    let story_map = match ledger.load_story_map().await? {
        Some(m) => m,
        None => return Ok(empty_feedback("no story map")),
    };

    let scaffold = match &story_map.plot_scaffold {
        Some(s) => s.clone(),
        None => {
            // No scaffold means this story predates the plot-rework
            // pipeline; nothing to check.
            return Ok(empty_feedback("no plot scaffold"));
        }
    };

    // --- Foil context (only when at least one Foil character is declared) ---
    let foil_chars: Vec<&crate::types::Character> = story_map
        .characters
        .iter()
        .filter(|c| c.role == CharacterRole::Foil)
        .collect();
    let has_foils = !foil_chars.is_empty();

    // --- Stakes-escalation context (only when ≥2 spine-critical scenes have stakes_delta) ---
    const SPINE_ROLES: [SceneRole; 4] = [
        SceneRole::Complication,
        SceneRole::Midpoint,
        SceneRole::Crisis,
        SceneRole::Climax,
    ];
    let spine_scenes_with_stakes: Vec<(usize, &crate::types::Scene)> = story_map
        .scenes
        .iter()
        .enumerate()
        .filter(|(_, s)| SPINE_ROLES.contains(&s.scene_role) && !s.stakes_delta.is_empty())
        .collect();
    let has_stakes = spine_scenes_with_stakes.len() >= 2;

    // Build the dynamic portions of the system prompt.
    let mut extra_checks = String::new();
    let mut extra_schema = String::new();

    if has_foils {
        extra_checks.push_str(
            "(d) FOIL CHECK: For each declared foil, does the prose actually show the foil \
             facing the stated pressure and responding in a way that diverges from the \
             protagonist's response per the stated divergence? Quote the lines that \
             demonstrate the divergence. If no such divergence appears in the prose, \
             that is a foil-failure.\n",
        );
        extra_schema.push_str(
            "  \"foil_checks\": [\n\
                 {\"character_name\": \"...\", \"verdict\": \"PASS|FAIL\", \
             \"reason\": \"...\", \"evidence\": \"quoted passage or empty\"}\n\
             ],\n",
        );
    }

    if has_stakes {
        extra_checks.push_str(
            "(e) STAKES ESCALATION CHECK: For each spine scene listed in STAKES CONTEXT \
             (Complication → Midpoint → Crisis → Climax), quote a line or beat from the \
             prose that SHOWS the declared stakes_delta landing. Then judge: does each \
             successive scene's stakes_delta feel observably WORSE than the prior? \
             If any declared stakes_delta does NOT appear in the prose, emit \
             stakes_delta_unfulfilled. If escalation stalls or reverses between two \
             consecutive scenes, emit stakes_escalation_stalled.\n",
        );
        extra_schema.push_str(
            "  \"stakes_delta_unfulfilled\": [\n\
                 {\"scene_index\": 0, \"declared\": \"...\", \"reason\": \"...\"}\n\
             ],\n\
             \"stakes_escalation_stalled\": [\n\
                 {\"from_idx\": 0, \"to_idx\": 1, \"reason\": \"...\"}\n\
             ],\n",
        );
    }

    // Dispatch the climax-check criterion on the frame's climax mode.
    let climax_check_criterion = match climax_mode {
        ClimaxMode::PhysicalAction => {
            "Does a specific passage in the prose contain the CLIMAX as a \
             physical action (kinetic desire) or terminal recognition (static \
             desire) that permanently closes one side of the forced-choice \
             binary? Or does the prose fade out before the choice?\n\
             FAIL specifically if: (i) the prose stages the choice as \
             arranged objects (pry bar, tablet, hatch lever, gun grip) and \
             then ends in radio chatter / dialogue / narration without \
             execution; (ii) the protagonist articulates the choice in \
             dialogue but does not perform it; (iii) the prose ends with the \
             protagonist about to act but no action verb fires; (iv) the act \
             is reported in past tense as having happened off-page. The \
             reader must WATCH the act happen on the page in active-voice \
             physical verbs."
        }
        ClimaxMode::MechanismConvergence => {
            "Does a specific passage in the prose contain the CLIMAX as the \
             moment the mechanism RESOLVES INTO CLARITY for the protagonist? \
             PASS if: (a) the protagonist's model of the mechanism explicitly \
             updates in the prose (she sees how it works, names what was \
             hidden, reaches the resolved understanding); (b) the convergence \
             is dramatized as cognitive event — she watches the pieces fit, \
             she runs the implication, she names what she now knows; (c) the \
             convergence is irreversible — once she sees it she cannot unsee \
             it. FAIL if: (i) the mechanism is alluded to but never resolved; \
             (ii) the resolution happens off-page; (iii) the climax is a \
             physical act with no recognition; (iv) the story ends with the \
             mechanism half-explained."
        }
        ClimaxMode::RecognitionOfUnknown => {
            "Does a specific passage in the prose contain the CLIMAX as the \
             moment the protagonist RECOGNIZES the unknowable thing for what \
             it actually is — its scale, its wrongness, its indifference? \
             PASS if: (a) the recognition is rendered as perception (she saw, \
             she understood, the way the wall was actually a face, the way \
             the silence was actually attention); (b) what was seen cannot \
             be unseen — recognition is irreversible; (c) the unknown is NOT \
             solved or explained, only confronted (cosmic horror does not \
             reveal mechanism the way hard-SF does — the thing remains \
             unfathomable, the protagonist now lives in proximity to it). \
             FAIL if: (i) the unknown is reduced to a solvable puzzle and \
             explained; (ii) the protagonist defeats it physically; (iii) \
             the prose dodges the recognition with euphemism; (iv) the \
             story ends without naming what was seen, even obliquely."
        }
        ClimaxMode::QuieterConfrontation => {
            "Does a specific passage in the prose contain the CLIMAX as a \
             ROOM-AND-TWO-PEOPLE confrontation — the moment the protagonist \
             sets the fact down on the table between them and the suspect / \
             colleague / authority must handle it? PASS if: (a) the \
             confrontation is dramatized line-by-line, dialogue + small \
             physical detail (hands, glance, the chair, the coffee), no \
             chase or fight; (b) the protagonist NAMES the thing she has \
             learned, and the named thing changes what is possible in the \
             room; (c) the resolution is who-now-has-to-handle-it, not \
             who-won. FAIL if: (i) the confrontation is implied but not \
             dramatized; (ii) the protagonist withholds the fact and the \
             scene ends without the naming; (iii) the climax becomes a \
             physical fight or chase (that's a different frame); (iv) the \
             protagonist's fact is delivered by narrator commentary rather \
             than by her speaking it."
        }
        ClimaxMode::MoralPivot => {
            "Does a specific passage in the prose contain the CLIMAX as a \
             MORAL PIVOT — the moment the cost of the protagonist's \
             situation becomes explicit AND she responds to it (accepts, \
             refuses, transfers the cost, walks away, signs, opens or \
             closes the door)? PASS if: (a) the cost is named on the page \
             (not as abstraction — as a specific concrete thing being lost \
             or accepted); (b) the protagonist's response is a deliberate \
             ACT not a feeling (she signed, she walked away, she did not \
             sign, she sat back down, she put the child on the train); \
             (c) the response is irreversible in the moral economy of the \
             story — what she did is now what she did. FAIL if: (i) the \
             cost is named only as feeling without the deliberate act; \
             (ii) the protagonist deliberates without responding; (iii) \
             the prose dodges the moral weight with redemption-arc \
             gestures; (iv) the story ends before the act lands."
        }
        ClimaxMode::GambitLands => {
            "Does a specific passage in the prose contain the CLIMAX as a \
             GAMBIT LANDING — the plan executes, a twist flips the plan, \
             AND the protagonist's adaptive move makes it work (or makes \
             it fail in a way the audience didn't anticipate)? PASS if: \
             (a) the planned step is shown executing on the page (not \
             narrated as 'the team did the thing'); (b) the twist is a \
             specific complication that arrives in the moment, not a \
             vague 'something went wrong'; (c) the adaptive move is a \
             concrete action by the protagonist that responds to the \
             twist; (d) the gambit's outcome is irreversible (the \
             vault opens or doesn't, the mark pays or walks). FAIL if: \
             (i) the plan executes without complication (no twist, just \
             checklist); (ii) the twist arrives but no adaptive move is \
             shown; (iii) the heist team's success is narrated rather \
             than dramatized; (iv) the climax is a chase escape rather \
             than the gambit itself."
        }
        ClimaxMode::PartialCommunication => {
            "Does a specific passage in the prose contain the CLIMAX as \
             PARTIAL COMMUNICATION — a specific signal crossing between \
             the protagonist and the other intelligence, where neither \
             side fully understands the other but the crossing changes \
             what is possible? PASS if: (a) the signal is specific and \
             asymmetric (not just 'they understood each other' — name \
             the actual signal, gesture, tone, image, or symbol that \
             crosses); (b) what each side comprehends is partial and \
             incompatible (the other doesn't fully understand the \
             protagonist either; this is not telepathy); (c) the \
             crossing is irreversible — the contact is now a fact in \
             both worlds. FAIL if: (i) the contact is total comprehension \
             (that's mysticism, not first contact); (ii) the alien is \
             reduced to a human substitute; (iii) the signal is vague \
             ('they understood'); (iv) the climax is a fight or a flight \
             rather than a contact event."
        }
        ClimaxMode::HandlerReveal => {
            "Does a specific passage in the prose contain the CLIMAX as \
             a HANDLER REVEAL — the protagonist learns who has been \
             running whom, OR the counter-intel reversal lands as \
             specific operational fact? PASS if: (a) the reveal is \
             named in operational terms (a specific person, a specific \
             agency, a specific operation, a specific date — not \
             'you've been betrayed'); (b) the protagonist's response is \
             quiet and devastating (not a fight, not a chase — an \
             internal-cost reckoning rendered in small physical action: \
             setting down the cup, closing the file, walking out of \
             the room, the silence after); (c) the reveal makes prior \
             scenes legible in a new way the reader can verify by \
             memory. FAIL if: (i) the reveal is generic; (ii) the \
             protagonist's response is action-shaped (fight / chase); \
             (iii) the reveal is delivered by narrator commentary \
             rather than by an event in the room."
        }
    };

    let system = format!(
        "You are a plot-coherence validator. You will be given a \
         finished story and its plot scaffold (controlling idea, forced-choice \
         binary, protagonist misbelief, antagonist incompatibility, and causal \
         spine). Your job: check whether the prose dramatized the scaffold, or \
         whether the scaffold promised things the prose never delivered.\n\n\
         Three specific checks:\n\
         (a) Does a specific passage in the prose enact the MIDPOINT disaster \
             in a way that TESTS the protagonist's misbelief? Two valid shapes: \
             (A) the disaster is caused by the misbelief, or (B) the disaster \
             is external but the misbelief governs how the protagonist \
             mishandles it. FAIL only if the midpoint passage is missing OR \
             the misbelief is irrelevant to both the disaster's emergence and \
             its handling.\n\
         (b) {climax_check_criterion}\n\
         (c) Does the prose show the protagonist's MISBELIEF as observable \
             action patterns rather than narrator commentary? The misbelief \
             should cause specific things the protagonist DOES, not things \
             the narrator tells us about them.\n\
         {extra_checks}\n\
         For each check, respond PASS or FAIL with a short reason. If FAIL, \
         quote the specific passage (or name what's missing).\n\n\
         Respond with ONLY a JSON object:\n\
         {{\n\
           \"midpoint_check\": {{\"verdict\": \"PASS|FAIL\", \"reason\": \"...\"}},\n\
           \"climax_check\": {{\"verdict\": \"PASS|FAIL\", \"reason\": \"...\"}},\n\
           \"misbelief_check\": {{\"verdict\": \"PASS|FAIL\", \"reason\": \"...\"}}{comma}\n\
           {extra_schema}\
         }}",
        climax_check_criterion = climax_check_criterion,
        extra_checks = extra_checks,
        extra_schema = extra_schema,
        comma = if extra_schema.is_empty() { "" } else { "," },
    );

    // Build the dynamic user prompt sections.
    let mut extra_context = String::new();

    if has_foils {
        extra_context.push_str("\nFOIL CONTEXT:\n");
        for fc in &foil_chars {
            extra_context.push_str(&format!(
                "  * Foil: {} | foil_of: {} | pressure: {} | divergence: {}\n",
                fc.name,
                fc.foil_of.as_deref().unwrap_or("protagonist"),
                fc.foil_pressure,
                fc.foil_divergence,
            ));
        }
    }

    if has_stakes {
        extra_context.push_str("\nSTAKES CONTEXT (scene_index = position in story_map.scenes):\n");
        for (idx, scene) in &spine_scenes_with_stakes {
            extra_context.push_str(&format!(
                "  * scene_index={} role={:?} stakes_delta={}\n",
                idx, scene.scene_role, scene.stakes_delta,
            ));
        }
    }

    let causal_spine_text = scaffold
        .causal_spine
        .iter()
        .map(|n| format!("  * {:?}: {}", n.role, n.summary))
        .collect::<Vec<_>>()
        .join("\n");
    let user = format!(
        "PLOT SCAFFOLD:\n\
         - Controlling idea: {controlling_idea}\n\
         - Forced choice at climax: {forced_choice}\n\
         - Protagonist: {protagonist_name}\n\
         - Misbelief: {protagonist_misbelief}\n\
         - Antagonist: {antagonist_name}\n\
         - Incompatibility: {antagonist_incompatibility}\n\
         - Causal spine:\n{causal_spine_text}\
         {extra_context}\n\n\
         STORY:\n\n{story_text}",
        controlling_idea = scaffold.controlling_idea,
        forced_choice = scaffold.forced_choice,
        protagonist_name = scaffold.protagonist_name,
        protagonist_misbelief = scaffold.protagonist_misbelief,
        antagonist_name = scaffold.antagonist_name,
        antagonist_incompatibility = scaffold.antagonist_incompatibility,
        causal_spine_text = causal_spine_text,
        extra_context = extra_context,
        story_text = story_text,
    );

    let request = CompletionRequest {
        model: judge_model.clone(),
        system_prompt: Some(system),
        messages: vec![Message {
            role: Role::User,
            content: user,
        }],
        temperature: 0.2,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        max_tokens: 1024,
        lora_adapter: None,
        effort: Some("high".into()),
    };

    let call_context = CallContext {
        stage: "TestReader".to_string(),
        module: "plot_coherence".to_string(),
    };

    let response = harness.complete(&request, &call_context).await?;
    parse_coherence_response(&response.text)
}

fn empty_feedback(reason: &str) -> ReaderFeedback {
    ReaderFeedback {
        reader_id: "plot_coherence".to_string(),
        overall_rating: 9,
        structural_issues: Vec::new(),
        prose_issues: Vec::new(),
        strengths: Vec::new(),
        emotional_response: format!("(skipped: {})", reason),
    }
}

fn parse_coherence_response(text: &str) -> Result<ReaderFeedback, HollerError> {
    let json_text = extract_json_object(text).unwrap_or(text);
    let value: serde_json::Value = serde_json::from_str(json_text).map_err(|e| {
        HollerError::Pipeline(format!("could not parse plot coherence response: {}", e))
    })?;

    let mut issues: Vec<Issue> = Vec::new();

    // --- Existing three checks ---
    for (key, label) in [
        ("midpoint_check", "midpoint"),
        ("climax_check", "climax"),
        ("misbelief_check", "misbelief dramatization"),
    ] {
        if let Some(check) = value.get(key) {
            let verdict = check
                .get("verdict")
                .and_then(|v| v.as_str())
                .unwrap_or("PASS");
            if verdict.to_uppercase() != "PASS" {
                let reason = check
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                issues.push(Issue {
                    id: IssueId::new(),
                    paragraphs: Vec::new(),
                    severity: Severity::Major,
                    description: format!("[plot_coherence] {} check failed: {}", label, reason),
                });
            }
        } else {
            warn!(key, "plot coherence response missing check field");
        }
    }

    // --- Foil check (optional; absent when no Foil characters were declared) ---
    if let Some(foil_arr) = value.get("foil_checks").and_then(|v| v.as_array()) {
        for entry in foil_arr {
            let verdict = entry
                .get("verdict")
                .and_then(|v| v.as_str())
                .unwrap_or("PASS");
            if verdict.to_uppercase() != "PASS" {
                let character_name = entry
                    .get("character_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                let reason = entry
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let evidence = entry
                    .get("evidence")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                issues.push(Issue {
                    id: IssueId::new(),
                    paragraphs: Vec::new(),
                    severity: Severity::Major,
                    description: format!(
                        "[plot_coherence] FoilUnfulfilled character_name={} expected_divergence missing from prose: {} evidence={}",
                        character_name, reason, evidence
                    ),
                });
            }
        }
    }

    // --- Stakes delta unfulfilled (optional) ---
    if let Some(arr) = value
        .get("stakes_delta_unfulfilled")
        .and_then(|v| v.as_array())
    {
        for entry in arr {
            let scene_index = entry
                .get("scene_index")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let declared = entry
                .get("declared")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let reason = entry
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            issues.push(Issue {
                id: IssueId::new(),
                paragraphs: Vec::new(),
                severity: Severity::Major,
                description: format!(
                    "[plot_coherence] StakesDeltaUnfulfilled scene_index={} declared={} reason={}",
                    scene_index, declared, reason
                ),
            });
        }
    }

    // --- Stakes escalation stalled (optional) ---
    if let Some(arr) = value
        .get("stakes_escalation_stalled")
        .and_then(|v| v.as_array())
    {
        for entry in arr {
            let from_idx = entry.get("from_idx").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let to_idx = entry.get("to_idx").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let reason = entry
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            issues.push(Issue {
                id: IssueId::new(),
                paragraphs: Vec::new(),
                severity: Severity::Major,
                description: format!(
                    "[plot_coherence] StakesEscalationStalled from_idx={} to_idx={} reason={}",
                    from_idx, to_idx, reason
                ),
            });
        }
    }

    Ok(ReaderFeedback {
        reader_id: "plot_coherence".to_string(),
        overall_rating: if issues.is_empty() { 8 } else { 5 },
        structural_issues: issues,
        prose_issues: Vec::new(),
        strengths: Vec::new(),
        emotional_response: String::new(),
    })
}

// ---------------------------------------------------------------------------
// Prompt-building helpers used by tests (and by run_plot_coherence above).
// These are extracted so unit tests can drive them without a Harness.
// ---------------------------------------------------------------------------

/// Returns the foil context block if any Foil characters are present,
/// or an empty string when none are declared.
pub fn build_foil_context(story_map: &crate::types::StoryMap) -> String {
    let foil_chars: Vec<&crate::types::Character> = story_map
        .characters
        .iter()
        .filter(|c| c.role == CharacterRole::Foil)
        .collect();

    if foil_chars.is_empty() {
        return String::new();
    }

    let mut out = String::from("\nFOIL CONTEXT:\n");
    for fc in foil_chars {
        out.push_str(&format!(
            "  * Foil: {} | foil_of: {} | pressure: {} | divergence: {}\n",
            fc.name,
            fc.foil_of.as_deref().unwrap_or("protagonist"),
            fc.foil_pressure,
            fc.foil_divergence,
        ));
    }
    out
}

/// Returns the stakes context block when ≥2 spine-critical scenes have
/// non-empty stakes_delta, or an empty string otherwise.
pub fn build_stakes_context(story_map: &crate::types::StoryMap) -> String {
    const SPINE_ROLES: [SceneRole; 4] = [
        SceneRole::Complication,
        SceneRole::Midpoint,
        SceneRole::Crisis,
        SceneRole::Climax,
    ];
    let spine_scenes: Vec<(usize, &crate::types::Scene)> = story_map
        .scenes
        .iter()
        .enumerate()
        .filter(|(_, s)| SPINE_ROLES.contains(&s.scene_role) && !s.stakes_delta.is_empty())
        .collect();

    if spine_scenes.len() < 2 {
        return String::new();
    }

    let mut out = String::from("\nSTAKES CONTEXT (scene_index = position in story_map.scenes):\n");
    for (idx, scene) in spine_scenes {
        out.push_str(&format!(
            "  * scene_index={} role={:?} stakes_delta={}\n",
            idx, scene.scene_role, scene.stakes_delta,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Character, CharacterRole, Scene, SceneRole, StoryMap};

    // -----------------------------------------------------------------------
    // Existing parser tests (unchanged)
    // -----------------------------------------------------------------------

    #[test]
    fn parses_all_pass_response() {
        let text = r#"{
            "midpoint_check": {"verdict": "PASS", "reason": "disaster clearly caused by misbelief"},
            "climax_check": {"verdict": "PASS", "reason": "irreversible action quoted"},
            "misbelief_check": {"verdict": "PASS", "reason": "shown through repeated actions"}
        }"#;
        let fb = parse_coherence_response(text).unwrap();
        assert!(fb.structural_issues.is_empty());
        assert_eq!(fb.overall_rating, 8);
    }

    #[test]
    fn flags_midpoint_fail() {
        let text = r#"{
            "midpoint_check": {"verdict": "FAIL", "reason": "disaster arrives without misbelief-cause"},
            "climax_check": {"verdict": "PASS", "reason": "ok"},
            "misbelief_check": {"verdict": "PASS", "reason": "ok"}
        }"#;
        let fb = parse_coherence_response(text).unwrap();
        assert_eq!(fb.structural_issues.len(), 1);
        assert!(fb.structural_issues[0].description.contains("midpoint"));
    }

    #[test]
    fn flags_all_three() {
        let text = r#"{
            "midpoint_check": {"verdict": "FAIL", "reason": "a"},
            "climax_check": {"verdict": "FAIL", "reason": "b"},
            "misbelief_check": {"verdict": "FAIL", "reason": "c"}
        }"#;
        let fb = parse_coherence_response(text).unwrap();
        assert_eq!(fb.structural_issues.len(), 3);
    }

    // -----------------------------------------------------------------------
    // New parser tests — foil
    // -----------------------------------------------------------------------

    #[test]
    fn parser_foil_unfulfilled_emits_issue() {
        let text = r#"{
            "midpoint_check": {"verdict": "PASS", "reason": "ok"},
            "climax_check": {"verdict": "PASS", "reason": "ok"},
            "misbelief_check": {"verdict": "PASS", "reason": "ok"},
            "foil_checks": [
                {
                    "character_name": "Marcus",
                    "verdict": "FAIL",
                    "reason": "Marcus never faces the analogous pressure in the text",
                    "evidence": ""
                }
            ]
        }"#;
        let fb = parse_coherence_response(text).unwrap();
        assert_eq!(fb.structural_issues.len(), 1);
        let desc = &fb.structural_issues[0].description;
        assert!(
            desc.contains("FoilUnfulfilled"),
            "expected FoilUnfulfilled in: {}",
            desc
        );
        assert!(
            desc.contains("Marcus"),
            "expected character name in: {}",
            desc
        );
    }

    #[test]
    fn parser_foil_pass_no_extra_issues() {
        let text = r#"{
            "midpoint_check": {"verdict": "PASS", "reason": "ok"},
            "climax_check": {"verdict": "PASS", "reason": "ok"},
            "misbelief_check": {"verdict": "PASS", "reason": "ok"},
            "foil_checks": [
                {
                    "character_name": "Marcus",
                    "verdict": "PASS",
                    "reason": "divergence clearly shown",
                    "evidence": "He kept the money."
                }
            ]
        }"#;
        let fb = parse_coherence_response(text).unwrap();
        assert!(fb.structural_issues.is_empty());
    }

    // -----------------------------------------------------------------------
    // New parser tests — stakes
    // -----------------------------------------------------------------------

    #[test]
    fn parser_stakes_delta_unfulfilled_scene_index_3() {
        let text = r#"{
            "midpoint_check": {"verdict": "PASS", "reason": "ok"},
            "climax_check": {"verdict": "PASS", "reason": "ok"},
            "misbelief_check": {"verdict": "PASS", "reason": "ok"},
            "stakes_delta_unfulfilled": [
                {"scene_index": 3, "declared": "loses the apartment", "reason": "prose never shows eviction"}
            ],
            "stakes_escalation_stalled": []
        }"#;
        let fb = parse_coherence_response(text).unwrap();
        assert_eq!(fb.structural_issues.len(), 1);
        let desc = &fb.structural_issues[0].description;
        assert!(
            desc.contains("StakesDeltaUnfulfilled"),
            "expected StakesDeltaUnfulfilled in: {}",
            desc
        );
        assert!(
            desc.contains("scene_index=3"),
            "expected scene_index=3 in: {}",
            desc
        );
        assert!(
            desc.contains("loses the apartment"),
            "expected declared in: {}",
            desc
        );
    }

    #[test]
    fn parser_stakes_escalation_stalled_emits_issue() {
        let text = r#"{
            "midpoint_check": {"verdict": "PASS", "reason": "ok"},
            "climax_check": {"verdict": "PASS", "reason": "ok"},
            "misbelief_check": {"verdict": "PASS", "reason": "ok"},
            "stakes_delta_unfulfilled": [],
            "stakes_escalation_stalled": [
                {"from_idx": 1, "to_idx": 2, "reason": "crisis feels no worse than midpoint"}
            ]
        }"#;
        let fb = parse_coherence_response(text).unwrap();
        assert_eq!(fb.structural_issues.len(), 1);
        let desc = &fb.structural_issues[0].description;
        assert!(
            desc.contains("StakesEscalationStalled"),
            "expected StakesEscalationStalled in: {}",
            desc
        );
        assert!(
            desc.contains("from_idx=1"),
            "expected from_idx=1 in: {}",
            desc
        );
        assert!(desc.contains("to_idx=2"), "expected to_idx=2 in: {}", desc);
    }

    /// Story without Foil or stakes_delta fields in the response → no new issues,
    /// existing three-check logic still works.
    #[test]
    fn parser_omitted_foil_and_stakes_fields_no_extra_issues() {
        let text = r#"{
            "midpoint_check": {"verdict": "PASS", "reason": "ok"},
            "climax_check": {"verdict": "PASS", "reason": "ok"},
            "misbelief_check": {"verdict": "PASS", "reason": "ok"}
        }"#;
        let fb = parse_coherence_response(text).unwrap();
        assert!(fb.structural_issues.is_empty());
        assert_eq!(fb.overall_rating, 8);
    }

    // -----------------------------------------------------------------------
    // Prompt-building tests
    // -----------------------------------------------------------------------

    fn make_foil_character() -> Character {
        Character {
            id: Default::default(),
            name: "Renata".to_string(),
            history: String::new(),
            personality: String::new(),
            speech_patterns: String::new(),
            mentions: Vec::new(),
            avoids: Vec::new(),
            relationships: Default::default(),
            role: CharacterRole::Foil,
            desire_surface: String::new(),
            plan: String::new(),
            misbelief: String::new(),
            need_buried: String::new(),
            ghost: String::new(),
            collision: String::new(),
            incompatibility: String::new(),
            foil_of: Some("protagonist".to_string()),
            foil_pressure: "forced to betray a secret".to_string(),
            foil_divergence: "she tells the truth; protagonist lies".to_string(),
        }
    }

    fn make_stakes_scene(role: SceneRole, delta: &str, idx_hint: usize) -> Scene {
        let _ = idx_hint; // position in the Vec drives the real index
        Scene {
            id: Default::default(),
            summary: String::new(),
            purpose: String::new(),
            register: String::new(),
            characters_present: Vec::new(),
            foreshadowing_plants: Vec::new(),
            foreshadowing_payoffs: Vec::new(),
            motifs: Vec::new(),
            emotional_target: String::new(),
            precedes: None,
            estimated_paragraphs: 1,
            goal: String::new(),
            conflict: String::new(),
            disaster: String::new(),
            causal_connector: None,
            scene_role: role,
            reaction: String::new(),
            dilemma: String::new(),
            decision: String::new(),
            cross_cuts_to: None,
            stakes_delta: delta.to_string(),
            required_outcomes: Vec::new(),
        }
    }

    #[test]
    fn prompt_foil_context_included_when_foil_declared() {
        let mut sm = StoryMap::default();
        sm.characters.push(make_foil_character());
        let ctx = build_foil_context(&sm);
        assert!(ctx.contains("Renata"), "foil name missing");
        assert!(
            ctx.contains("pressure: forced to betray a secret"),
            "pressure value missing"
        );
        assert!(
            ctx.contains("divergence: she tells the truth"),
            "divergence value missing"
        );
    }

    #[test]
    fn prompt_foil_context_absent_when_no_foil() {
        let sm = StoryMap::default();
        let ctx = build_foil_context(&sm);
        assert!(
            ctx.is_empty(),
            "expected empty string for story without Foil, got: {:?}",
            ctx
        );
    }

    #[test]
    fn prompt_stakes_context_included_when_two_or_more_spine_scenes_have_delta() {
        let mut sm = StoryMap::default();
        sm.scenes
            .push(make_stakes_scene(SceneRole::Complication, "job lost", 0));
        sm.scenes
            .push(make_stakes_scene(SceneRole::Crisis, "family estranged", 1));
        let ctx = build_stakes_context(&sm);
        assert!(
            !ctx.is_empty(),
            "expected stakes context but got empty string"
        );
        assert!(
            ctx.contains("stakes_delta=job lost"),
            "complication delta missing"
        );
        assert!(
            ctx.contains("stakes_delta=family estranged"),
            "crisis delta missing"
        );
    }

    #[test]
    fn prompt_stakes_context_absent_with_only_one_spine_scene() {
        let mut sm = StoryMap::default();
        sm.scenes
            .push(make_stakes_scene(SceneRole::Climax, "everything lost", 0));
        let ctx = build_stakes_context(&sm);
        assert!(
            ctx.is_empty(),
            "expected empty string with only one spine scene, got: {:?}",
            ctx
        );
    }
}
