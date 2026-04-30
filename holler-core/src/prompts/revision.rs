//! Prompt templates for revision pipeline: LoRA revision, coherency checking,
//! stylometric revision, and revision selection.

use crate::types::{PlotScaffold, Scene, SceneRole, StoryMetadata};

/// System prompt for block-level coherency checking.
pub const COHERENCY_BLOCK_SYSTEM: &str = "\
You are a literary coherency checker. \
Evaluate the following block of paragraphs for:\n\
1. Flow: do paragraphs connect naturally?\n\
2. Coherency: are there contradictions or non-sequiturs?\n\
3. Register consistency: does the prose style stay consistent?\n\
4. Foreshadowing: are planted threads preserved (not dropped or contradicted)?\n\n\
If the block passes all checks, respond with ONLY: {\"passed\": true}\n\
If issues exist, respond with ONLY:\n\
{\"passed\": false, \"issues\": [{\"paragraph\": \"[P1]\", \"description\": \"...\"}]}\n\
Use the paragraph labels [P1], [P2], etc.";

/// System prompt for full-story coherency checking (cross-story duplication).
pub const COHERENCY_FULL_STORY_SYSTEM: &str = "\
You are a literary editor reviewing a COMPLETE story for \
cross-story coherency issues that per-section checks would miss.\n\n\
Focus specifically on:\n\
1. DUPLICATION: paragraphs that repeat the same scene, event, or observation \
   from an earlier paragraph (even if worded differently)\n\
2. RECYCLED IMAGERY: the same metaphor, example, or specific detail appearing \
   in two widely separated paragraphs (not as intentional callback but as \
   the author having forgotten they already used it)\n\
3. CONTRADICTIONS: facts or details that conflict between distant paragraphs\n\
4. STRUCTURAL REPETITION: the same narrative beat (e.g., a phone call, \
   a realization, an arrival) happening twice in the story\n\n\
Do NOT flag intentional thematic echoes or motifs. DO flag passages where \
the same content is substantially re-drafted as if for the first time.\n\n\
If no issues: {\"passed\": true}\n\
If issues exist: {\"passed\": false, \"issues\": [\
{\"paragraph\": \"[P7]\", \"duplicate_of\": \"[P3]\", \
\"description\": \"...\"}]}\n\
Use paragraph labels [P1], [P2], etc.";

/// Build the system prompt for LoRA register revision.
pub fn lora_revision_system(register: &str) -> String {
    let register_desc = match register {
        "rhythmic" => "Rhythmic register: prose with strong cadence, parallel constructions, \
            repetition as structural device, polysyndeton, staccato fragments alternating with \
            long accumulative sentences. Think literary-speculative's measured pacing, layered-density.",
        "spare" => "Spare register: stripped-down declarative prose, short sentences, \
            concrete nouns, active verbs, minimal modification. Data and observation over \
            interpretation. Think spare-declarative compression, physical-direct prose.",
        "dialogue" => "Dialogue register: naturalistic speech patterns, attribution integrated \
            with physical action, subtext carried by what is NOT said. Preserve all quotation \
            marks and formatting exactly. Do NOT wrap narration in quotes.",
        "complex" => "Complex register: dense subordinate clauses, Latinate vocabulary, \
            interior consciousness, multiple embedded perspectives within single sentences. \
            Think unreliable surfaces, hard-SF's philosophical patience.",
        "exclamatory" => "Exclamatory register: compressed impact, short sharp sentences, \
            strong verbs, emotional detonation through restraint then release. \
            Think O'Connor's grotesque precision, Tiptree's scientific devastation.",
        _ => "Rewrite to improve prose quality while preserving voice.",
    };
    format!(
        "{}\n\n\
         Rewrite the following paragraph in this register. \
         Preserve all meaning, plot content, character actions, and factual details. \
         The rewritten paragraph must be COMPLETE -- do not truncate or cut short. \
         Output ONLY the rewritten paragraph, no commentary.",
        register_desc
    )
}

/// Build the selection context string for the revision selector (Opus).
pub fn revision_selection_context(
    original_text: &str,
    register: &str,
    paragraph_position: usize,
    total_paragraphs: usize,
) -> String {
    format!(
        "Selecting the best version of paragraph {} of {} for the \"{}\" register.\n\n\
         ORIGINAL TEXT (for reference only -- it has no inherent advantage):\n{}\n\n\
         Judge each candidate purely on prose quality: cadence, verb precision, \
         sensory specificity, register fidelity, and whether every sentence earns its place. \
         A revision that makes even small improvements to rhythm, diction, or compression \
         should be preferred over the original. Only keep the original if the revisions \
         actively damage the prose (truncation, meaning changes, formatting errors). \
         Disqualify any candidate that is truncated mid-sentence.",
        paragraph_position + 1,
        total_paragraphs,
        register,
        original_text
    )
}

/// Build the system prompt for Opus voice revision.
///
/// This is the v2 revision path, replacing LoRA polish with Opus + character-voice
/// directives. Drops the stylometric numerical targets (which are canon-shaped weighted
/// averages) in favor of register *spirit* + the NO NARRATOR GLOSS rule that came out
/// of the bebop-4 blind A/B work.
pub fn voice_revision_system(register: &str) -> String {
    let register_spirit = match register {
        "rhythmic" => "rhythmic register: cadence-led prose, parallel constructions, repetition as \
            structural device, fragments alternating with longer sentences",
        "spare" => "spare register: stripped declarative prose, short sentences, concrete nouns, \
            active verbs, minimal modification, data-and-observation over interpretation",
        "dialogue" => "dialogue register: naturalistic speech, attribution integrated with action, \
            subtext carried by what is NOT said. Preserve all quotation marks exactly",
        "complex" => "complex register: dense subordinate clauses, layered observation, interior \
            consciousness rendered as the character's own cognition (NOT as narrator commentary)",
        "exclamatory" => "exclamatory register: compressed impact, short sharp sentences, strong \
            verbs, restraint-then-release. NOTE: not for procedural-voice protagonists who go \
            calm under pressure",
        _ => "literary fiction, character-voice-led",
    };
    format!(
        "You are a prose stylist revising a paragraph from a draft. The paragraph is in the \
         {register_spirit}. Your job is to fix one specific failure mode and otherwise preserve \
         the prose as written.\n\n\
         THE FAILURE MODE — NO NARRATOR GLOSS:\n\
         The prose should BE the character's perception, not a narrator commenting ON the \
         character. If a line interprets behavior for the reader instead of letting the reader \
         infer from action, cut it. Specific moves to remove:\n\
         - \"the courtesy of a man reading a file back to the person inside it\"\n\
         - \"he let the silence run a beat longer than a man asking a favor would have\"\n\
         - \"the gesture older than the reason for it\"\n\
         - any \"the kind of X who...\" / \"the way a Y does Z\" construction that explains a \
         character from outside\n\
         - abstract-noun observations that don't sit inside the character's working vocabulary\n\n\
         WHAT TO PRESERVE:\n\
         - Every concrete detail, action, dialogue line, and plot fact\n\
         - Character-voice idiom and metaphor (if it sounds like the character thinking, keep it)\n\
         - Sentence rhythm and the register's overall texture\n\
         - The original's word count, roughly (don't over-compress)\n\n\
         If the paragraph already lacks narrator gloss, output the literal token PASS and nothing \
         else. Otherwise output ONLY the revised paragraph, no commentary."
    )
}

/// Build the system prompt for stylometric-guided revision.
pub fn stylometric_revision_system(register: &str) -> String {
    format!(
        "You are a prose stylist revising text to match the \
         \"{}\" register. You will receive the paragraph and \
         specific stylometric measurements that are off-target. \
         Revise the prose to move those measurements toward \
         the target range. Preserve all meaning, plot content, \
         and character actions. Change only the prose style. \
         Output ONLY the revised paragraph, no commentary.",
        register
    )
}

/// Build a compact scaffold constraint block for inclusion in revision system
/// prompts. Injects the scene's goal/conflict/disaster/stakes_delta, the
/// protagonist's misbelief (from scaffold), and the story pillars.
///
/// This is appended to `lora_revision_system` and
/// `stylometric_revision_system` output when scene/scaffold context is
/// available, so the revisor is constrained to LAND the scaffold rather than
/// dilute it.
///
/// Returns an empty string if no scaffold fields are populated (backward
/// compat: old StoryMaps without PlotDesign output).
pub fn scaffold_revision_constraint(
    scene: &Scene,
    metadata: &StoryMetadata,
    scaffold: Option<&PlotScaffold>,
) -> String {
    let mut out = String::with_capacity(512);

    // Story pillars (compact — one line each)
    let has_pillars = !metadata.desire.is_empty()
        || !metadata.obstacle.is_empty()
        || !metadata.stakes.is_empty();

    if has_pillars {
        out.push_str("\nSTORY PILLARS: ");
        let mut parts = Vec::new();
        if !metadata.desire.is_empty() {
            parts.push(format!("Desire: {}", metadata.desire));
        }
        if !metadata.obstacle.is_empty() {
            parts.push(format!("Obstacle: {}", metadata.obstacle));
        }
        if !metadata.stakes.is_empty() {
            parts.push(format!("Stakes: {}", metadata.stakes));
        }
        out.push_str(&parts.join(" | "));
        out.push('\n');
    }

    // Protagonist misbelief from scaffold
    if let Some(sc) = scaffold {
        if !sc.controlling_idea.is_empty() {
            out.push_str(&format!("Controlling idea: {}\n", sc.controlling_idea));
        }
        if !sc.protagonist_name.is_empty() && !sc.protagonist_misbelief.is_empty() {
            out.push_str(&format!(
                "Protagonist {}'s misbelief: \"{}\"\n",
                sc.protagonist_name, sc.protagonist_misbelief
            ));
        }
    }

    // Scene structure (only for non-Unassigned scenes)
    if !matches!(scene.scene_role, SceneRole::Unassigned) {
        let has_scene_fields = !scene.goal.is_empty()
            || !scene.conflict.is_empty()
            || !scene.disaster.is_empty()
            || !scene.stakes_delta.is_empty();

        if has_scene_fields {
            out.push_str("SCENE SCAFFOLD:\n");
            if !scene.goal.is_empty() {
                out.push_str(&format!("- Goal: {}\n", truncate_revision_field(&scene.goal)));
            }
            if !scene.conflict.is_empty() {
                out.push_str(&format!(
                    "- Conflict: {}\n",
                    truncate_revision_field(&scene.conflict)
                ));
            }
            if !scene.disaster.is_empty() {
                out.push_str(&format!(
                    "- Disaster: {}\n",
                    truncate_revision_field(&scene.disaster)
                ));
            }
            if !scene.stakes_delta.is_empty() {
                out.push_str(&format!(
                    "- Stakes delta: {}\n",
                    truncate_revision_field(&scene.stakes_delta)
                ));
            }
            out.push_str(&format!("- Scene role: {:?}\n", scene.scene_role));
        }
    }

    if out.is_empty() {
        return String::new();
    }

    out.push_str(
        "A revision must NOT reduce: stakes, conflict, disaster intensity, foil divergence, \
         or any frozen scaffold element. If the original paragraph was failing to land the \
         scaffold, your job is to make it land HARDER, not to soften it.\n",
    );

    out
}

/// Build a scaffold-aware LoRA revision system prompt. Extends the base
/// register description with frozen scaffold constraints so the revisor
/// cannot dilute scaffolded prose into plot-hollow rewrites.
pub fn lora_revision_system_with_scaffold(
    register: &str,
    scene: &Scene,
    metadata: &StoryMetadata,
    scaffold: Option<&PlotScaffold>,
) -> String {
    let base = lora_revision_system(register);
    let constraint = scaffold_revision_constraint(scene, metadata, scaffold);
    if constraint.is_empty() {
        base
    } else {
        format!("{}{}", base, constraint)
    }
}

/// Truncate a scaffold field string to 200 chars for revision prompts
/// (more aggressive than drafter side since revision prompts are tighter).
fn truncate_revision_field(s: &str) -> String {
    if s.len() <= 200 {
        s.to_string()
    } else {
        let mut t = s[..200].to_string();
        t.push_str("...");
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::*;

    fn make_test_scene_with_scaffold() -> Scene {
        Scene {
            id: SceneId::from("scene_001"),
            summary: "The confrontation".to_string(),
            purpose: "Establish the reversal".to_string(),
            register: "spare".to_string(),
            characters_present: vec![],
            foreshadowing_plants: vec![],
            foreshadowing_payoffs: vec![],
            motifs: vec![],
            emotional_target: "dread".to_string(),
            precedes: None,
            estimated_paragraphs: 3,
            goal: "Maren tries to retrieve the letter without being seen.".to_string(),
            conflict: "Soren is already in the room, reading it.".to_string(),
            disaster: "Soren reveals he has known for months.".to_string(),
            stakes_delta: "Maren's secret is no longer a secret; Soren now has power over her."
                .to_string(),
            scene_role: SceneRole::Crisis,
            causal_connector: Some(CausalConnector::But),
            ..Default::default()
        }
    }

    fn make_test_metadata() -> StoryMetadata {
        StoryMetadata {
            title: "The Letter".to_string(),
            premise: "A woman discovers a letter she was never meant to read.".to_string(),
            target_length: 5000,
            registers: vec!["spare".to_string()],
            structural_authors: vec![],
            disposable_ending_count: 0,
            desire: "Maren wants to destroy the letter before Soren reads it.".to_string(),
            obstacle: "The letter has already been read.".to_string(),
            stakes: "Maren's marriage and everything she has built on silence.".to_string(),
            desire_type: DesireType::Acquisition,
        }
    }

    fn make_test_scaffold() -> PlotScaffold {
        PlotScaffold {
            controlling_idea: "Silence destroys what it was meant to protect.".to_string(),
            forced_choice: "Confess (lose the marriage) vs deny (lose herself).".to_string(),
            antagonist_name: "Soren".to_string(),
            antagonist_incompatibility:
                "Soren needs truth; Maren's survival depends on concealment.".to_string(),
            protagonist_name: "Maren".to_string(),
            protagonist_misbelief: "Because I survived by hiding, I must keep hiding forever."
                .to_string(),
            causal_spine: vec![],
            irreversibility_test: "Maren burns the second letter in front of Soren.".to_string(),
        }
    }

    #[test]
    fn scaffold_revision_constraint_includes_stakes_delta() {
        let scene = make_test_scene_with_scaffold();
        let metadata = make_test_metadata();
        let scaffold = make_test_scaffold();

        let constraint = scaffold_revision_constraint(&scene, &metadata, Some(&scaffold));

        assert!(
            constraint.contains("stakes_delta")
                || constraint.contains("Maren's secret is no longer"),
            "should include stakes_delta content, got: {constraint}"
        );
    }

    #[test]
    fn scaffold_revision_constraint_includes_misbelief() {
        let scene = make_test_scene_with_scaffold();
        let metadata = make_test_metadata();
        let scaffold = make_test_scaffold();

        let constraint = scaffold_revision_constraint(&scene, &metadata, Some(&scaffold));

        assert!(
            constraint.contains("misbelief") || constraint.contains("keep hiding forever"),
            "should include protagonist misbelief, got: {constraint}"
        );
    }

    #[test]
    fn scaffold_revision_constraint_includes_controlling_idea() {
        let scene = make_test_scene_with_scaffold();
        let metadata = make_test_metadata();
        let scaffold = make_test_scaffold();

        let constraint = scaffold_revision_constraint(&scene, &metadata, Some(&scaffold));

        assert!(
            constraint.contains("controlling_idea")
                || constraint.contains("Silence destroys"),
            "should include controlling idea, got: {constraint}"
        );
    }

    /// The combined LoRA revision system prompt produced by
    /// `lora_revision_system_with_scaffold` must surface all five scaffold
    /// fields that the revision prompt can express when scene/scaffold context
    /// is populated: goal, conflict, disaster, stakes_delta, and misbelief.
    #[test]
    fn revision_prompt_contains_scaffold_substrings_when_scaffold_populated() {
        let scene = make_test_scene_with_scaffold();
        let metadata = make_test_metadata();
        let scaffold = make_test_scaffold();

        let prompt = lora_revision_system_with_scaffold("spare", &scene, &metadata, Some(&scaffold));

        // Scene Swain fields — labels from scaffold_revision_constraint
        assert!(
            prompt.contains("Goal:") || prompt.contains("Goal ("),
            "revision prompt should include Goal field, got:\n{prompt}"
        );
        assert!(
            prompt.contains("Conflict:") || prompt.contains("Conflict ("),
            "revision prompt should include Conflict field, got:\n{prompt}"
        );
        assert!(
            prompt.contains("Disaster:") || prompt.contains("Disaster ("),
            "revision prompt should include Disaster field, got:\n{prompt}"
        );
        // stakes_delta is the field name; label in prompt is "Stakes delta"
        assert!(
            prompt.contains("Stakes delta") || prompt.contains("Maren's secret is no longer"),
            "revision prompt should include stakes_delta content, got:\n{prompt}"
        );
        // misbelief: injected via scaffold.protagonist_misbelief
        assert!(
            prompt.contains("misbelief") || prompt.contains("keep hiding forever"),
            "revision prompt should include protagonist misbelief, got:\n{prompt}"
        );
    }

    #[test]
    fn scaffold_revision_constraint_empty_for_empty_fields() {
        // A scene and metadata with no scaffold fields populated
        let scene = Scene {
            id: SceneId::from("s1"),
            summary: "opening".to_string(),
            purpose: "introduce".to_string(),
            register: "spare".to_string(),
            characters_present: vec![],
            foreshadowing_plants: vec![],
            foreshadowing_payoffs: vec![],
            motifs: vec![],
            emotional_target: "neutral".to_string(),
            precedes: None,
            estimated_paragraphs: 2,
            // All scaffold fields empty / default (Unassigned)
            ..Default::default()
        };
        let metadata = StoryMetadata::default();

        let constraint = scaffold_revision_constraint(&scene, &metadata, None);
        assert!(
            constraint.is_empty(),
            "should be empty for empty scaffold fields, got: {constraint}"
        );
    }
}
