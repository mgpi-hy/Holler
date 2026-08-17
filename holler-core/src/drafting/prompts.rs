use std::fs;

use crate::frames::ClimaxMode;
use crate::ledger::Ledger;
use crate::revision::stylometric::RegisterProfiles;
use crate::types::{Character, CharacterRole, PlotScaffold, SceneRole, StoryMetadata, Thread};

use super::context::{ParagraphContext, SceneContext};

// ---------------------------------------------------------------------------
// Scene planning prompts
// ---------------------------------------------------------------------------

/// Build the system prompt for the scene planning pass.
/// Contains story-level and scene-level context. Instructs Opus to produce
/// a JSON array of paragraph plans.
pub fn build_planning_prompt(ctx: &SceneContext) -> String {
    let mut prompt = String::with_capacity(4096);

    // Story-level constants
    append_story_header(&mut prompt, ctx);

    // Scene-level constants
    append_scene_header(&mut prompt, ctx);

    // Planning-specific instructions
    prompt.push_str(
        "\nYou are planning the paragraph breakdown for this scene. \
         Produce a JSON array where each element describes one paragraph.\n\n\
         Each element must have:\n\
         - \"index\": integer (0-based)\n\
         - \"purpose\": what the READER learns, discovers, or understands from this paragraph \
         (epistemic, not emotional; not what happens, but what the reader now knows that they didn't before)\n\
         - \"delta\": what is concretely different by the end of this paragraph. \
         A character has moved, a fact has been established, a relationship has shifted. \
         Not mood, not theme. The delta is the output state minus the input state.\n\
         - \"is_dialogue\": boolean (true if primarily dialogue)\n\
         - \"active_threads\": array of thread IDs to touch\n\
         - \"active_motifs\": array of motif IDs to surface\n\
         - \"instruction\": specific drafting instruction for the prose writer. \
         Reference concrete sensory details and physical actions, not emotions or abstractions. \
         Instead of 'convey dread,' write 'the character notices the door is open that was closed.'\n\n\
         Respond with ONLY the JSON array. No surrounding text.",
    );

    prompt
}

/// Build the user-turn message for the planning pass.
pub fn build_planning_user_message(ctx: &SceneContext) -> String {
    let mut msg = String::with_capacity(1024);

    msg.push_str(&format!(
        "Plan the paragraph breakdown for this scene.\n\
         Estimated paragraphs: {} (use your judgment; more or fewer is fine).\n\n",
        ctx.scene.estimated_paragraphs
    ));

    // Thread IDs available for distribution
    if !ctx.threads.is_empty() {
        msg.push_str("Thread IDs to distribute across paragraphs:\n");
        for t in &ctx.threads {
            let role = thread_role_in_scene(t, &ctx.scene.id);
            msg.push_str(&format!("  - {} ({}): {}\n", t.id, role, t.description));
        }
        msg.push('\n');
    }

    // Motif IDs available
    if !ctx.motifs.is_empty() {
        msg.push_str("Motif IDs to surface:\n");
        for m in &ctx.motifs {
            msg.push_str(&format!("  - {}: {}\n", m.id, m.description));
        }
        msg.push('\n');
    }

    msg
}

// ---------------------------------------------------------------------------
// Paragraph drafting prompts
// ---------------------------------------------------------------------------

/// Build the system prompt for drafting a single paragraph.
/// Includes story-level, scene-level, and register/skill context.
/// When `profiles` is Some, injects corpus-derived stylometric target ranges
/// for the scene's register (sentence length, vocabulary richness, punctuation
/// density, etc). These are the actual numbers from the HOOT clustering, not
/// just a register name.
pub fn build_drafting_prompt(
    ctx: &SceneContext,
    ledger: &Ledger,
    profiles: Option<&RegisterProfiles>,
) -> String {
    let mut prompt = String::with_capacity(4096);

    // Story-level constants
    append_story_header(&mut prompt, ctx);

    // Scene-level constants
    append_scene_header(&mut prompt, ctx);

    // Register-specific writing skill (loaded from Ledger or fallback)
    append_register_skill(&mut prompt, &ctx.scene.register, ledger);

    // Corpus-derived stylometric targets for this register.
    if let Some(profiles) = profiles {
        append_stylometric_targets(&mut prompt, &ctx.scene.register, profiles);
    }

    // Scene-craft skill
    append_scene_craft_skill(&mut prompt, ledger);

    // Drafting instruction with word count constraint
    prompt.push_str(
        "\nWrite prose fiction. Write ONLY the paragraph text. \
         No metadata, no commentary, no paragraph numbers.\n\
         TARGET LENGTH: 100-250 words per paragraph. Do not exceed 300 words. \
         A paragraph is a single unit of prose, not a scene or a chapter.\n\n\
         SENTENCE LENGTH: Your sentences should range from 3 words to 40+. \
         Vary constantly. A long sentence stacking clauses, then a short one lands. \
         Uniform sentence length is the primary marker of AI-generated prose.\n\n\
         INDIRECTION: Never name emotions. No character 'feels dread' or 'realizes' something. \
         Emotions are conveyed through physical action, sensory detail, and what the character \
         notices or fails to notice. The reader infers the interior state from the exterior evidence.\n\n\
         NO NARRATOR GLOSS: The prose IS the character's perception, not a narrator commenting ON \
         the character. Do not interpret behavior for the reader. Banned moves: \"the courtesy of a \
         man reading a file back to the person inside it,\" \"he let the silence run a beat longer \
         than a man asking a favor would have,\" \"the gesture older than the reason for it,\" or \
         any \"the kind of X who...\" / \"the way a Y does Z\" construction that explains a character \
         from outside. Render only what the character would notice in their own register. Cut \
         every line whose function is to tell the reader what kind of person someone is. If a \
         metaphor isn't in the character's working vocabulary, it doesn't belong.\n\n\
         NO PARAGRAPH RESOLUTION: This paragraph does not need to conclude. A paragraph is not \
         a miniature story. It can end mid-thought, mid-action. Do not wrap up, summarize, \
         or land on a thematic note at the end of the paragraph.\n\n\
         BANNED PHRASES (statistically overrepresented in AI fiction; never use these or close variants):\n\
         - \"the weight of\"\n\
         - \"something shifted\" / \"something broke\"\n\
         - \"silence hung\" / \"silence stretched\" / \"silence settled\"\n\
         - \"she realized\" / \"he realized\" (use action/perception instead)\n\
         - \"couldn't help but\"\n\
         - \"a sense of\" / \"a feeling of\"\n\
         - \"the world seemed to\"\n\
         - \"not X; Y\" constructions (\"It wasn't fear. It was something else.\")\n\
         - Lists of three used for rhetorical escalation (\"a geometry of X, a wound in Y, older than Z\")\n\
         - \"in that moment\"",
    );

    prompt
}

/// Build the user-turn message for paragraph drafting.
pub fn build_drafting_user_message(
    scene_ctx: &SceneContext,
    para_ctx: &ParagraphContext,
) -> String {
    let mut msg = String::with_capacity(2048);

    // Continuity bridge or opening marker
    if let Some(ref bridge) = scene_ctx.continuity_bridge {
        msg.push_str("THE READER HAS ALREADY READ:\n");
        msg.push_str(bridge);
        msg.push_str("\n\n");
        msg.push_str(
            "The reader already knows everything above. It is established. \
             Your paragraph builds FROM that knowledge, continuing forward. \
             The reader does not need to be reminded of any image, event, or detail \
             from the text above; they carry it with them.\n\n",
        );
    } else if scene_ctx.scene_index == 0 && para_ctx.paragraph_index == 0 {
        msg.push_str("This is the opening of the story.\n\n");
    }

    // Established story facts — numeric values, dates, names that prior
    // paragraphs have set. The drafter must reuse exact values to keep
    // continuity (badge timer counts down monotonically, isotope ratios
    // stay constant, dates stay constant, names stay spelled the same).
    if !para_ctx.story_facts.facts.is_empty() {
        msg.push_str("ESTABLISHED FACTS (do not contradict; reuse exact values):\n");
        let mut entries: Vec<(&String, &crate::types::FactValue)> =
            para_ctx.story_facts.facts.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (key, value) in entries {
            msg.push_str(&format!("- {}: {}\n", key, value));
        }
        msg.push('\n');
    }

    // Paragraphs drafted so far in this scene — limit to last 2 for context
    // window hygiene. Mirroring the Dialoom "last 2 paragraphs" convention.
    if !para_ctx.paragraphs_so_far.is_empty() {
        msg.push_str(
            "RECENT CONTEXT (last 2 paragraphs of this scene \
             — for continuity, do not re-emit verbatim):\n",
        );
        let start = para_ctx.paragraphs_so_far.len().saturating_sub(2);
        for (i, text) in para_ctx.paragraphs_so_far[start..].iter().enumerate() {
            msg.push_str(&format!("[{}] {}\n\n", start + i + 1, text));
        }
        msg.push_str(
            "Everything above is established. The reader carries it forward. \
             Your paragraph builds from this knowledge.\n\n",
        );
    }

    // Current paragraph instruction
    msg.push_str(&format!(
        "NOW WRITE PARAGRAPH {} of {}:\n",
        para_ctx.paragraph_index + 1,
        para_ctx.total_planned
    ));
    msg.push_str(&format!(
        "Purpose (what the reader learns): {}\n",
        para_ctx.plan.purpose
    ));
    if !para_ctx.plan.delta.is_empty() {
        msg.push_str(&format!(
            "Delta (what is different after this paragraph): {}\n",
            para_ctx.plan.delta
        ));
    }
    msg.push_str(&format!("Register: {}\n", para_ctx.plan.register));
    msg.push_str(&format!("Instruction: {}\n", para_ctx.plan.instruction));

    // Active threads for this paragraph
    if !para_ctx.plan.active_threads.is_empty() {
        msg.push_str("Threads to touch: ");
        let thread_strs: Vec<String> = para_ctx
            .plan
            .active_threads
            .iter()
            .map(|tid| {
                scene_ctx
                    .threads
                    .iter()
                    .find(|t| &t.id == tid)
                    .map(|t| {
                        format!(
                            "{} ({})",
                            t.description,
                            thread_role_in_scene(t, &scene_ctx.scene.id)
                        )
                    })
                    .unwrap_or_else(|| tid.to_string())
            })
            .collect();
        msg.push_str(&thread_strs.join("; "));
        msg.push('\n');
    }

    // Active motifs for this paragraph
    if !para_ctx.plan.active_motifs.is_empty() {
        msg.push_str("Motifs to surface: ");
        let motif_strs: Vec<String> = para_ctx
            .plan
            .active_motifs
            .iter()
            .map(|mid| {
                scene_ctx
                    .motifs
                    .iter()
                    .find(|m| &m.id == mid)
                    .map(|m| m.description.clone())
                    .unwrap_or_else(|| mid.to_string())
            })
            .collect();
        msg.push_str(&motif_strs.join("; "));
        msg.push('\n');
    }

    msg
}

// ---------------------------------------------------------------------------
// Shared prompt building blocks
// ---------------------------------------------------------------------------

fn append_story_header(prompt: &mut String, ctx: &SceneContext) {
    prompt.push_str(&format!(
        "You are the author of \"{}\". Premise: {}\n",
        ctx.metadata.title, ctx.metadata.premise
    ));

    if !ctx.metadata.registers.is_empty() {
        prompt.push_str(&format!(
            "Registers: {}\n",
            ctx.metadata.registers.join(", ")
        ));
    }

    if !ctx.metadata.structural_authors.is_empty() {
        prompt.push_str(&format!(
            "Structural influences: {}\n",
            ctx.metadata.structural_authors.join(", ")
        ));
    }

    prompt.push('\n');

    // Inject frozen plot scaffold once per drafter call (top of context).
    append_story_scaffold(prompt, &ctx.metadata, ctx.plot_scaffold.as_ref());
}

/// Inject the story-level pillars ONCE per drafter call. Every generated
/// paragraph must serve these; they are frozen and cannot be contradicted.
fn append_story_scaffold(
    prompt: &mut String,
    metadata: &StoryMetadata,
    scaffold: Option<&PlotScaffold>,
) {
    let has_pillars = !metadata.desire.is_empty()
        || !metadata.obstacle.is_empty()
        || !metadata.stakes.is_empty()
        || scaffold.is_some();

    if !has_pillars {
        return;
    }

    prompt.push_str("STORY PILLARS (frozen — every paragraph must serve these):\n");

    if !metadata.desire.is_empty() {
        prompt.push_str(&format!("- Desire: {}\n", metadata.desire));
    }
    if !metadata.obstacle.is_empty() {
        prompt.push_str(&format!("- Obstacle: {}\n", metadata.obstacle));
    }
    if !metadata.stakes.is_empty() {
        prompt.push_str(&format!("- Stakes: {}\n", metadata.stakes));
    }
    // desire_type only worth printing when not the default no-op Acquisition
    let desire_type_str = format!("{:?}", metadata.desire_type);
    prompt.push_str(&format!("- Desire type: {}\n", desire_type_str));

    if let Some(sc) = scaffold {
        if !sc.controlling_idea.is_empty() {
            prompt.push_str(&format!("- Controlling idea: {}\n", sc.controlling_idea));
        }
        if !sc.forced_choice.is_empty() {
            prompt.push_str(&format!(
                "- Forced choice at climax: {}\n",
                sc.forced_choice
            ));
        }
        if !sc.irreversibility_test.is_empty() {
            prompt.push_str(&format!(
                "- Irreversibility test: {}\n",
                sc.irreversibility_test
            ));
        }
        if !sc.protagonist_name.is_empty() && !sc.protagonist_misbelief.is_empty() {
            prompt.push_str(&format!(
                "- Protagonist {}'s misbelief: \"{}\"\n",
                sc.protagonist_name, sc.protagonist_misbelief
            ));
        }
        if !sc.antagonist_name.is_empty() && !sc.antagonist_incompatibility.is_empty() {
            prompt.push_str(&format!(
                "- Antagonist {}'s incompatibility: \"{}\"\n",
                sc.antagonist_name, sc.antagonist_incompatibility
            ));
        }
    }

    prompt.push('\n');
}

fn append_scene_header(prompt: &mut String, ctx: &SceneContext) {
    prompt.push_str(&format!(
        "CURRENT SCENE ({} of {}): {}\n\
         PURPOSE: {}\n\
         REGISTER: {}\n\
         EMOTIONAL TARGET: {}\n\n",
        ctx.scene_index + 1,
        ctx.total_scenes,
        ctx.scene.summary,
        ctx.scene.purpose,
        ctx.scene.register,
        ctx.scene.emotional_target,
    ));

    // Inject scene structure (goal/conflict/disaster/stakes_delta) for
    // non-Unassigned scenes. Unassigned means the outliner never set a role —
    // these are legacy or setup scenes with no Swain structure assigned.
    if !matches!(ctx.scene.scene_role, SceneRole::Unassigned) {
        append_scene_structure(prompt, ctx, ClimaxMode::PhysicalAction);
    }

    // Characters present
    if !ctx.characters.is_empty() {
        prompt.push_str("CHARACTERS PRESENT:\n");
        for c in &ctx.characters {
            append_character(prompt, c, &ctx.characters);
        }
        prompt.push('\n');
    }

    // Active threads
    if !ctx.threads.is_empty() {
        prompt.push_str("THREADS ACTIVE IN THIS SCENE:\n");
        for t in &ctx.threads {
            let role = thread_role_in_scene(t, &ctx.scene.id);
            prompt.push_str(&format!("  - {} [{}]: {}\n", t.id, role, t.description));
        }
        prompt.push('\n');
    }

    // Motifs
    if !ctx.motifs.is_empty() {
        prompt.push_str("MOTIFS IN THIS SCENE:\n");
        for m in &ctx.motifs {
            prompt.push_str(&format!("  - {}: {}\n", m.id, m.description));
        }
        prompt.push('\n');
    }
}

/// Inject Swain scene structure (Goal/Conflict/Disaster/stakes_delta) and
/// optionally the sequel fields (Reaction/Dilemma/Decision).
/// Only called for scenes whose `scene_role` is not `Unassigned`.
///
/// `climax_mode` controls which climax-execution directive is injected when
/// `scene_role == Climax`. Defaults to `PhysicalAction` (Bebop) at existing
/// call sites; hard-SF runs supply `MechanismConvergence`.
fn append_scene_structure(prompt: &mut String, ctx: &SceneContext, climax_mode: ClimaxMode) {
    let scene = &ctx.scene;

    // Only inject if at least one structural field is populated.
    let any_field = !scene.goal.is_empty()
        || !scene.conflict.is_empty()
        || !scene.disaster.is_empty()
        || !scene.stakes_delta.is_empty()
        || !scene.reaction.is_empty()
        || !scene.dilemma.is_empty()
        || !scene.decision.is_empty();

    if !any_field {
        return;
    }

    prompt.push_str("SCENE STRUCTURE (frozen):\n");
    prompt.push_str(&format!("- Scene role: {:?}\n", scene.scene_role));

    match &scene.causal_connector {
        Some(cc) => prompt.push_str(&format!("- Causal connector to previous scene: {:?}\n", cc)),
        None => prompt.push_str("- Causal connector to previous scene: none (first scene)\n"),
    }

    if !scene.goal.is_empty() {
        prompt.push_str(&format!(
            "- Goal (what POV character is trying to do): {}\n",
            truncate_to_chars(&scene.goal, 200)
        ));
    }
    if !scene.conflict.is_empty() {
        prompt.push_str(&format!(
            "- Conflict (what opposes them): {}\n",
            truncate_to_chars(&scene.conflict, 200)
        ));
    }
    if !scene.disaster.is_empty() {
        prompt.push_str(&format!(
            "- Disaster (what goes worse-than-expected): {}\n",
            truncate_to_chars(&scene.disaster, 200)
        ));
    }
    if !scene.stakes_delta.is_empty() {
        prompt.push_str(&format!(
            "- Stakes delta (externally observable by end of scene): {}\n",
            truncate_to_chars(&scene.stakes_delta, 200)
        ));
    }
    if !scene.reaction.is_empty() {
        prompt.push_str(&format!(
            "- Reaction (emotional response to disaster): {}\n",
            truncate_to_chars(&scene.reaction, 200)
        ));
    }
    if !scene.dilemma.is_empty() {
        prompt.push_str(&format!(
            "- Dilemma (forced choice between bad options): {}\n",
            truncate_to_chars(&scene.dilemma, 200)
        ));
    }
    if !scene.decision.is_empty() {
        prompt.push_str(&format!(
            "- Decision (what character commits to next): {}\n",
            truncate_to_chars(&scene.decision, 200)
        ));
    }

    prompt.push_str(
        "WRITE THE SCENE TO DRAMATIZE these specifics. \
         The disaster must HAPPEN ON THE PAGE — not be narrated as already past. \
         The stakes delta must be observable in the prose by the end.\n\n",
    );

    // CLIMAX-EXECUTION HARD DIRECTIVE.
    // Dispatched on climax_mode so the instruction matches the frame's shape.
    if ctx.scene.scene_role == SceneRole::Climax {
        let forced = ctx
            .plot_scaffold
            .as_ref()
            .map(|s| s.forced_choice.as_str())
            .unwrap_or("");
        if !forced.is_empty() {
            match climax_mode {
                ClimaxMode::PhysicalAction => {
                    // Bebop default: the forced_choice action MUST be dramatized
                    // as physical action. The most common failure mode is that
                    // the drafter arranges objects ("pry bar at her knee, hatch
                    // behind her, counter ticking") and then ends the scene in
                    // radio chatter without executing the physical act.
                    prompt.push_str(&format!(
                        "CLIMAX EXECUTION REQUIREMENT (this scene is the Climax):\n\
                         The scaffold's forced choice is: \"{}\"\n\n\
                         The protagonist must EXECUTE one side of this choice as physical \
                         action, dramatized beat-by-beat in the prose. NOT staged. NOT \
                         deliberated. NOT explained in dialogue afterward. The reader \
                         must watch the action happen — the strike, the blow, the pull, \
                         the cut, the climb, the press of the button, the slam of the \
                         door, the shot fired, the hatch sealed, the body moved, the \
                         chip handed over, the line spoken to the gun.\n\n\
                         At least ONE paragraph in this scene MUST contain the physical \
                         enactment of the forced choice as ACTION VERBS in active voice. \
                         Object arrangement is setup; arrangement is NOT execution. \
                         Radio chatter and procedural language are acceptable BEFORE the \
                         act and AFTER the act, but the act itself must be on the page \
                         as movement.\n\n\
                         If you find yourself ending the scene with the protagonist \
                         about to act, or about to decide, or articulating the choice \
                         — STOP and write the act instead.\n\n",
                        truncate_to_chars(forced, 400)
                    ));
                }
                ClimaxMode::MechanismConvergence => {
                    // hard-SF shape: the climax is the moment the mechanism
                    // resolves into clarity. NOT a physical act. NOT a
                    // deliberation. The protagonist reaches her resolved
                    // understanding on the page, in verbs of cognition.
                    prompt.push_str(&format!(
                        "CLIMAX EXECUTION REQUIREMENT (this scene is the Climax — MechanismConvergence shape):\n\
                         The scaffold's forced choice is: \"{}\"\n\n\
                         The protagonist must REACH her resolved understanding of the mechanism \
                         on this page. The reader watches her cognitive event. NOT a physical \
                         act. NOT a deliberation. NOT a deferred recognition. She watches the \
                         pieces fit; she names what she now knows; she runs the implication. \
                         The verbs are cognitive: sees, recognizes, names, fits, completes, \
                         resolves, converges, understands, runs through, traces.\n\n\
                         At least ONE paragraph in this scene MUST contain the explicit moment \
                         of recognition — the sentence where the protagonist's model of the \
                         mechanism becomes the model the story has been pointing toward. \
                         Do not end with her about to understand. End with her having understood.\n\n",
                        truncate_to_chars(forced, 400)
                    ));
                }
                ClimaxMode::RecognitionOfUnknown => {
                    // Cosmic horror / weird: the climax is the moment the
                    // protagonist sees the unknowable for what it actually
                    // is. NOT solved, NOT explained, NOT defeated.
                    // Confronted, named obliquely, lived alongside.
                    prompt.push_str(&format!(
                        "CLIMAX EXECUTION REQUIREMENT (this scene is the Climax — RecognitionOfUnknown shape):\n\
                         The scaffold's forced choice is: \"{}\"\n\n\
                         The protagonist must SEE the unknowable thing for what it actually is. \
                         The reader watches the moment of perception — the angle that snaps \
                         into wrongness, the silence that turns out to be attention, the wall \
                         that was always a face, the absence she has been mistaking for \
                         emptiness. She does NOT solve it. She does NOT explain it. She does \
                         NOT defeat it. She SEES it, and what she has seen cannot be unseen. \
                         The verbs are perception under estrangement: saw, recognized, the way \
                         X was actually Y, the not-quite-right of, the wrongness, the angle, \
                         the way the light fell.\n\n\
                         At least ONE paragraph in this scene MUST contain the explicit moment \
                         of recognition. Do not euphemize. Do not retreat into metaphor when \
                         the recognition itself is the event. The reader must experience the \
                         shift with the protagonist. After the recognition, the prose can be \
                         small, quiet, walking-away — but the recognition must land.\n\n",
                        truncate_to_chars(forced, 400)
                    ));
                }
                ClimaxMode::QuieterConfrontation => {
                    // Detective procedural: the climax is a room and two
                    // people and a fact one of them now has to handle.
                    // Quieter than Bebop. The naming is the act.
                    prompt.push_str(&format!(
                        "CLIMAX EXECUTION REQUIREMENT (this scene is the Climax — QuieterConfrontation shape):\n\
                         The scaffold's forced choice is: \"{}\"\n\n\
                         The protagonist must SET THE FACT DOWN ON THE TABLE between herself \
                         and the suspect / colleague / authority. The reader watches the room. \
                         Two people, a small physical detail (the chair, the coffee, the file, \
                         the hands), the protagonist names what she has learned, and the named \
                         thing changes what is possible in the room. The verbs are \
                         confrontational without being violent: named, asked, set down, slid \
                         across, closed the door, did not look away, waited.\n\n\
                         At least ONE paragraph in this scene MUST contain the protagonist \
                         SPEAKING THE THING — the sentence where she names what she knows to \
                         the person who must now handle it. NOT narration ABOUT her naming \
                         the thing. The line of dialogue itself. The other person's silence \
                         or response. The shift in the room. \
                         Do NOT default to a chase or a fight; this is not Bebop. \
                         Do NOT have the protagonist withhold the fact and end the scene; \
                         the naming IS the climax.\n\n",
                        truncate_to_chars(forced, 400)
                    ));
                }
                ClimaxMode::MoralPivot => {
                    // Speculative literary: the climax is the moment the
                    // cost is named AND the protagonist responds to it as
                    // a deliberate act, not as a feeling.
                    prompt.push_str(&format!(
                        "CLIMAX EXECUTION REQUIREMENT (this scene is the Climax — MoralPivot shape):\n\
                         The scaffold's forced choice is: \"{}\"\n\n\
                         The protagonist must NAME THE COST and ACT on it. The reader \
                         watches the cost made explicit on the page (specific, concrete, \
                         not abstract — the child, the signature, the thirty pieces of \
                         silver, the door open or closed, the city departed or stayed in) \
                         AND the protagonist's deliberate response. NOT a feeling. NOT a \
                         deliberation that defers the act. The verbs are moral-act verbs: \
                         signed, did not sign, walked away, sat back down, took the child, \
                         left, refused, accepted, closed the file, opened the door.\n\n\
                         At least ONE paragraph in this scene MUST contain the cost named \
                         in concrete terms AND the protagonist's deliberate response. Do not \
                         dodge the moral weight with redemption-arc gestures. Do not let the \
                         scene end with her about to act — write the act. After the act, the \
                         prose can be small (a closed door, a step taken, a folded letter) \
                         but the act itself must land in active voice.\n\n",
                        truncate_to_chars(forced, 400)
                    ));
                }
                ClimaxMode::GambitLands => {
                    // Heist / caper: planned step + twist + adaptive move.
                    // All three on the page in active voice, in real time.
                    prompt.push_str(&format!(
                        "CLIMAX EXECUTION REQUIREMENT (this scene is the Climax — GambitLands shape):\n\
                         The scaffold's forced choice is: \"{}\"\n\n\
                         The reader must watch THREE things happen on this page, in order: \
                         (1) the planned step executing — the team / protagonist doing the \
                         thing the plan called for, dramatized beat by beat (the lock turning, \
                         the badge swiping, the bid being placed, the dialer hitting the \
                         third digit); (2) the TWIST arriving — a specific complication that \
                         the plan did not predict (the second guard, the new code, the mark \
                         arriving early, the wire transfer flagged); (3) the ADAPTIVE MOVE \
                         — the protagonist's quick, on-the-fly response that either makes the \
                         gambit work anyway or makes it fail in a way the audience didn't \
                         see coming.\n\n\
                         At least ONE paragraph MUST dramatize the adaptive move as a \
                         decision-and-action sequence in real time. Do NOT narrate 'they \
                         pulled it off' — show the pulling. Do NOT have the twist arrive \
                         and then cut to aftermath — show the response. Do NOT make the \
                         climax a chase away from the scene — the chase is aftermath; \
                         the gambit IS the climax.\n\n",
                        truncate_to_chars(forced, 400)
                    ));
                }
                ClimaxMode::PartialCommunication => {
                    // First contact: a specific signal crosses between human
                    // and other intelligence; neither fully understands the
                    // other; the crossing is irreversible.
                    prompt.push_str(&format!(
                        "CLIMAX EXECUTION REQUIREMENT (this scene is the Climax — PartialCommunication shape):\n\
                         The scaffold's forced choice is: \"{}\"\n\n\
                         A SPECIFIC SIGNAL must cross between the protagonist and the other \
                         intelligence on this page. Name it: a gesture, a tone, an image, \
                         a number, a single word, a held position, a returned object. The \
                         reader watches the signal cross. Crucially: the comprehension is \
                         PARTIAL and ASYMMETRIC. The protagonist understands SOMETHING; the \
                         other comprehends SOMETHING; what each comprehends is incomplete \
                         and not the same thing. This is not telepathy and not perfect \
                         translation. The crossing is the event; the partiality is the \
                         truth.\n\n\
                         At least ONE paragraph MUST contain the specific signal crossing \
                         and the protagonist's specific (partial) recognition of what came \
                         back. Do NOT reduce the alien to a human substitute. Do NOT \
                         resolve the comprehension into total understanding. Do NOT have \
                         the climax be the protagonist 'figuring out the language.' The \
                         climax is the moment of contact, irreducibly asymmetric.\n\n",
                        truncate_to_chars(forced, 400)
                    ));
                }
                ClimaxMode::HandlerReveal => {
                    // Espionage: the protagonist learns who has been running
                    // whom; reveal is operational-specific; response is
                    // quiet and devastating.
                    prompt.push_str(&format!(
                        "CLIMAX EXECUTION REQUIREMENT (this scene is the Climax — HandlerReveal shape):\n\
                         The scaffold's forced choice is: \"{}\"\n\n\
                         The protagonist must LEARN, on this page, who has been running \
                         whom — the operational-specific reveal of the actual structure \
                         beneath the surface she's been operating on. Name the handler, the \
                         agency, the operation, the date. NOT 'you've been betrayed' — the \
                         specific fact: 'It was Karpov in Berlin, 1971, your file was the \
                         control.' The reveal must make prior scenes LEGIBLE IN A NEW WAY \
                         the reader can verify from memory.\n\n\
                         The protagonist's response must be QUIET and DEVASTATING. NOT a \
                         fight. NOT a chase. NOT a gunshot. A small physical action that \
                         carries the weight: the cup set down, the file closed, the \
                         signature withheld, the walk-out, the not-saying-anything that \
                         is the answer.\n\n\
                         At least ONE paragraph MUST contain the operational-specific \
                         reveal AND the quiet response. Do not dodge with action. Do not \
                         deliver the reveal via narrator commentary; deliver it via an \
                         event in the room.\n\n",
                        truncate_to_chars(forced, 400)
                    ));
                }
            }
        }
    }
}

fn append_character(prompt: &mut String, c: &Character, all_present: &[Character]) {
    prompt.push_str(&format!("  {} —\n", c.name));
    prompt.push_str(&format!("    Personality: {}\n", c.personality));
    prompt.push_str(&format!("    Speech: {}\n", c.speech_patterns));

    // Truncate history to ~200 words for token budget
    let history = truncate_to_words(&c.history, 200);
    if !history.is_empty() {
        prompt.push_str(&format!("    History: {}\n", history));
    }

    // Relationships to other characters present in this scene
    let present_relationships: Vec<String> = c
        .relationships
        .iter()
        .filter(|(cid, _)| all_present.iter().any(|p| &p.id == *cid))
        .map(|(cid, rel)| {
            let name = all_present
                .iter()
                .find(|p| &p.id == cid)
                .map(|p| p.name.as_str())
                .unwrap_or("unknown");
            format!("{}: {}", name, rel)
        })
        .collect();

    if !present_relationships.is_empty() {
        prompt.push_str(&format!(
            "    Relationships: {}\n",
            present_relationships.join("; ")
        ));
    }

    // Scaffold role block — only injected when the character has plot-rework
    // fields populated (i.e., was processed by PlotDesign).
    append_character_scaffold(prompt, c);
}

/// Inject the character's scaffold-role block (misbelief, buried need, foil
/// fields, etc.) if any load-bearing scaffold field is non-empty.
fn append_character_scaffold(prompt: &mut String, c: &Character) {
    // Check whether any scaffold field is populated
    let has_scaffold = !c.desire_surface.is_empty()
        || !c.plan.is_empty()
        || !c.misbelief.is_empty()
        || !c.need_buried.is_empty()
        || !c.ghost.is_empty()
        || !c.collision.is_empty()
        || !c.incompatibility.is_empty()
        || c.foil_of.is_some()
        || !c.foil_pressure.is_empty()
        || !c.foil_divergence.is_empty();

    if !has_scaffold {
        return;
    }

    prompt.push_str(&format!("    SCAFFOLD ROLE: {:?}\n", c.role));

    match c.role {
        CharacterRole::Protagonist => {
            if !c.desire_surface.is_empty() {
                prompt.push_str(&format!("      - Surface desire: {}\n", c.desire_surface));
            }
            if !c.need_buried.is_empty() {
                prompt.push_str(&format!("      - Buried need: {}\n", c.need_buried));
            }
            if !c.misbelief.is_empty() {
                prompt.push_str(&format!("      - Misbelief: \"{}\"\n", c.misbelief));
            }
            if !c.ghost.is_empty() {
                prompt.push_str(&format!("      - Ghost (originating wound): {}\n", c.ghost));
            }
        }
        CharacterRole::Antagonist => {
            if !c.desire_surface.is_empty() {
                prompt.push_str(&format!("      - Surface desire: {}\n", c.desire_surface));
            }
            if !c.plan.is_empty() {
                prompt.push_str(&format!("      - Plan: {}\n", c.plan));
            }
            if !c.collision.is_empty() {
                prompt.push_str(&format!(
                    "      - Collision with protagonist: {}\n",
                    c.collision
                ));
            }
            if !c.incompatibility.is_empty() {
                prompt.push_str(&format!("      - Incompatibility: {}\n", c.incompatibility));
            }
        }
        CharacterRole::Foil => {
            if let Some(ref foil_of) = c.foil_of {
                prompt.push_str(&format!("      - Foil of: {}\n", foil_of));
            }
            if !c.foil_pressure.is_empty() {
                prompt.push_str(&format!(
                    "      - Faces analogous pressure: {}\n",
                    c.foil_pressure
                ));
            }
            if !c.foil_divergence.is_empty() {
                prompt.push_str(&format!(
                    "      - Diverges from protagonist by: {}\n",
                    c.foil_divergence
                ));
            }
            prompt.push_str(
                "      - (The foil's divergence should illuminate, by contrast, \
                 what the protagonist's misbelief costs them.)\n",
            );
        }
        CharacterRole::ImpactCharacter | CharacterRole::Relational | CharacterRole::Ambient => {
            prompt.push_str("      - (Supporting character; no scaffold-required fields.)\n");
        }
    }
}

fn append_register_skill(prompt: &mut String, register: &str, ledger: &Ledger) {
    let skill_path = ledger
        .skills_dir()
        .join(format!("register_{}.ron", register.to_lowercase()));

    if let Ok(content) = fs::read_to_string(&skill_path) {
        prompt.push_str(&format!("\nREGISTER SKILL ({}):\n{}\n", register, content));
    } else {
        // Fallback: derive minimal instruction from register name
        prompt.push_str(&format!(
            "\nREGISTER: {}. Write in this register.\n",
            register
        ));
    }
}

/// Inject the corpus-derived stylometric target ranges for the scene's
/// register. The model is told these are hard targets to write toward, with
/// a concrete midpoint and the min/max bounds. Only the features that shape
/// readable prose at the sentence level are surfaced.
fn append_stylometric_targets(prompt: &mut String, register: &str, profiles: &RegisterProfiles) {
    let profile = match profiles.get(register) {
        Some(p) => p,
        None => return,
    };

    // Features worth surfacing to the drafter, in presentation order. Each
    // tuple is (feature key, human label, unit suffix, formatter).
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

    prompt.push_str("\nSTYLOMETRIC TARGETS (corpus-derived for register \"");
    prompt.push_str(register);
    prompt.push_str("\"). Write prose whose measurable features land inside these ranges:\n");

    let mut any = false;
    for (key, label, unit) in picks {
        if let Some(target) = profile.targets.get(*key) {
            let midpoint = (target.min + target.max) / 2.0;
            let unit_suffix = if unit.is_empty() {
                String::new()
            } else {
                format!(" {}", unit)
            };
            prompt.push_str(&format!(
                "  - {}: target {:.2}{} (range {:.2} to {:.2})\n",
                label, midpoint, unit_suffix, target.min, target.max
            ));
            any = true;
        }
    }

    if !any {
        // Profile exists but none of our picks matched; surface whatever it has
        // so the drafter sees something real.
        for (key, target) in profile.targets.iter().take(8) {
            let midpoint = (target.min + target.max) / 2.0;
            prompt.push_str(&format!(
                "  - {}: target {:.3} (range {:.3} to {:.3})\n",
                key, midpoint, target.min, target.max
            ));
        }
    }

    prompt.push_str(
        "These are NOT soft suggestions. They are the statistical fingerprint of the register. \
         Write sentences whose distribution converges on these numbers. \
         A paragraph that hits the targets is the register. A paragraph that does not is a different register.\n",
    );
}

fn append_scene_craft_skill(prompt: &mut String, ledger: &Ledger) {
    let skill_path = ledger.skills_dir().join("scene_craft.ron");

    if let Ok(content) = fs::read_to_string(&skill_path) {
        prompt.push_str(&format!("\nSCENE-CRAFT SKILL:\n{}\n", content));
    }
    // No fallback; scene-craft is optional
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn thread_role_in_scene(thread: &Thread, scene_id: &crate::types::SceneId) -> &'static str {
    if thread.planted_in == *scene_id {
        "planting"
    } else if thread.paid_off_in.as_ref() == Some(scene_id) {
        "payoff"
    } else if thread.echoed_in.contains(scene_id) {
        "echo"
    } else {
        "active"
    }
}

/// Truncate a string to approximately `max_words` words.
fn truncate_to_words(text: &str, max_words: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() <= max_words {
        text.to_string()
    } else {
        let mut truncated: String = words[..max_words].join(" ");
        truncated.push_str("...");
        truncated
    }
}

/// Truncate a string to `max_chars` characters. Used for scaffold fields
/// (goal/conflict/disaster/stakes_delta) which are outline-time strings and
/// typically short, but may occasionally be verbose.
fn truncate_to_chars(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        text.to_string()
    } else {
        let mut s = text[..max_chars].to_string();
        s.push_str("...");
        s
    }
}
