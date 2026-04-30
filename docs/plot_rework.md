# HOLLER Plot Generation Rework

**Status:** Design proposal. No code changes yet. Intended as the spec Jess reviews before implementation.
**Date:** 2026-04-20

## 1. Summary of Current Gap

HOLLER produces technically competent prose and narratively thin stories. Across three recent sans-LoRA runs (`runs/opus-4-7-sans-{1,2,3}`), the protagonist voice was strong, the objects on the page were specific, and the endings trailed off without meaning. The diagnosis from Jess was terse and correct: "this is just an idea for a thing. What is the actual plot, who is the antagonist, what are the protagonist's flaws?"

The pipeline treats plot as a serialization problem. The outliner prompt (`holler-core/src/prompts/outlining.rs`) asks the model to produce a JSON object with desire, obstacle, stakes, a character list, a scene list, threads, and motifs in a single call. The JSON schema (`holler-core/src/types/story.rs`) validates the presence of these fields but not their structural fitness for plot. A valid outline under the current schema can have:

- No named antagonist (an institutional `obstacle` string suffices)
- Characters whose flaws are adjective lists with no causal connection to events
- Scenes connected only by `precedes` (a sequential pointer, no causal semantics)
- No midpoint reversal
- A climax that is a description of action, not a forced choice

All three sans-* runs passed the current outline validator. All three Jess flagged as plot-thin. The schema is the leak.

## 2. Research Findings

The state of the art on LLM plot generation decomposes neatly into three questions: how to plan, what to plan, and how to prevent resolution before the climax. Sources cited inline; full ledger at the end.

### 2.1 Plan-before-prose is the single load-bearing mechanism

Dramatron (Mirowski et al., DeepMind, CHI 2023, arXiv:2209.14958) established the hierarchical chain that every subsequent system extends: logline → title + characters → plot beats → locations → dialogue. The plan is generated first and injected as frozen prefix context into every downstream call. The drafter never regenerates the plan. This single architectural choice is what separates plan-driven generation from flat prompting. Evaluations with 15 industry professionals showed Dramatron output was usable as a co-writing substrate; flat-prompted baselines were not.

Re3 (Yang et al., EMNLP 2022, arXiv:2210.06774) adds a generate-rank-edit loop per passage: N candidates generated, two-axis reranking (plot coherence, premise relevance), consistency editing pass against accumulated state. Reported 14% absolute gain in plot coherence and 20% in premise relevance over flat baselines. The signal here is that a single generation is insufficient; the model needs to be asked to pick among its own outputs using a scoring call.

DOC (Yang et al., ACL 2023, arXiv:2212.10077) extends Re3 with a three-level breadth-first outline where each node carries character state and an event. Gains 22.5% on plot coherence, 28.2% on outline relevance over Re3. The three-level nesting is the load-bearing change: drafting is execution against a detailed spec, not invention.

Agents' Room (arXiv:2410.02603, 2024) splits planning into specialist agents with a shared scratchpad: world-building agent, character agent, plot agent each write to the same structured record before writing agents read it. Preferred by expert evaluators over single-agent baselines.

### 2.2 Craft frameworks that translate to prompt constraints

Nine frameworks surveyed. Three are high-tractability for LLM pipelines, two are medium, four are low. The three that should be wired into HOLLER:

**Scene-Sequel (Dwight Swain, 1965).** Every active unit has Goal / Conflict / Disaster; every reactive unit has Reaction / Dilemma / Decision. The Decision of one scene must produce the Goal of the next. This is directly a six-field schema with an explicit inter-scene causal hook. Highest mapping fidelity to HOLLER's scene objects.

**But-Therefore (Parker/Stone).** Scenes are connected by "but" (reversal) or "therefore" (consequence). "And then" is rejected as a non-causal connector. A deterministic validator can walk scene transitions and flag any chain that reduces to "and then." Cheap to implement, high signal-to-noise.

**Five Commandments (Shawn Coyne, Story Grid).** Every scene, act, and story must contain Inciting Incident → Progressive Complication → Crisis → Climax → Resolution, in order. The Crisis is explicitly binary — "this or that, with real cost to each." This is the sharpest single structural constraint in the entire craft-writing corpus: it's parseable, checkable, and directly opposed to fade-out endings.

Medium-tractability: Harmon Story Circle (good for short stories, 8 named positions), McKee Controlling Idea (useful as system-level constraint at climax only).

Low-tractability: Save the Cat (genre assumptions clash with literary fiction), Dramatica (too complex without multi-agent architecture), Truby full 22 steps (too granular for prospective constraint), rationalist fiction (enforces anti-patterns rather than patterns).

### 2.3 Failure modes LLMs exhibit by default

Three specific failures, each with a measured cause.

**Situational rather than agentive conflict.** "Too Good to be Bad" (arXiv:2511.04962) measured the RLHF penalty: models take their steepest capability drop between "flawed-but-good" and "egoist" character levels, with "Deceitful" and "Manipulative" scoring the highest per-trait penalty. The alignment gradient suppresses the traits that make antagonists work. Output substitutes superficial aggression or institutional haze for strategic opposition. "Lost in Stories" (arXiv:2603.05890) adds: LLMs fail to track persistent character intentionality under closed-world assumptions, meaning they cannot hold "what the antagonist wants" separate from "what the protagonist needs to face" across a long generation.

**Flaw as trait list rather than plot engine.** The training distribution for character description — author interviews, character wikis, writing advice blogs — is dominated by adjective-list form. Causal mechanisms from flaw to event appear rarely and require long-range reasoning that isn't optimized. Models produce "stubborn, guarded, cynical" and skip "her stubbornness causes her to ignore the warning at scene 4, which produces the midpoint disaster."

**Premature resolution / fade-out endings.** "Spoiler Alert" (arXiv:2604.09854) quantified it: professional New Yorker fiction maintains a late-stage "no-rate" (unpredictability of ending) of 0.607; LLM stories drop to 0.215. After a narrative peak that raises a question, LLMs resolve it within 23% of subsequent text; professional writers retain 52% of peak tension deliberately. The failure is mechanical, not stylistic: LLMs resolve because resolving is the local next-token maximum, and nothing in the training signal treats partial resolution as costly. RLHF reward for coherent / satisfying / non-distressing endings compounds the problem.

The fix in every case is the same: use prompt constraints to make resolution structurally impossible until the right moment.

### 2.4 The consolidated takeaway

Every mechanism that moves the needle on plot quality is a form of "decompose the plan, freeze it, inject it into every call." The specific decomposition that has empirical support:

1. Separate plot planning from outline serialization (Dramatron's stage split).
2. Generate plan components in parallel or sequence and merge (Agents' Room).
3. Validate the plan against structural constraints before drafting (this is the frontier — no deployed system does this rigorously; it's the HOLLER-shaped opportunity).
4. Inject the plan as frozen context into drafting (Dramatron, Re3, DOC).
5. Rank/rerank drafted passages against the plan (Re3).
6. Validate narrative tension post-drafting (no deployed system; the ending-reviewer pass I built is the closest analog).

## 3. HOLLER-Specific Gap Analysis

Walking through what the current schema and prompts permit vs. what plot requires.

### 3.1 Antagonist is an `obstacle` string, not a character

`holler-core/src/prompts/outlining.rs:32-35` permits: "obstacle: What PREVENTS them? Must be ACTIVE: a person, institution, or force that is doing something."

An institution satisfies this. "The company blocked her transfer" passes. So does "the diagnosis." Neither is an antagonist with their own agenda. Reading the sans-2 story map (`runs/opus-4-7-sans-2/story_map.ron:15`), the obstacle field is actually strong: "Kira Holloway, the defense attorney, is actively probing the conflict via Margot's sister." Kira IS a named person with a specific action. But:

- Kira's entry in `characters` (`runs/opus-4-7-sans-2/story_map.ron:64-85`) has `personality` and `speech_patterns` but no `desire`, no `plan`, no `collision_point`, no `incompatibility_statement`. The outline gives her a personality, not a goal.
- The schema permits obstacles that are purely institutional. The prompt says "active" but defines that word permissively.

Fix: promote `obstacle` to a required `antagonist` character with dedicated schema fields, enforced at the prompt level and validated structurally.

### 3.2 Flaws are color, not engine

`holler-core/src/types/story.rs:120-130` defines Character with: `history`, `personality`, `speech_patterns`, `mentions`, `avoids`, `relationships`. No `flaw` field. No `misbelief`. No causal hook from a character attribute to a plot event.

The prompt `outline_system_prompt` (`outlining.rs:60-108`) does not instruct the model to generate flaws. It asks for personality and speech patterns. A protagonist whose weakness is never schema-tracked will have prose-level weakness at best and plot-level weakness never — because no field makes the drafter aware of it as a causal engine.

Reading sans-2's Margot character: `personality` says "Competent, watchful, habitually discreet. Keeps a tidy internal ledger." That's adjective prose. Nowhere in her schema is it stated: "Margot believes that handling her own problems in private is moral strength. That belief is what causes her to take the assignment instead of reporting the conflict. That belief is what will produce the midpoint disaster."

Fix: add `misbelief`, `desire_surface`, `need_buried` as required protagonist fields. Add `plan` as required antagonist field.

### 3.3 Scene causality is not enforced

`holler-core/src/types/story.rs:132-145` defines Scene with `summary`, `purpose`, `register`, `characters_present`, `foreshadowing_plants`, `foreshadowing_payoffs`, `motifs`, `emotional_target`, `precedes`, `estimated_paragraphs`.

`precedes: Option<SceneId>` is a sequential pointer. It says "scene N comes before scene N+1." It does not say WHY. There is no `caused_by`, no `causal_connector`, no Scene-Sequel structure (goal / conflict / disaster / reaction / dilemma / decision).

`purpose` is framed epistemically ("what the reader learns"). That is the right instinct for prose-level drafting, but it strips the plot-level causal structure. A scene's purpose in plot terms is to advance the protagonist's goal or block it, creating the Decision that becomes the next scene's Goal. The schema does not capture that.

Reading sans-2's scene 4 (day four, the revelation): `purpose` is "the reader discovers what the case is actually about, and the stakes expand beyond Margot's certification into a moral register she has been refusing to enter." That's perceptual. But in plot terms, this scene is the midpoint reversal: Margot's goal (finish the transcript, keep her certification) was the surface. The new goal (or the unacknowledged one) is now moral. The schema records the reader's discovery; it does not record the protagonist's new Goal / Conflict, nor does it force the next scene to begin with that new Goal.

Fix: add `goal`, `conflict`, `disaster`, `causal_connector` fields to Scene. Require causal_connector to be "but" or "therefore." Validate that each scene's disaster produces the next scene's goal.

### 3.4 Stakes are schema-validated for presence, not for fitness

`outlining.rs:33-35` says stakes must be "concrete and consequential." The schema (`story.rs:113-115`) stores it as `String`. The prompt enforces no test. A stakes string like "she will be unhappy" passes.

Fix: add a PlotCheck validator (see §4.4) that asks an LLM judge whether the stakes are (a) externally observable (not internal emotion), (b) caused by the antagonist's success, (c) consequential to the protagonist's concrete life.

### 3.5 No midpoint or forced-choice requirement

`holler-core/src/types/story.rs:21-37` defines BeatType with Reversal, Climax, AttemptAndFailure, etc. But Beat is only populated if the user provides a `beat_template_path`. In the default run (no template), `beats: Vec<Beat>` is empty.

The prompt `outline_system_prompt` does not require the outline to contain a midpoint reversal. The NARRATIVE_REQUIREMENTS block does not require a forced choice at the climax.

Reading sans-2: scene 8 (day seven, the cross-examination) is arguably the midpoint. Scene 10 (day eight, filing) is the climax. Neither is tagged structurally. The climax is described as "Margot certifies the transcript, signs, files electronically, watches the timestamp land twelve minutes inside the window. An email confirms the certification renewal is queued. She closes the laptop." This is resumption of routine — exactly the fade-out failure mode the research quantified. There was no forced choice. The outline schema did not require one.

Fix: require `midpoint_scene` and `climax_scene` pointers in the StoryMap metadata. Require the climax scene to contain a `forced_choice` field stating the binary.

### 3.6 No plot-level validation pass

The editor stack I recently added (`holler-core/src/editor/artifacts.rs`, `lexical.rs`, `ending_reviewer.rs`) runs after drafting. It catches prose-level issues: duplicated paragraphs, device repetition, fade-out endings at the sentence level. Nothing analogous runs against the STORY MAP before drafting. A structurally flawed outline → 30-60 minutes of Opus drafting produces prose that cannot be saved by editing. Catching the problem at the map level costs one or two additional LLM calls; catching it at drafting costs the whole run.

This is where the editor-stack pattern extends naturally: a pre-drafting PlotCheck stage that runs N validators against the StoryMap and flags issues for re-outlining.

### 3.7 No "and-then" detection

`outlining.rs` does not warn the model against "and-then" scene chains. The schema does not surface connectors. There is no way, at any stage, to catch a plot where scene 3 happens for reasons unrelated to scene 2.

Fix: add causal_connector to Scene schema; add a deterministic validator that walks the chain.

## 4. Proposed Architecture

Opinionated single proposal. Not a menu.

### 4.1 Split Outlining into PlotDesign → OutlineDevelopment

Currently `Outliner::generate_outline` (`holler-core/src/integration/outliner.rs:58`) does two things in sequence: generate premise (via Loom fan-out), develop full outline (single Opus call). The outline call has to invent plot, characters, scenes, threads, motifs, and serialize to JSON all at once. DSR screenwriting (arXiv:2510.23163, 2025) demonstrated the "task coupling dilemma": asking one call to optimize for plot construction AND formatting degrades both.

Proposed split:

```
Stage 1a: Premise generation (existing, unchanged)
Stage 1b: PlotDesign (NEW) — four focused calls:
  1b.i.   Antagonist sheet:    name, desire, plan, collision, incompatibility
  1b.ii.  Protagonist sheet:   misbelief, desire_surface, need_buried, ghost
  1b.iii. Causal spine:        inciting → complication → midpoint-disaster → crisis-binary → climax-choice → resolution
  1b.iv.  Controlling idea:    one-sentence theme + forced-choice binary at climax
Stage 1c: OutlineDevelopment (existing, but prompts receive 1b as frozen context)
```

Stage 1b is the hard-thinking stage. Each sub-call is scoped to one structural element and gets the premise + prior sub-call outputs as prefix. The output of 1b is a PlotScaffold object that becomes part of the StoryMap.

Loom fan-out can run at the causal spine step (N spines generated, best selected) since that's the single highest-leverage call.

### 4.2 Schema additions

New Rust types (`holler-core/src/types/story.rs`):

```rust
pub enum CharacterRole {
    Protagonist,
    Antagonist,
    ImpactCharacter,  // Dramatica's change agent
    Relational,
    Ambient,
}

pub struct Character {
    // ... existing fields ...
    pub role: CharacterRole,
    pub desire_surface: String,       // what they think they want
    pub plan: Option<String>,         // antagonist only: how they intend to get it
    pub misbelief: Option<String>,    // protagonist: "because X happened, I must Y"
    pub need_buried: Option<String>,  // protagonist: what they actually need
    pub ghost: Option<String>,        // protagonist: past wound driving misbelief
    pub collision: Option<String>,    // antagonist: specific moment their plan hits protagonist's goal
    pub incompatibility: Option<String>, // antagonist: one-sentence goal-conflict statement
}

pub enum CausalConnector {
    Therefore,  // consequence
    But,        // reversal
    MeanwhileAntagonist,  // cross-cutting to antagonist's thread
}

pub struct Scene {
    // ... existing fields ...
    pub goal: String,              // Swain scene: what POV character tries
    pub conflict: String,          // what opposes
    pub disaster: String,          // what went worse-than-expected
    pub causal_connector: CausalConnector,  // to next scene
    pub scene_role: SceneRole,     // Inciting|Complication|Midpoint|Crisis|Climax|Resolution|Ambient
}

pub struct StoryMap {
    // ... existing fields ...
    pub controlling_idea: String,      // McKee: single sentence theme
    pub forced_choice: String,         // climax binary: X vs Y
    pub midpoint_scene_id: Option<SceneId>,
    pub climax_scene_id: Option<SceneId>,
}
```

### 4.3 Prompt additions

`holler-core/src/prompts/outlining.rs` gets four new prompt constants for PlotDesign's sub-calls. Each enforces one structural constraint:

- `ANTAGONIST_SHEET_SYSTEM`: includes "State one thing the antagonist wants that is structurally incompatible with what the protagonist wants. Not inconvenient — incompatible: both cannot have it simultaneously."
- `PROTAGONIST_SHEET_SYSTEM`: includes "The misbelief must have the form: 'Because X happened, the world is Y, therefore I must Z.' It must be a belief the protagonist would state out loud if pressed."
- `CAUSAL_SPINE_SYSTEM`: includes "The midpoint disaster must be caused by the protagonist's misbelief, not by external circumstance. Could the same disaster happen to a character who does not believe [misbelief]? If yes, rewrite the disaster."
- `CONTROLLING_IDEA_SYSTEM`: includes "The climax must force a binary choice between [X, derived from desire_surface] and [Y, derived from need_buried]. The protagonist cannot have both. State the binary."

The existing `outline_system_prompt` (for stage 1c) gets new required fields in its JSON schema description, and a new section:

```
CAUSAL CONNECTOR RULE: Every scene after the first must specify a causal_connector to its predecessor: either "therefore" (the predecessor's disaster produces this scene's goal) or "but" (this scene reverses or complicates the predecessor). The connector "and then" is never valid. If no causal relationship exists between two scenes, cut one of them.
```

### 4.4 New pipeline stage: PlotCheck

Inserted between StoryMapConstruction and Drafting. Runs N validators against the populated StoryMap. Each validator produces a pass/fail with a description of the failure. If any critical validator fails, the StoryMap is rejected and the pipeline either re-prompts the outliner (up to a retry budget) or stops with an error.

Validators (all run in parallel, analogous to the editor stack):

1. **Antagonist validator** (LLM judge): "Does the StoryMap contain a character with `role: Antagonist` whose `desire_surface` and `plan` are incompatible with the protagonist's `desire_surface`? Cite the incompatibility statement. Respond PASS or FAIL with reason."

2. **Causal chain validator** (deterministic + LLM): walk scenes in order, verify each has a causal_connector, flag any "therefore" chain where the predecessor's disaster does not plausibly produce this scene's goal. LLM judge called only on edges that pass the structural check.

3. **Flaw-disaster validator** (LLM judge): "The midpoint disaster must be caused by the protagonist's misbelief. Given misbelief=[X], could disaster=[Y] happen to a character who does not believe [X]? Respond PASS if no, FAIL if yes."

4. **Forced-choice validator** (LLM judge): "Does the climax scene force a binary choice between the protagonist's desire_surface and need_buried? Quote the scene. State the binary. Respond PASS or FAIL."

5. **Five Commandments validator** (deterministic): scene_role fields must include Inciting → Complication → Midpoint → Crisis → Climax → Resolution in story order. Missing beats = FAIL.

6. **Stakes concreteness validator** (LLM judge): "Is the stakes field externally observable (something in the world changes), caused by antagonist success, and concrete? Respond PASS or FAIL."

7. **And-then detector** (deterministic): parse scene connectors, flag any chain that is effectively sequential without causal load.

Failures re-prompt the outliner with the specific failure message (up to 2 retries). After retry budget exceeded, fail the pipeline with a detailed report.

This stage costs ~6-8 additional LLM calls per run (most of them cheap Sonnet calls). Pays for itself the first time it catches a bad outline.

### 4.5 New post-drafting pass: PlotCoherence

Extends the existing editor stack. Reads the full draft and the StoryMap, asks: "Did the scene labeled [midpoint] in the StoryMap actually contain the midpoint disaster described? Did the climax actually force the binary? Did the protagonist's misbelief show up as an observable action pattern, not just as narrator commentary?"

This slots into `holler-core/src/editor/pipeline.rs::run_test_reader` alongside the artifact, lexical, and ending-reviewer passes. It produces issues that flow through the standard aggregator + TargetedRevision path.

### 4.6 Drafter prompt: frozen plan injection

Currently `holler-core/src/drafting/scene_drafter.rs` receives scene-level context. The proposal: every drafter call additionally receives, in its system prompt, a frozen PlotScaffold section containing:

- Protagonist misbelief (one sentence)
- Antagonist desire + plan (two sentences)
- Controlling idea (one sentence)
- Forced choice at climax (one sentence)
- This scene's goal / conflict / disaster / causal_connector

The drafter is instructed: "These fields are frozen. Do not drift from them. If the scene you are writing contradicts any of these, stop."

### 4.7 Final architecture

```
Outlining
├── 1a. Premise generation (Loom fan-out, existing)
├── 1b. PlotDesign (NEW)
│   ├── 1b.i  Antagonist sheet
│   ├── 1b.ii Protagonist sheet
│   ├── 1b.iii Causal spine (Loom fan-out: N candidates, best selected)
│   └── 1b.iv Controlling idea
└── 1c. OutlineDevelopment (existing prompt, new schema fields)

StoryMapConstruction (existing)

PlotCheck (NEW, analogous to editor stack)
├── Antagonist validator
├── Causal chain validator
├── Flaw-disaster validator
├── Forced-choice validator
├── Five Commandments validator
├── Stakes concreteness validator
└── And-then detector
[On failure: re-prompt outliner up to N times; on exhaustion: fail run]

Drafting (existing, with frozen PlotScaffold injection)
Revision (existing)
TestReader + PlotCoherence (NEW pass, joins artifact/lexical/ending stack)
TargetedRevision (existing)
BlindReview (existing)
Complete
```

## 5. Open Questions for Jess

1. **Fan-out granularity in PlotDesign.** Four sub-calls (antagonist, protagonist, causal spine, controlling idea) vs one mega-prompt that asks for all four structured fields at once. Agents' Room suggests fan-out wins quality; cost is roughly 4x. Preference?

2. **Retry budget on PlotCheck.** If an outline fails validation, how many times do we re-prompt before giving up? 2 retries is what the editor stack uses. 3 gives the model more room; 1 saves compute. What feels right?

3. **Misbelief visibility to drafter.** Dramatron injects the full plan into every downstream call. The alternative is to keep misbelief/need as planner-only metadata and let the drafter infer them from action. Research says visible wins quality; Jess's taste might prefer withheld for literary subtlety. Flag.

4. **Register-specific overrides.** The research frameworks are kinetic-story-biased (Save the Cat, Harmon, Scene-Sequel). Literary-realism registers sometimes permit Crisis that is internal/perceptual rather than binary action. Do we need a per-register relaxation on the forced-choice validator, or does the schema hold for all registers? Current lean: hold the schema; literary realism can still stage binary choices, just with quieter stakes.

5. **BeatType for static-desire stories.** Existing BeatType enum has a parallel set (Recognition, Deepening, Recursion, Intensification, Dissolution) for knowledge/being-type desires. Does the new schema need parallel fields (e.g., `recognition_scene_id` instead of `midpoint_scene_id`) for those desire types, or does one structural spine serve both? Research frameworks assume kinetic; this is where HOLLER would be extending the literature.

6. **Controlling idea as generation input vs validation check.** McKee says the controlling idea is best discovered in retrospect, not prospectively enforced. The proposal above uses it as both. Alternative: generate it during PlotDesign, expose it to the drafter, but do not use it as a PlotCheck gate. Soft vs hard constraint.

7. **Loom fan-out on causal spine.** Recommendation is yes (this is the highest-leverage single call). But HOLLER's Loom selection model is Opus-based, and selecting among causal spines requires judgment about plot structure. Does the existing Opus selector work, or does this stage need a specialized "plot critic" selector prompt?

8. **Implementation order.** Three subsystems (PlotDesign, PlotCheck, PlotCoherence). Correct order is **PlotDesign first**, because PlotCheck's validators consume schema fields (scene_role, forced_choice, misbelief, etc.) that PlotDesign produces. PlotCheck second. PlotCoherence third (post-drafting, extends the known editor stack). An earlier draft of this doc had the order reversed; the adversarial review caught the dependency.

## 6. Review Integration

Two reviews (constructive + adversarial) were run against §1-5. Neither is decorative; both landed real hits. This section patches them.

### 6.1 The Margot/Cusk-register problem (load-bearing critique)

The critic's single hardest point: the Margot story (`runs/opus-4-7-sans-2/story_map.ron`) is explicitly in a Cusk/Offill/Ishiguro register where ambiguity-terminal endings are the point, not the failure. Under the proposed PlotCheck, a Sonnet judge asked "does this scene force the binary?" reads Margot's final scene — she completes the filing task, a new voicemail arrives, she does not play it — and calls that an implicit choice (career over moral clarity). The validator passes the exact output Jess is trying to stop producing.

This is not register confusion. It is a real weakness in the forced-choice validator's detection model. LLM judges hallucinate compliance on "absence of dramatization" — the failure mode the doc says to prevent. See "Lost in Stories" (arXiv:2603.05890).

**Structural fix, not a relaxation:** the forced-choice validator must test for an **observable action that cannot be undone**, not for the presence of a binary. Replace the current prompt:

> "Does the climax scene force a binary choice between the protagonist's desire_surface and need_buried?"

with:

> "Quote the climax scene. Identify the specific physical action the protagonist takes that permanently closes off one of [desire_surface] or [need_buried]. If no such action exists, or if the scene narrates only a refusal-to-act that the story has not specifically built to be costly, FAIL."

The second test is harder to hallucinate compliance on because it requires citing a quoted physical action. A voicemail-not-played passes only if the story has specifically built the voicemail-not-played to be the irreversible closure (e.g., the voicemail is the last contact with a dying parent). This is McKee's irreversibility test made operational.

The DesireType enum already exists and matters here. For `Acquisition` and `Relief` desires, binary forced-choice is required. For `Knowledge` and `Being` desires, the parallel constraint is terminal epistemic shift: the protagonist must observe something they cannot unsee, and the closing image must be the first action taken under the new knowledge. BeatType already splits kinetic (Acquisition/Relief) from static (Knowledge/Being) in `types/story.rs:21-37`; extend that split into the validator, with per-DesireType prompts.

### 6.2 Retry loop signal problem

The critic is correct: the current retry proposal produces identical inputs on each attempt. The outliner re-prompt cannot rely on the model "trying harder."

**Fix:** retry attempts must inject iterative scaffolding, not re-runs.

- Retry 1: include the specific validator failure message + the failing scene's JSON + the constraint sentence from the validator's prompt.
- Retry 2: include all of the above + an exemplar. Store one known-good outline per DesireType in `prompts/outline_exemplars/` and inject the exemplar as few-shot context. This is iterative deepening, not wishful thinking.

Cap at 2 retries. After retry 2 fails, log the failure and surface to Jess. Do not ship a broken outline silently.

### 6.3 Sequencing fix (already patched in §5 Q8)

PlotCheck validator 5 (Five Commandments) requires `scene_role` field data. `scene_role` is produced by PlotDesign (§4.2). Earlier draft recommended implementing PlotCheck first. Corrected: **PlotDesign first, PlotCheck second, PlotCoherence third.**

### 6.4 parse_story_map is load-bearing and was underspecified

Both reviewers flagged this. `outliner.rs:254-617` uses hand-rolled `serde_json::Value` parsing with silent `unwrap_or_default()` fallbacks. Adding Rust struct fields without adding corresponding parse branches produces silent empty strings — validators run against empty data, which means either trivial passes or nonsense failures with no compile-time catch.

**Required implementation work (add to Section 4 before any of this ships):**

1. Every new field in §4.2 gets an explicit parse branch in `parse_story_map`.
2. Required fields (protagonist misbelief, antagonist plan, scene goal/conflict/disaster, scene_role, causal_connector, forced_choice, controlling_idea) warn-log on absence and cause the outline to be rejected by PlotCheck.
3. Consider migrating the parser to `#[derive(Deserialize)]` on the StoryMap struct and using serde's missing-field errors as first-class failures. The hand-rolled parser was useful when the schema was fluid; it's becoming a liability.

Proposed JSON wire format, compact:

```json
{
  "plot_scaffold": {
    "controlling_idea": "...",
    "forced_choice": "X vs Y",
    "antagonist_incompatibility": "..."
  },
  "characters": [{ "name": "...", "role": "Protagonist", "misbelief": "...", "desire_surface": "...", "need_buried": "...", "ghost": "...", ... }],
  "scenes": [{ "summary": "...", "goal": "...", "conflict": "...", "disaster": "...", "causal_connector": "therefore", "scene_role": "Midpoint", ... }]
}
```

### 6.5 PlotScaffold definition

The original §4.1 named PlotScaffold but did not define it. Definition:

```rust
pub struct PlotScaffold {
    pub controlling_idea: String,
    pub forced_choice: String,  // X vs Y
    pub antagonist_id: CharacterId,
    pub antagonist_incompatibility: String,
    pub protagonist_id: CharacterId,
    pub protagonist_misbelief: String,
    pub causal_spine: Vec<SpineNode>,  // one per scene_role: Inciting, Complication, Midpoint, Crisis, Climax, Resolution
}

pub struct SpineNode {
    pub role: SceneRole,
    pub summary: String,
    pub causal_connector_to_next: Option<CausalConnector>,
}

pub struct StoryMap {
    // ... existing ...
    pub plot_scaffold: PlotScaffold,
}
```

PlotScaffold becomes a top-level field on StoryMap, serialized with `#[serde(default)]` so older story maps don't break. It is produced by PlotDesign (stage 1b) and frozen for all downstream stages.

### 6.6 MeanwhileAntagonist is removed

The `CausalConnector` enum in §4.2 originally included `MeanwhileAntagonist`. The constructive reviewer correctly flagged that this violates the But-Therefore contract — "meanwhile" is an "and then" in parallel.

**Fix:** remove `MeanwhileAntagonist` from `CausalConnector`. Braided plots need a separate mechanism. Add `cross_cuts_to: Option<SceneId>` on Scene for explicit parallel-thread pointers. The causal connector still must be `Therefore` or `But` within a thread; cross-cutting is structurally orthogonal.

### 6.7 Scene-Sequel truncation: decision

The constructive reviewer asked why only the three Scene fields (Goal/Conflict/Disaster) were added and the three Sequel fields (Reaction/Dilemma/Decision) were dropped.

**Decision:** add Sequel fields as optional. Literary fiction often collapses Sequel into subtext (Ishiguro's entire method), so requiring all three per scene would over-constrain. But having them available when they matter (especially `decision`, which is the explicit next-scene-goal hook) is cheap.

```rust
pub struct Scene {
    // ... existing + Goal/Conflict/Disaster ...
    pub reaction: Option<String>,
    pub dilemma: Option<String>,
    pub decision: Option<String>,
}
```

Validator rule: when `decision` is present, it must produce the next scene's `goal`. When absent, `causal_connector` alone carries the inter-scene load.

### 6.8 Cost honesty

The original doc said "~6-8 additional LLM calls per run, most of them cheap Sonnet calls." The critic is right that this was optimistic. Honest accounting:

- PlotDesign: 4 Opus calls at high effort (antagonist, protagonist, causal spine with Loom fan-out ~3, controlling idea)
- PlotCheck: 7 calls. Validators 1, 3, 4, 6 require literary judgment → Sonnet-high-effort; 2, 5, 7 deterministic → free
- PlotCoherence: 1 Opus call, context-heavy (full draft + StoryMap)

Conservative total: 6 Opus calls + 4 Sonnet calls + 3 deterministic passes. Against HOLLER's existing Opus load (premise Loom ~3, outline 1, N scene drafts for each paragraph, revision, test reader, ending reviewer), this is a ~30-40% increase in call volume, concentrated at the start of the pipeline.

Current sans-* runs cost ~$25-40 in Opus tokens per 10k-word story (rough estimate based on call volume and Claude CLI Max pricing). The rework pushes that to ~$35-55. Not cheap. Justified IF it prevents the 40-60 minute drafting run from producing an unsalvageable outline.

**Cost-aware alternative for early implementation:** ship PlotCheck first with all LLM validators as Sonnet-high-effort. Upgrade to Opus only for validators whose Sonnet judgments disagree with Jess's manual review on a test set. This is cheaper early and can be tuned empirically.

### 6.9 Research-transfer caveat

The critic is right that Dramatron/Re3/DOC gains were measured on kinetic-plot benchmarks, not Cusk-register literary fiction. The doc implied those gains would transfer. They may or may not. This is the frontier HOLLER is actually extending.

**Honest framing:** the rework is **hypothesis-shaped**, not proof-shaped. The hypothesis is that the failure modes (no antagonist agency, flaw-as-color, fade-out endings) are register-invariant — they appear in kinetic genre fiction and in literary realism alike — and the structural interventions therefore generalize. The test of the hypothesis is empirical: pick one premise, run it through old pipeline and new, compare outputs on Jess's taste.

If the new pipeline produces outputs that are structurally tight but register-wrong (e.g., Cusk turned into a thriller), the failure mode is the architecture applying kinetic constraints to static-desire stories. Mitigation path: DesireType-aware validators (§6.1) plus register-aware relaxation on validator prompts.

### 6.10 New Open Question

9. **Exemplar corpus for retry scaffolding.** Where do the known-good outline exemplars for each DesireType come from? Options: (a) hand-write 4 exemplars (one per DesireType) before first implementation; (b) mine them from HOLLER's past successful runs after labeling them good by hand; (c) generate them with the rework pipeline and iterate. Recommended: (a) to start, (c) once the rework is stable.

## Source Ledger

| Source | arXiv / URL | Confidence | Key claim |
|---|---|---|---|
| Dramatron | [2209.14958](https://arxiv.org/abs/2209.14958v1) | High | Hierarchical prompt chain; plan frozen as prefix at each stage |
| Re3 | [2210.06774](https://arxiv.org/abs/2210.06774) | High | Generate-rank-edit loop; 14%/20% coherence/premise gains |
| DOC | [2212.10077](https://arxiv.org/abs/2212.10077) | High | Three-level outline + FUDGE controller; 22.5% coherence over Re3 |
| Agents' Room | [2410.02603](https://arxiv.org/abs/2410.02603) | Medium | Specialist planning/writing agent split with shared scratchpad |
| DSR Screenwriting | [2510.23163](https://arxiv.org/html/2510.23163v1) | Medium | Decoupling plot construction from format rendering; 75% win rate |
| StoryWriter | [2506.16445](https://arxiv.org/abs/2506.16445) | Medium | Event-event relationship graph differentiator |
| Causal reasoning failures | [2410.23884](https://arxiv.org/html/2410.23884v5) | High | LLMs use temporal order as causation proxy; explicit graphs fix |
| Narrative tension (Spoiler Alert) | [2604.09854](https://arxiv.org/html/2604.09854) | High | Late-stage no-rate 0.607 human vs 0.215 LLM |
| Too Good to be Bad | [2511.04962](https://arxiv.org/abs/2511.04962) | High | RLHF penalty on villain-adjacent traits measured |
| Lost in Stories | [2603.05890](https://arxiv.org/html/2603.05890v1) | Medium | Five consistency failure modes in long-form LLM output |
| Swain, Scene-Sequel | [Fawkes breakdown](https://www.septembercfawkes.com/2021/09/scene-structure-according-to-dwight-v.html) | High | Goal/Conflict/Disaster + Reaction/Dilemma/Decision 6-field schema |
| Coyne, Five Commandments | [storygrid.com](https://storygrid.com/five-commandments-of-storytelling/) | High | Inciting/Complication/Crisis/Climax/Resolution with binary Crisis |
| Harmon Story Circle | [Reedsy](https://blog.reedsy.com/guide/story-structure/dan-harmon-story-circle/) | High | 8-position cycle with Take/Pay cost beat |
| McKee, Controlling Idea | [Shortform](https://www.shortform.com/blog/what-is-a-controlling-idea/) | High | Value + Cause sentence; forced choice at climax |
| Cron, Misbelief | [Writers Helping Writers](https://writershelpingwriters.net/2016/09/become-story-genius-characters-misbelief-drives-plot/) | Medium | Misbelief as causal plot engine |
| Truby, Weakness/Need | [Decoding Creativity](https://www.decodingcreativity.com/trubys-22-steps/) | Medium | Desire-vs-need as plot mechanism |
| Parker/Stone, But-Therefore | [Nathan Weller](https://nathanbweller.com/creators-of-south-park-storytelling-advice-but-therefore-rule/) | Medium | Causal connector rule |
| R2 Causal Plot Graph | [2503.15655](https://arxiv.org/html/2503.15655v1) | High | Causal plot graphs + character profiles improve screenplay coherence |
