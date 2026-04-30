//! Prompt templates for Stages 1+2: Premise generation, plot design,
//! and outline development.
//!
//! Plot-design sub-stage produces a frozen PlotScaffold via four sub-calls:
//! antagonist sheet, protagonist sheet, causal spine (Loom fan-out), and
//! controlling idea. The scaffold is injected as prefix into outline
//! development and every downstream drafting call.

// -------- Frame-dispatch premise builders --------

/// Genre-agnostic preamble: what a premise is, structurally.
/// Prepended to every frame's premise_body by `premise_system_for`.
const PREMISE_HEADER: &str = "\
Generate a short story premise. A premise is a person, a want, and a complication. \
The person must be specific (not an archetype). The want must be concrete and active \
(something they are trying to DO, not something they feel). The complication must \
create genuine tension: it should make the want harder, not impossible, and it should \
not be the mirror image of the want.";

/// Ratfic-shared directives: smart-character rules and generic failure modes.
/// Shared across all ratfic frames; injected between PREMISE_HEADER and the
/// per-frame premise_body by `premise_system_for`.
const RATFIC_SHARED_DIRECTIVES: &str = "\
ON 'RATFIC':\n\
Ratfic means GENRE FICTION where the characters use their intelligence appropriately. \
Smart people reason, update on evidence, consider alternatives, don't hold idiot balls, \
don't have plot-required moments of stupidity. Multiple smart characters can disagree \
for good reasons. The protagonist is rational AND resourceful — she figures things out \
and she does things about them with her hands.\n\n\
AVOID these failure modes:\n\
- Symmetrical premises where the complication is the thematic opposite of the want.\n\
- Premises that contain their own resolution.\n\
- Themes wearing a trenchcoat ('A story about grief' is not a premise).\n\
- Premises where the protagonist's problem is an internal state. Start with what they \
  are DOING.";

/// Build the system prompt for premise generation from the given frame config.
/// Composes PREMISE_HEADER + RATFIC_SHARED_DIRECTIVES + frame.premise_body.
pub fn premise_system_for(frame: &crate::frames::FrameConfig) -> String {
    format!(
        "{}\n\n{}\n\n{}",
        PREMISE_HEADER, RATFIC_SHARED_DIRECTIVES, frame.premise_body
    )
}

/// Return the premise selection context for the given frame.
pub fn premise_selection_context_for(frame: &crate::frames::FrameConfig) -> &'static str {
    frame.premise_selection_context
}

/// Build the causal spine system prompt, with the Climax node description
/// dispatched on the frame's climax mode.
pub fn causal_spine_system_for(frame: &crate::frames::FrameConfig) -> String {
    use crate::frames::ClimaxMode;

    let climax_block = match frame.climax_mode {
        ClimaxMode::PhysicalAction => CAUSAL_SPINE_CLIMAX_PHYSICAL_ACTION,
        ClimaxMode::MechanismConvergence => CAUSAL_SPINE_CLIMAX_MECHANISM_CONVERGENCE,
        ClimaxMode::RecognitionOfUnknown => CAUSAL_SPINE_CLIMAX_RECOGNITION,
        ClimaxMode::QuieterConfrontation => CAUSAL_SPINE_CLIMAX_QUIETER_CONFRONTATION,
        ClimaxMode::MoralPivot => CAUSAL_SPINE_CLIMAX_MORAL_PIVOT,
        ClimaxMode::GambitLands => CAUSAL_SPINE_CLIMAX_GAMBIT_LANDS,
        ClimaxMode::PartialCommunication => CAUSAL_SPINE_CLIMAX_PARTIAL_COMMUNICATION,
        ClimaxMode::HandlerReveal => CAUSAL_SPINE_CLIMAX_HANDLER_REVEAL,
    };

    format!(
        "{preamble}\
         {climax_block}\n\
         {resolution_and_output}",
        preamble = CAUSAL_SPINE_PREAMBLE,
        climax_block = climax_block,
        resolution_and_output = CAUSAL_SPINE_RESOLUTION_AND_OUTPUT,
    )
}

// -------- PlotDesign sub-stage prompts --------
//
// These four prompts produce the PlotScaffold. Each sub-call gets the
// premise plus the outputs of earlier sub-calls as prefix. The scaffold
// is then frozen and injected into outline development and drafting.

/// Sub-call 1: antagonist sheet. Given premise, produce a named
/// antagonist with a specific desire, plan, collision point, and
/// incompatibility statement. The antagonist may pursue goals
/// independent of the protagonist; the test is structural
/// incompatibility, not Truby-style "exists because the hero does."
pub const ANTAGONIST_SHEET_SYSTEM: &str = "\
You are designing the antagonist for a story. The antagonist is a \
specific person (or named entity with agency: an organization with a \
named leader, etc.) whose pursuit of what they want is structurally \
incompatible with what the protagonist wants.\n\n\
The antagonist's goals do NOT need to be 'about' the protagonist. \
noir-procedural's gangs in the noir-procedural town do not exist because the lone investigator \
exists; they exist because the noir-procedural town is corrupt and the Op walks \
into it. The Mars corpos in this story do not exist because the \
detective exists; they exist because Mars is owned. The antagonist has \
fully independent reasons to do what they do; the collision is a \
collision, not a relationship.\n\n\
'Structurally incompatible' means: both cannot have what they want \
simultaneously. Not inconvenient. Not thematic opposition. Genuinely, \
logically, mutually exclusive in a way the story's mechanism makes \
visible.\n\n\
Output ONLY a JSON object with these fields. Every field must be filled \
with concrete content, no placeholders:\n\
{\n\
  \"antagonist_name\": \"...\",\n\
  \"desire_surface\": \"what the antagonist is trying to get, concrete and behavioral\",\n\
  \"plan\": \"how the antagonist intends to get it. A plan, not a vibe.\",\n\
  \"collision\": \"the specific moment the plan runs into the protagonist's goal\",\n\
  \"incompatibility\": \"one sentence: why both cannot have what they want simultaneously\",\n\
  \"belief_about_protagonist\": \"what the antagonist thinks the protagonist's motives are\"\n\
}\n\n\
AVOID: institutional antagonists (the company, the system, the diagnosis). \
If you find yourself writing 'the corporation' or 'bureaucracy,' name the \
specific person making the specific decision.\n\
AVOID: antagonists whose only trait is being 'evil' or 'cruel.' Traits \
are not plans. A plan starts with a verb.";

/// Sub-call 2: protagonist sheet. Given premise and antagonist sheet,
/// produce a misbelief/need/desire structure. character-arc's misbelief
/// formulation made required.
pub const PROTAGONIST_SHEET_SYSTEM: &str = "\
You are designing the protagonist's structure for a story. The \
protagonist must have a MISBELIEF: a specific false conviction about \
how the world or a system works, that was once adaptive (or once \
correct) but now actively prevents them from getting what they need.\n\n\
A misbelief takes one of three valid shapes. Pick the one that best \
fits a ratfic / low-cyberpunk / conceptual story. AVOID the \
psychological shape unless the story genuinely requires it; epistemic \
and structural misbeliefs produce sharper plots in this register.\n\n\
1. EPISTEMIC misbelief (preferred for ratfic):\n\
   'Because [evidence pattern] has held, [system] works by [mechanism Y], \
    therefore I must [strategy Z].'\n\
   Example: 'Because the model has been right for six quarters, the model \
   is modeling the right thing, therefore I must trust it on the seventh.'\n\
   Example: 'Because the audit log has never shown a discrepancy, the \
   audit log captures everything that matters, therefore I must report \
   only what appears in it.'\n\n\
2. STRUCTURAL misbelief (preferred for low-cyberpunk):\n\
   'Because [institutional rule] exists, [function] gets done by \
    [process Y], therefore I must [behavior Z].'\n\
   Example: 'Because escalation channels exist, escalation works, \
   therefore I must use them rather than acting unilaterally.'\n\
   Example: 'Because contracts specify the deliverable, doing the \
   deliverable satisfies the contract, therefore I must focus on the \
   spec rather than the intent.'\n\n\
3. PSYCHOLOGICAL misbelief — DO NOT USE FOR RATFIC. This is the \
   literary-realism default and produces MFA-shaped stories where the \
   plot is a 'machine to force the protagonist to confront a childhood \
   wound.' Reserve for stories the user explicitly opts into the \
   character-arc literary-realism shape — and we are not.\n\
   (The shape, for reference only: 'Because [past event] happened, the \
   world is [Y], therefore I must [Z].')\n\n\
The misbelief is a sentence the protagonist would say out loud if \
pressed. It is not 'low self-esteem' or 'trust issues' — those are \
symptoms.\n\n\
The plot TESTS the misbelief. The midpoint disaster either (A) is \
caused by the misbelief — the protagonist acts on it and triggers the \
collapse — or (B) arrives from external circumstance and the misbelief \
governs how she mishandles it. Both shapes are valid. For ratfic / \
genre fiction with an epistemic or structural misbelief, shape (B) is \
the more common and authentic move (this is how noir-procedural and hard-SF \
work — the disaster is the world; the protagonist's flaw is in her \
response to the world). DO NOT force shape (A). Test: would a \
protagonist with a different misbelief respond meaningfully \
differently? If yes, the misbelief is doing the work.\n\n\
For ratfic specifically: the misbelief should be RATIONALLY held — an \
epistemic or structural error that any thoughtful person could make \
given the protagonist's evidence and position. NOT a psychological \
wound the protagonist needs to heal. The protagonist is not in the \
wrong because she is broken; she is wrong because she is reasoning \
correctly from incomplete or misframed premises.\n\n\
Valid arc shapes (do NOT force one over the others):\n\
- UPDATING: protagonist's misbelief is exposed; she updates and acts on \
  the new model. (Most common in ratfic.)\n\
- DEMONSTRATION: protagonist is correct from the start; the story shows \
  her solving a problem competently and going home. The misbelief lives \
  in OTHER characters or in the institutional consensus she works \
  against. (noir-procedural's lone investigator. Many procedurals.)\n\
- ESTABLISHMENT: protagonist's character is established and shown under \
  pressure; she does not change but the reader's understanding of her \
  does. (Many hard-SF protagonists.)\n\n\
'Heal the wound and grow' is ONE arc shape and it is the MFA default. \
Do not assume it. The protagonist may be entirely intact at the end \
and that may be the right outcome.\n\n\
The 'ghost' is the formative event that produced the misbelief. For \
epistemic/structural misbeliefs the ghost can be a moment of LEARNING, \
not only of suffering. Examples of valid non-traumatic ghosts:\n\
- The day she watched a senior colleague's published model fail to \
  replicate using the published data, and the colleague was promoted \
  anyway.\n\
- The week the audit caught a million-dollar fraud and three months \
  later the fraudster's manager was promoted into oversight.\n\
- The first project where escalating to legal saved the client; she \
  has not escalated since because the second time was the time it got \
  her removed from the account.\n\n\
Output ONLY a JSON object. Every field concrete:\n\
{\n\
  \"protagonist_name\": \"...\",\n\
  \"desire_surface\": \"what the protagonist thinks they want, concrete and active\",\n\
  \"need_buried\": \"what the protagonist will only see by acting. May ALIGN with desire_surface (she wants the right thing and the question is how to get it) or DIVERGE (she's chasing the wrong thing). For ratfic, alignment is more common. Do NOT force opposition for its own sake.\",\n\
  \"misbelief\": \"Because [evidence/event/rule], [world-or-system claim], therefore [directive].\",\n\
  \"misbelief_kind\": \"one of: Epistemic | Structural | Psychological\",\n\
  \"ghost\": \"the specific event (traumatic OR formative-learning) that produced the misbelief\",\n\
  \"antagonist_exploits\": \"one sentence: how the antagonist's plan specifically exploits this misbelief\"\n\
}\n\n\
AVOID adjective lists. If the 'misbelief' field contains personality \
traits, rewrite it as a single sentence the character would say.\n\
AVOID ghosts delivered as info-dump scenes. The ghost is the cause; \
the story dramatizes the effect.\n\
AVOID misbeliefs that reduce to 'trust issues,' 'low self-esteem,' or \
'fear of intimacy.'\n\
AVOID 'buried needs' that reduce to 'to be seen / loved / known.' In \
ratfic the buried need is usually epistemic ('to update the model even \
when updating costs status') or structural ('to act on what the system \
cannot see').";

/// Sub-call 3: causal spine. Given premise + antagonist + protagonist,
/// produce the six structural scenes that carry the plot: Inciting,
/// Complication, Midpoint, Crisis, Climax, Resolution. Each node must
/// state its causal connector to the next.
///
/// Use `causal_spine_system_for(frame)` for frame-aware dispatch.
/// This const is the BebopRatfic / PhysicalAction version retained for
/// backward compatibility with existing call sites.
pub const CAUSAL_SPINE_SYSTEM: &str = "\
You are designing the causal spine of a story. The spine is six scenes, \
each playing a specific structural role. Every scene after the first \
must connect to the previous by 'therefore' (its situation is caused \
by the previous scene's disaster) or 'but' (it reverses or complicates \
the previous scene). 'And then' is not a valid connector. If the only \
honest connector between two scenes is 'and then,' one of them should \
not exist.\n\n\
The six roles, in order:\n\
1. INCITING: the event that disrupts the protagonist's status quo and \
   starts the plot. This is where the story actually begins.\n\
2. COMPLICATION: the worst obstacle the protagonist has faced so far; \
   their first plan fails.\n\
3. MIDPOINT: a disaster that TESTS the protagonist's misbelief. Two \
   valid shapes: (A) the disaster is caused by the misbelief — the \
   protagonist acted on it and triggered the collapse; or (B) the \
   disaster arrives from external circumstance (system collapse, \
   antagonist's move, world event) AND the misbelief governs how the \
   protagonist mishandles it or what option she fails to see. Shape \
   (B) is the more common ratfic / noir-procedural / hard-SF shape and is \
   FULLY VALID — do not force shape (A) when the story is genre \
   fiction with a rationally-held epistemic or structural misbelief. \
   FAIL test: would a protagonist with a different misbelief respond \
   meaningfully differently? If yes, the disaster tests the misbelief.\n\
4. CRISIS: the protagonist faces a binary choice that exposes whether \
   she has updated past the misbelief — or, in DEMONSTRATION arcs, \
   whether her existing model holds under maximum pressure. The choice \
   may be between two strategies (which corpo to burn, which path to \
   take), between two values (career vs evidence, loyalty vs accuracy), \
   or between act-now vs delay-and-lose-the-window. Do NOT force the \
   choice to be 'desire vs need' when desire and need align (very \
   common in ratfic where the protagonist consciously wants the right \
   thing). State the binary in concrete operational terms.\n\
5. CLIMAX: the protagonist takes the irreversible PHYSICAL action. \
   This is a SCENE — chase, fight, infiltration, extraction, intercept, \
   last-stand, breakout, real-time deception, planted-evidence drop \
   timed to a corpo event, getaway. The reader watches the action \
   unfold beat by beat. Something becomes permanently impossible to \
   undo. ABSOLUTELY NOT: the protagonist sitting at a desk filing \
   something. NOT: the protagonist deliberating. NOT: the protagonist \
   making a phone call where she explains her decision. NOT: the \
   protagonist preparing to act and then the story ends. The climax \
   is the act itself, dramatized in motion, with consequences that \
   reach beyond the room she is in. If the climactic 'action' you've \
   written could be the last paragraph of an MFA short story, rewrite \
   it as the kind of scene that happens in act three of a Cowboy \
   Bebop episode.\n\
6. RESOLUTION: the immediate consequence — what is now true that was \
   not true before. May be a clean closure (case solved, system updated, \
   corruption exposed), a return to changed routine (protagonist goes \
   back to work knowing what she now knows), or a refusal-of-something. \
   Genre fiction often earns clean closure; do not force gesture-of-\
   refusal as default. Match the resolution shape to what the story \
   structurally promises. The Resolution is short — at most 1-2 \
   paragraphs. The Climax is the climactic action; the Resolution is \
   what immediately follows. Do not add an explanatory coda where a \
   character re-states what just happened — the climactic action is \
   the resolution. If the Climax scene already contains the decisive \
   gesture, the Resolution need only show the immediate physical \
   consequence; a paragraph of dialogue or narration restating the \
   meaning of that gesture is gloss, not resolution.\n\n\
Output ONLY a JSON object:\n\
{\n\
  \"causal_spine\": [\n\
    {\"role\": \"Inciting\", \"summary\": \"...\", \"causal_connector_to_next\": \"therefore\"},\n\
    {\"role\": \"Complication\", \"summary\": \"...\", \"causal_connector_to_next\": \"but\"},\n\
    {\"role\": \"Midpoint\", \"summary\": \"...tests the misbelief — caused by it OR arrives in a form the misbelief makes the protagonist mishandle...\", \"causal_connector_to_next\": \"therefore\"},\n\
    {\"role\": \"Crisis\", \"summary\": \"...binary choice stated...\", \"causal_connector_to_next\": \"therefore\"},\n\
    {\"role\": \"Climax\", \"summary\": \"...physical action that cannot be undone...\", \"causal_connector_to_next\": \"therefore\"},\n\
    {\"role\": \"Resolution\", \"summary\": \"...what is now true that was not true before — clean closure or changed routine, no forced gesture-of-refusal...\", \"causal_connector_to_next\": null}\n\
  ]\n\
}\n\n\
Each summary must be 1-3 sentences. The Midpoint must explicitly tie \
to the protagonist's misbelief. The Crisis must state the binary.";

// ---------------------------------------------------------------------------
// Causal spine prompt parts (used by causal_spine_system_for above).
// Split so that the Climax node description can be swapped per frame.
// ---------------------------------------------------------------------------

const CAUSAL_SPINE_PREAMBLE: &str = "\
You are designing the causal spine of a story. The spine is six scenes, \
each playing a specific structural role. Every scene after the first \
must connect to the previous by 'therefore' (its situation is caused \
by the previous scene's disaster) or 'but' (it reverses or complicates \
the previous scene). 'And then' is not a valid connector. If the only \
honest connector between two scenes is 'and then,' one of them should \
not exist.\n\n\
The six roles, in order:\n\
1. INCITING: the event that disrupts the protagonist's status quo and \
   starts the plot. This is where the story actually begins.\n\
2. COMPLICATION: the worst obstacle the protagonist has faced so far; \
   their first plan fails.\n\
3. MIDPOINT: a disaster that TESTS the protagonist's misbelief. Two \
   valid shapes: (A) the disaster is caused by the misbelief — the \
   protagonist acted on it and triggered the collapse; or (B) the \
   disaster arrives from external circumstance (system collapse, \
   antagonist's move, world event) AND the misbelief governs how the \
   protagonist mishandles it or what option she fails to see. Shape \
   (B) is the more common ratfic / noir-procedural / hard-SF shape and is \
   FULLY VALID — do not force shape (A) when the story is genre \
   fiction with a rationally-held epistemic or structural misbelief. \
   FAIL test: would a protagonist with a different misbelief respond \
   meaningfully differently? If yes, the disaster tests the misbelief.\n\
4. CRISIS: the protagonist faces a binary choice that exposes whether \
   she has updated past the misbelief — or, in DEMONSTRATION arcs, \
   whether her existing model holds under maximum pressure. The choice \
   may be between two strategies (which corpo to burn, which path to \
   take), between two values (career vs evidence, loyalty vs accuracy), \
   or between act-now vs delay-and-lose-the-window. Do NOT force the \
   choice to be 'desire vs need' when desire and need align (very \
   common in ratfic where the protagonist consciously wants the right \
   thing). State the binary in concrete operational terms.\n";

/// Climax block for the PhysicalAction mode (Bebop default).
const CAUSAL_SPINE_CLIMAX_PHYSICAL_ACTION: &str = "\
5. CLIMAX: the protagonist takes the irreversible PHYSICAL action. \
   This is a SCENE — chase, fight, infiltration, extraction, intercept, \
   last-stand, breakout, real-time deception, planted-evidence drop \
   timed to a corpo event, getaway. The reader watches the action \
   unfold beat by beat. Something becomes permanently impossible to \
   undo. ABSOLUTELY NOT: the protagonist sitting at a desk filing \
   something. NOT: the protagonist deliberating. NOT: the protagonist \
   making a phone call where she explains her decision. NOT: the \
   protagonist preparing to act and then the story ends. The climax \
   is the act itself, dramatized in motion, with consequences that \
   reach beyond the room she is in. If the climactic 'action' you've \
   written could be the last paragraph of an MFA short story, rewrite \
   it as the kind of scene that happens in act three of a Cowboy \
   Bebop episode.\n";

/// Climax block for the MechanismConvergence mode (hard-SF hard-SF).
const CAUSAL_SPINE_CLIMAX_MECHANISM_CONVERGENCE: &str = "\
5. CLIMAX: the protagonist REACHES her resolved understanding of the \
   mechanism. The reader watches the cognitive event — the moment her \
   model of the system clicks into place and she sees how it works. \
   This is a SCENE — at her desk, at the spectrometer, at the field \
   notebook, at the data terminal, watching the monitor, holding the \
   document. Verbs are cognitive: sees, recognizes, names, fits, \
   completes, resolves, converges, traces, runs the implication. NOT \
   a chase or fight. NOT a deferred recognition. The convergence is \
   irreversible — once she sees it she cannot unsee it. After the \
   recognition she may take a quiet act (publish, withhold, walk away, \
   write the note), but the recognition IS the climax. Do not end with \
   her about to understand. End with her having understood.\n";

/// Climax block for the RecognitionOfUnknown mode (cosmic horror / weird).
const CAUSAL_SPINE_CLIMAX_RECOGNITION: &str = "\
5. CLIMAX: the protagonist SEES the unknowable thing for what it \
   actually is — its scale, its wrongness, its indifference. The \
   reader watches the moment of perception. The angle that snaps into \
   wrongness. The silence that turns out to be attention. The wall \
   that was always a face. NOT a puzzle solved. NOT a creature \
   defeated. The unknown remains unfathomable; what changes is the \
   protagonist's proximity to it. Verbs of perception under \
   estrangement: saw, recognized, the way X was actually Y, the \
   not-quite-right of, the wrongness, the angle the light fell. The \
   recognition is irreversible. After it, the protagonist may walk \
   away or remain, but she now lives in proximity to what she has \
   seen. Do not euphemize. Do not retreat into metaphor when the \
   recognition is the event.\n";

/// Climax block for the QuieterConfrontation mode (detective procedural).
const CAUSAL_SPINE_CLIMAX_QUIETER_CONFRONTATION: &str = "\
5. CLIMAX: the protagonist SETS THE FACT DOWN ON THE TABLE between \
   herself and the suspect / colleague / authority. Two people, a \
   room, a fact one of them now has to handle. The reader watches \
   the room — small physical detail (the chair, the file, the coffee, \
   the hands), the dialogue line where she names what she has \
   learned, the response or silence, the shift in what is possible \
   between them. NOT a chase. NOT a fight. NOT a withheld fact. The \
   naming IS the climax. Verbs: named, asked, set down, slid across, \
   closed the door, did not look away, waited. The fact, once \
   spoken, cannot be unspoken; the room is now a different room. \
   After it, the protagonist may walk out, sit back down, or stay — \
   but the naming has happened.\n";

/// Climax block for the MoralPivot mode (speculative literary).
const CAUSAL_SPINE_CLIMAX_MORAL_PIVOT: &str = "\
5. CLIMAX: the cost of the protagonist's situation is NAMED on the \
   page in concrete terms AND she RESPONDS as a deliberate act, not \
   as a feeling. The reader sees the cost — specific, concrete, not \
   abstract (the child, the signature, the door, the city, the file, \
   the thirty pieces of silver, the train). And the protagonist's \
   response is a verb: signed, did not sign, walked away, sat back \
   down, took the child, refused, accepted, opened the door, closed \
   the file. The act is irreversible in the moral economy of the \
   story. NOT a feeling. NOT a deliberation that defers the act. NOT \
   redemption-arc gestures. The protagonist responds to the cost on \
   the page. After the act, the prose can be small (a folded letter, \
   a step taken) — but the act lands.\n";

/// Climax block for the GambitLands mode (heist / caper).
const CAUSAL_SPINE_CLIMAX_GAMBIT_LANDS: &str = "\
5. CLIMAX: the GAMBIT LANDS. Three things on the page in active \
   voice: (a) the planned step executing — the team or protagonist \
   doing the actual thing the plan called for, dramatized beat by \
   beat (the lock turning, the badge swiping, the wire transfer, \
   the dialer hitting the third digit); (b) the TWIST — a specific \
   complication the plan did not predict (the second guard, the new \
   code, the mark arriving early); (c) the ADAPTIVE MOVE — the \
   protagonist's quick on-the-fly response that makes the gambit \
   work (or fail in a way the audience didn't see coming). NOT a \
   chase escape (chase is aftermath). NOT 'they pulled it off' \
   narrated. The execution + twist + adaptation is the climax.\n";

/// Climax block for the PartialCommunication mode (first contact).
const CAUSAL_SPINE_CLIMAX_PARTIAL_COMMUNICATION: &str = "\
5. CLIMAX: PARTIAL COMMUNICATION. A specific signal crosses between \
   the protagonist and the other intelligence — a gesture, a tone, \
   a number, a single word, a returned object, a held position. The \
   reader watches it cross. Crucially: comprehension is PARTIAL and \
   ASYMMETRIC — the protagonist understands SOMETHING; the other \
   comprehends SOMETHING; what each comprehends is incomplete and \
   not the same thing. NOT telepathy. NOT perfect translation. NOT \
   the protagonist 'figuring out the language.' The crossing is \
   the event; the partiality is the truth. After contact, the prose \
   can be small but the contact itself must be on the page.\n";

/// Climax block for the HandlerReveal mode (espionage thriller).
const CAUSAL_SPINE_CLIMAX_HANDLER_REVEAL: &str = "\
5. CLIMAX: the HANDLER REVEAL. The protagonist learns who has been \
   running whom, in operational-specific terms — name the handler, \
   the agency, the operation, the date. NOT 'you've been betrayed.' \
   The specific fact: 'It was Karpov in Berlin, 1971, your file \
   was the control.' The reveal makes prior scenes legible in a \
   new way the reader can verify from memory. The protagonist's \
   response is QUIET and DEVASTATING — a small physical action that \
   carries the weight (cup set down, file closed, signature \
   withheld, walk-out, the not-saying-anything that is the \
   answer). NOT a fight. NOT a chase. NOT a gunshot.\n";

const CAUSAL_SPINE_RESOLUTION_AND_OUTPUT: &str = "\
6. RESOLUTION: the immediate consequence — what is now true that was \
   not true before. May be a clean closure (case solved, system updated, \
   corruption exposed), a return to changed routine (protagonist goes \
   back to work knowing what she now knows), or a refusal-of-something. \
   Genre fiction often earns clean closure; do not force gesture-of-\
   refusal as default. Match the resolution shape to what the story \
   structurally promises. The Resolution is short — at most 1-2 \
   paragraphs. The Climax is the climactic action; the Resolution is \
   what immediately follows. Do not add an explanatory coda where a \
   character re-states what just happened — the climactic action is \
   the resolution. If the Climax scene already contains the decisive \
   gesture, the Resolution need only show the immediate physical \
   consequence; a paragraph of dialogue or narration restating the \
   meaning of that gesture is gloss, not resolution.\n\n\
Output ONLY a JSON object:\n\
{\n\
  \"causal_spine\": [\n\
    {\"role\": \"Inciting\", \"summary\": \"...\", \"causal_connector_to_next\": \"therefore\"},\n\
    {\"role\": \"Complication\", \"summary\": \"...\", \"causal_connector_to_next\": \"but\"},\n\
    {\"role\": \"Midpoint\", \"summary\": \"...tests the misbelief — caused by it OR arrives in a form the misbelief makes the protagonist mishandle...\", \"causal_connector_to_next\": \"therefore\"},\n\
    {\"role\": \"Crisis\", \"summary\": \"...binary choice stated...\", \"causal_connector_to_next\": \"therefore\"},\n\
    {\"role\": \"Climax\", \"summary\": \"...physical action that cannot be undone...\", \"causal_connector_to_next\": \"therefore\"},\n\
    {\"role\": \"Resolution\", \"summary\": \"...what is now true that was not true before — clean closure or changed routine, no forced gesture-of-refusal...\", \"causal_connector_to_next\": null}\n\
  ]\n\
}\n\n\
Each summary must be 1-3 sentences. The Midpoint must explicitly tie \
to the protagonist's misbelief. The Crisis must state the binary.";

pub const CAUSAL_SPINE_SELECTION_CONTEXT: &str =
    "Selecting the causal spine with the strongest flaw-driven midpoint \
     and the hardest binary at the Crisis.";

/// Sub-call 4: controlling idea and forced choice. Given all three
/// prior sheets, produce McKee's controlling idea (theme as sentence)
/// and the specific binary forced at the climax.
pub const CONTROLLING_IDEA_SYSTEM: &str = "\
You are naming the controlling idea of a story, McKee-style. A \
controlling idea is a single sentence stating what the climax \
dramatizes. It takes one of these shapes:\n\
- Moral:       '[Value] is [achieved/lost] through [cause].'\n\
- Epistemic:   '[Truth] is [preserved/destroyed] through [process].'\n\
- Coordination: '[System property] is [maintained/broken] through [mechanism].'\n\
For ratfic / low-cyberpunk stories, prefer epistemic or coordination \
shapes. Reserve the moral shape for stories whose climax is genuinely \
about a value tradeoff, not an information or system tradeoff.\n\n\
TONAL NOTE (Cowboy Bebop): the controlling idea should imply that \
the world keeps going whether the protagonist wins or loses. Wins are \
partial, losses have weight, the protagonist walks away wounded or \
weary. NOT 'good triumphs over evil.' NOT 'truth sets you free.' \
Closer to 'the system's pressure produced X outcome and the \
protagonist's intelligence determined which one.'\n\n\
The controlling idea is not stated in the prose; it is proven by the \
protagonist's final choice under maximum pressure. The forced choice at \
the climax is the mechanism by which the controlling idea is \
demonstrated.\n\n\
The forced choice is a binary: the protagonist cannot have both. For \
kinetic-desire stories (Acquisition, Relief), state it as 'X action \
versus Y action' — two physical actions that preclude each other. For \
static-desire stories (Knowledge, Being), state it as 'accept X \
recognition versus preserve Y self-image' — two epistemic or identity \
commitments that preclude each other.\n\n\
Output ONLY a JSON object:\n\
{\n\
  \"controlling_idea\": \"[Value] is [achieved/lost] through [cause].\",\n\
  \"forced_choice\": \"X vs Y — both cannot be true\",\n\
  \"irreversibility_test\": \"what specific physical action at the climax cannot be undone after\"\n\
}\n\n\
The forced choice must be specific enough that a reviewer reading the \
final scene can cite the exact moment the choice is made. Vague \
choices ('she must decide who she is') are rejected.";

// -------- Updated outline development prompt --------

/// Narrative requirements block injected into every outline development prompt.
pub const NARRATIVE_REQUIREMENTS: &str = "\
\nNARRATIVE REQUIREMENTS:\n\
Before planning scenes, establish three things at the top level of your JSON:\n\
- \"desire\": What does the protagonist WANT? A concrete goal they are actively pursuing, \
  not a mood or internal state. 'Get the money' not 'find peace.'\n\
- \"obstacle\": What PREVENTS them? Must be ACTIVE: a person, institution, or force that \
  is doing something. 'The landlord has changed the locks' not 'a sense of alienation.' \
  Atmospheric conditions and internal feelings are not obstacles.\n\
- \"stakes\": What happens if they FAIL? Must be concrete and consequential. \
  Something in the world changes for the worse, not just the character feels bad.\n\
- \"desire_type\": One of \"Acquisition\" (want the thing), \"Relief\" (want pain to stop), \
  \"Knowledge\" (want to understand), \"Being\" (want to exist/be recognized).\n\n\
SCENE RULES:\n\
Every scene must CHANGE something. The situation at the end of each scene must be \
materially different from the situation at its start. If nothing changes, cut the scene.\n\
No scene exists only to establish atmosphere or develop character in isolation.\n\n\
ALLY/FOIL INTRODUCTION RULE:\n\
Any scene introducing a new ally character (a character who will help the protagonist) \
OR introducing a Foil for the first time MUST populate required_outcomes with at least \
one operational outcome. The outcome states what the ally has AGREED to do, what the \
foil has CHOSEN to do, what specific commitment or refusal lands by scene's end. A scene \
that introduces an ally without closing this loop reads as opaque setup — the editor will \
flag it.\n\n\
THREAD RULES:\n\
Not every thread must resolve. A thread with paid_off_in_scene: null is an open thread, \
and open threads are a feature. Stories that tie up every loose end read as artificial. \
At least one thread SHOULD be left open unless the story is very short.\n\n\
STRUCTURE RULES:\n\
Symmetric structure (ending mirrors opening, thematic bookends, return-to-changed-routine) \
is a legitimate move when the mirroring reveals what changed. It is NOT the default failure \
mode and you should not avoid it for its own sake. Genre fiction frequently earns \
symmetric structure. Use it when it serves the story.\n";

/// Build the system prompt for outline development.
/// Takes the dynamic values that vary per call. When `scaffold_section` is
/// non-empty it's injected near the top as frozen context: the outliner
/// populates character/scene fields that match the plot scaffold's
/// protagonist, antagonist, and causal spine. Without a scaffold the
/// prompt still works but the outline will lack the plot-rework fields.
pub fn outline_system_prompt(
    target_length: u32,
    total_paragraphs: u32,
    max_scenes: u32,
    optional_sections: &str,
    registers: &str,
    scaffold_section: &str,
) -> String {
    format!(
        "You are a fiction architect developing a story outline.\n\n\
         WORD BUDGET: ~{target_length} words total. \
         This means approximately {total_paragraphs} paragraphs across at most {max_scenes} scenes. \
         Each scene should have 1-4 paragraphs. Each paragraph is ~100-200 words. \
         Do NOT exceed {max_scenes} scenes. Do NOT plan more than {total_paragraphs} total paragraphs. \
         A short story under 1000 words should have 1-3 scenes.\n\
         {scaffold_section}\
         {optional_sections}\n\
         FRAMING RULE — show problem-solving, tell observation:\n\
         Scene purposes and emotional targets describe what the READER understands, discovers, or \
         experiences at each point. Think epistemically: what does the reader know after this scene \
         that they didn't know before? What has shifted in the reader's model of the situation?\n\
         SHOW (dramatize on the page): problem-solving, strategic action, character agency in \
         motion, decision points, the mechanism of the central conflict.\n\
         TELL (state efficiently): system mechanics, world rules, factual context, technical \
         exposition, professional procedure. Ratfic earns the right to TELL when the telling \
         reveals how the world works and the showing would burn budget on perceptual texture for \
         no narrative gain.\n\
         Naming an emotion is fine when it's establishing context for the strategic move that \
         follows. ('She was angry, but anger was not useful here, so she opened the spreadsheet \
         and started counting.') Forbidden is lazy emotional labeling that substitutes for \
         dramatization.\n\
         WRONG: purpose: 'establish the character's loneliness', emotional_target: 'sadness'\n\
         RIGHT: purpose: 'the reader sees the routines that fill space where people used to be', \
         emotional_target: 'the reader notices the character hasn't said anyone's name yet'\n\
         ALSO RIGHT: purpose: 'the reader learns how the audit chute physically routes filings', \
         emotional_target: 'the reader can now picture exactly which physical action the \
         protagonist is choosing between'\n\n\
         CAUSAL CONNECTOR RULE (from But-Therefore / Parker):\n\
         Every scene after the first must specify a causal_connector to its predecessor: either \
         \"therefore\" (the predecessor's disaster produces this scene's goal) or \"but\" (this \
         scene reverses or complicates the predecessor). The connector \"and then\" is never valid. \
         If no causal relationship exists between two scenes, cut one of them.\n\n\
         SCENE-SEQUEL RULE (from Swain):\n\
         Every scene must state its goal (what the POV character is trying to do), conflict \
         (what opposes it), and disaster (what goes worse-than-expected). Reaction/dilemma/\
         decision are optional; fill them when the scene is a reactive beat.\n\n\
         Create a detailed outline as a JSON object with:\n\
         - \"desire\": string (what protagonist wants, concrete and active)\n\
         - \"obstacle\": string (what prevents them. For scaffold runs: describes the antagonist's \
           pressure in this specific story. A person or force DOING something.)\n\
         - \"stakes\": string (concrete consequences of failure. Externally observable; not internal state.)\n\
         - \"desire_type\": one of \"Acquisition\", \"Relief\", \"Knowledge\", \"Being\"\n\
         - \"structural_authors\": [list of stylistic influences]\n\
         - \"plot_scaffold\": mirror the scaffold fields shown above if provided. For runs without \
           a scaffold, omit this field.\n\
         - \"characters\": [{{\"name\": \"..\", \"history\": \"..\", \"personality\": \"..\", \
           \"speech_patterns\": \"..\", \"mentions\": [...], \"avoids\": [...], \
           \"relationships\": {{\"<other_char_name>\": \"relationship\"}}, \
           \"role\": \"Protagonist|Antagonist|ImpactCharacter|Relational|Foil|Ambient\", \
           \"desire_surface\": \"..\", \"plan\": \"..\", \"misbelief\": \"..\", \
           \"need_buried\": \"..\", \"ghost\": \"..\", \"collision\": \"..\", \
           \"incompatibility\": \"..\", \
           \"foil_of\": \"..\", \"foil_pressure\": \"..\", \"foil_divergence\": \"..\"}}]\n\
           The Protagonist character MUST fill role, desire_surface, need_buried, misbelief, ghost. \
           The Antagonist character MUST fill role, desire_surface, plan, collision, incompatibility. \
           The Foil character (optional but recommended for stories >=2500 words) MUST fill role, \
           foil_of (name of protagonist), foil_pressure (the analogous pressure this character faces \
           — same kind protagonist faces, different instance), foil_divergence (an ALTERNATIVE \
           STRATEGY this character is pursuing in response to the same pressure — what they are \
           DOING differently, what tradeoffs they are accepting, what they are getting that \
           protagonist is not, and what they are paying for it). Strategic foil, not moral foil — \
           the foil is not there to make the protagonist look right or wrong but to show that \
           more than one rational strategy exists in this situation. Without a Foil, the \
           protagonist's choice at the Crisis can read as inevitable rather than chosen. \
           Other characters fill the role field and leave plot fields empty.\n\
         - \"scenes\": [{{\"summary\": \"..\", \
           \"purpose\": \"what the READER learns (epistemic, not emotional)\", \
           \"register\": \"..\", \
           \"characters_present\": [names], \
           \"emotional_target\": \"the reader's perceptual experience or epistemic shift; named emotions ok if they set up a strategic action\", \
           \"estimated_paragraphs\": <num>, \
           \"goal\": \"what POV character is trying to do\", \
           \"conflict\": \"what opposes\", \
           \"disaster\": \"what went worse-than-expected\", \
           \"causal_connector\": \"therefore|but (omit for first scene)\", \
           \"scene_role\": \"Inciting|Complication|Midpoint|Crisis|Climax|Resolution|Ambient\", \
           \"stakes_delta\": \"what got worse by the end of this scene, externally observable\", \
           \"required_outcomes\": [list of 1-3 specific outcomes the scene must accomplish by its end. MANDATORY for any scene that introduces a new ally, foil, or institutional player — must specify what the ally agrees to, what the foil reveals about their alternative strategy, etc. Forbidden: vague outcomes like \"Iyabo is introduced.\" Required: operational outcomes like \"Iyabo agrees to run an independent calibration on the 408 spectrometer using Mei's sample.\" Empty vec acceptable for pure transition/atmosphere scenes.], \
           \"reaction\": \"optional\", \"dilemma\": \"optional\", \"decision\": \"optional\"}}]\n\
           Assign scene_role Inciting/Complication/Midpoint/Crisis/Climax/Resolution to the scenes \
           matching the scaffold's causal spine. Other scenes get Ambient.\n\
           STAKES ESCALATION RULE:\n\
           Every scene from Complication through Climax MUST populate stakes_delta. Each delta must \
           be externally observable (not 'she felt worse'). Across the spine, deltas must MONOTONICALLY \
           WORSEN — the Midpoint delta must be harder than the Complication delta; the Crisis delta \
           harder than the Midpoint; the Climax delta the hardest and irreversible. A scene whose \
           stakes_delta could plausibly appear earlier in the sequence is mis-ranked. Setup/connective \
           scenes may leave stakes_delta empty.\n\
         - \"threads\": [{{\"description\": \"..\", \"planted_in_scene\": <0-idx>, \
           \"echoed_in_scenes\": [<0-idx>], \"paid_off_in_scene\": <0-idx or null>}}]\n\
         - \"motifs\": [{{\"description\": \"..\", \"appears_in_scenes\": [<0-idx>]}}]\n\n\
         REGISTER ASSIGNMENT (MANDATORY):\n\
         The following trained prose registers are available: [{registers}]\n\
         You MUST assign EXACTLY ONE of these register names to each scene in the \"register\" field.\n\
         Do NOT invent new register names. Do NOT leave the register field empty.\n\
         Every scene MUST have a register from this list. Use the register names exactly as written.\n\
         Choose the register that best matches the scene's intended prose style:\n\
         - \"spare\": tight, paratactic, compressed. Short sentences. spare-declarative territory.\n\
         - \"clausal\": long periodic sentences, subordinate clauses, semicolons. Woolf/James.\n\
         - \"concrete\": sensory detail, physical description, grounded imagery. Conrad.\n\
         - \"fluid\": flowing prose, lyrical rhythm, stream of consciousness. Joyce/Woolf.\n\n\
         Target length: ~{target_length} words\n\n\
         Respond with ONLY the JSON object.",
    )
}

/// Format a PlotScaffold as a frozen-context block for injection into
/// the outline development prompt. Empty string if no scaffold.
pub fn format_scaffold_section(scaffold: &crate::types::PlotScaffold) -> String {
    let mut s = String::new();
    s.push_str("\nFROZEN PLOT SCAFFOLD (do not alter; populate the outline to match):\n");
    s.push_str(&format!(
        "- Controlling idea: {}\n",
        scaffold.controlling_idea
    ));
    s.push_str(&format!("- Forced choice at climax: {}\n", scaffold.forced_choice));
    s.push_str(&format!(
        "- Protagonist: {} — misbelief: \"{}\"\n",
        scaffold.protagonist_name, scaffold.protagonist_misbelief
    ));
    s.push_str(&format!(
        "- Antagonist: {} — incompatibility: \"{}\"\n",
        scaffold.antagonist_name, scaffold.antagonist_incompatibility
    ));
    s.push_str("- Causal spine:\n");
    for node in &scaffold.causal_spine {
        s.push_str(&format!(
            "  * {:?}: {}\n",
            node.role, node.summary
        ));
    }
    s.push_str(
        "Populate the outline's characters and scenes to match this scaffold. \
         The protagonist_name, antagonist_name, misbelief, incompatibility, forced_choice, \
         and causal_spine scenes are FROZEN. Do not reinvent them. Invent supporting \
         characters, motifs, threads, and non-spine scenes as needed.\n",
    );
    s
}
