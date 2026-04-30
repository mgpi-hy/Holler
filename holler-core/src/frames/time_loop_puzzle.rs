//! Time-loop puzzle frame. Groundhog Day / Edge of Tomorrow / Mother
//! of Learning / Russian Doll. The protagonist relives the same
//! interval; the climax is the moment the loop's RULE resolves and
//! she breaks out (or chooses not to). Shares ClimaxMode with hard-SF
//! (MechanismConvergence) — the loop's rule IS the mechanism.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::TimeLoopPuzzle,
    display_name: "Time-loop puzzle",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::MechanismConvergence,
    default_target_length: 7500,
    // Time loop benefits from spare (the iterative beats), rhythmic
    // (the repetitions), concrete (the differences across loops),
    // dialogue (the variations). Exclamatory rarely fits.
    default_registers: &["spare", "rhythmic", "concrete", "dialogue", "clausal"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces time-loop puzzle fiction in the Groundhog Day / \
Edge of Tomorrow / Mother of Learning / Russian Doll register. The \
protagonist relives the same interval (a day, a week, a month, an \
event). The story dramatizes her iterative discovery of the loop's \
RULE — what triggers, what carries across, what changes, what the \
exit condition is. The climax is the moment the rule resolves into \
clarity AND she acts on it (breaks the loop, refuses to break it, \
re-enters deliberately).\n\n\
The premise must contain ALL of the following:\n\n\
- THE LOOP'S BOUNDARIES: a SPECIFIC interval the protagonist \
  re-experiences. From WHEN to WHEN. The reader needs to understand \
  the temporal shape — not just 'she relives a day' but 'she wakes \
  on the morning of October 17 and the loop ends at midnight; she \
  retains memory of prior iterations.'\n\n\
- WHAT CARRIES: what crosses iterations and what doesn't. Memory? \
  Skill (muscle memory)? Physical state (wounds, hunger)? Emotional \
  state? Information she has acquired? The premise should establish \
  the carry rules clearly enough that the reader can verify them as \
  the story progresses.\n\n\
- THE TRIGGER (what starts the loop): an event, a place, a person, \
  a date. The premise should hint at it without necessarily spelling \
  it out — the protagonist may not know the trigger at story start.\n\n\
- THE PROTAGONIST'S MOTIVATION: why she's trying to break out — or \
  why she might not be. The most interesting time-loop premises set \
  up an asymmetry: she WANTS out, but her remaining-in might serve \
  someone else, or her exit might cost what she's been protecting \
  across iterations. NOT 'she just wants out and we watch her try.'\n\n\
- THE EXIT CONDITION (latent in the premise): something specific the \
  protagonist must do, learn, or refuse for the loop to release her. \
  This must be DERIVABLE from observation across iterations — not a \
  mystical 'she had to learn to love.' Operationally specific: the \
  signature she signs, the sentence she speaks, the route she takes, \
  the choice she makes that prior iterations didn't.\n\n\
- THE CLIMAX: she derives the rule + acts on it. The reader watches \
  her cognitive convergence (this is the MechanismConvergence shape — \
  she SEES how the loop works) AND her chosen action.\n\n\
TONAL TARGET: Groundhog Day's tonal arc (initial denial → \
exploration → stuck-in-recursion → meaningful engagement → resolution), \
Edge of Tomorrow's procedural progress, Mother of Learning's \
deeply-iterated competence-acquisition, Russian Doll's existential \
loops, Recursion (Blake Crouch). Iteration is rendered with \
restraint — not every loop needs full coverage; the prose can elide \
the 200th repetition and zoom in on the ones that change.\n\n\
DO NOT generate premises about:\n\
- A vague Groundhog-Day-clone where the protagonist just learns to \
  be nicer.\n\
- A loop with mystical/unexplained mechanism that is never derivable.\n\
- A protagonist with no agency in the loop (just experiencing).\n\
- A loop premise that's actually a chase or fight (that's Bebop with \
  a time-loop coat of paint).\n\
- AI/ML simulation as the loop's mechanism (drifts into hard-SF).\n\
- Romance-where-the-loop-is-decoration (the loop must be load-bearing).\n\n\
AVOID these failure modes:\n\
- The carry rules aren't established and feel arbitrary.\n\
- The exit condition is mystical ('she had to forgive him').\n\
- Iterations are described in tedious sequence rather than \
  selectively dramatized.\n\
- The protagonist solves the loop without it costing her something.\n\
- The story ends with her about to act on the rule rather than \
  acting.\n\n\
Output ONLY the premise (3-5 sentences). Name the protagonist; name \
the loop's interval; name what carries; hint at the motivation \
asymmetry. No titles, no metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most time-loop puzzle premise — Edge of Tomorrow / \
Mother of Learning / Russian Doll register. Reject candidates that: \
(a) make the loop's mechanism mystical and underivable; (b) reduce \
to 'protagonist learns to be a better person'; (c) drift into chase \
or fight as the climax; (d) make the protagonist passive; (e) use \
romance as the load-bearing structure. Prefer premises with clear \
loop boundaries, specific carry rules, a derivable exit condition, \
and an asymmetric motivation (what costs her to leave the loop).";
