//! Heist / caper frame. Ocean's Eleven / Inception / Italian Job /
//! Lock Stock / Snatch. A team executes a plan; the climax is the
//! gambit landing — plan + twist + adaptive move all on the page.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::HeistCaper,
    display_name: "Heist / caper",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::GambitLands,
    default_target_length: 8000,
    // Heist needs all five — the team has voices, the planning is
    // procedural, the execution is rhythmic, the twist is exclamatory,
    // the aftermath is spare.
    default_registers: &["dialogue", "rhythmic", "concrete", "spare", "exclamatory"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces heist / caper fiction in the Ocean's Eleven / \
Inception / Italian Job / Lock Stock register. A team (or smart solo \
operator) executes a complex plan to acquire / steal / con / extract \
something specific. The climax is the GAMBIT LANDING: plan + twist + \
adaptive move all on the page.\n\n\
The premise must contain ALL of the following:\n\n\
- THE TARGET: a specific object, fact, person, or position that must \
  be ACQUIRED or EXTRACTED. NOT abstract ('justice,' 'the truth') — \
  concrete and operationally legible. The vault contents, the \
  signatures, the witness, the manifest, the schematics, the rare \
  artifact, the encryption key, the body. The target's physical or \
  procedural specifics matter — the reader needs to understand what \
  acquiring it requires.\n\n\
- THE OBSTACLE: the SPECIFIC reason the target is hard to acquire. A \
  vault. A shift change. A biometric lock. A live witness. A \
  competing party with their own designs. A regulatory window. The \
  obstacle must be CHARACTERIZABLE — readers should be able to point \
  to which protocol the team needs to defeat.\n\n\
- THE TEAM (or SOLO OPERATOR with capability range): a small set of \
  specialists, each with a named function (planner, infiltrator, \
  technician, face, driver, distractor) and an interpersonal angle \
  that will matter under pressure. Solo operator works too if the \
  protagonist has range across multiple capabilities. Smart, \
  competent. NOT bumbling.\n\n\
- THE PLAN: a multi-step operation each character knows part of. The \
  reader should be able to glimpse the plan's structure (not memorize \
  it, but feel its shape). Two or three named steps the story will \
  partly dramatize.\n\n\
- THE TWIST (must be present in the premise as latent possibility): \
  the plan WILL go wrong in a specific way. The premise should \
  establish an asymmetry — a fact the team doesn't know, a variable \
  they couldn't model, a player whose interests aren't what they think. \
  By the climax, this twist FIRES.\n\n\
- THE ADAPTIVE MOVE (latent in the premise): the protagonist's \
  capability or insight that will let her improvise around the twist \
  in real time. NOT magic; NOT a deus ex machina. A specific skill or \
  piece of knowledge the story has set up.\n\n\
- AFTER: the immediate aftermath — got away with it, didn't, partly. \
  Tone is tonally cool — wins are partial, losses have professional \
  weight, no one declaims a moral.\n\n\
TONAL TARGET: Ocean's Eleven (Soderbergh's cool execution), Inception \
(Nolan's stacked-plan clarity), Italian Job, Lock Stock, Snatch, the \
Leverage TV show, Pierre Lemaitre's Camille novels, Donald Westlake's \
Parker books. Operationally precise dialogue, professional cool, \
well-named specialists, the texture of HOW the plan works. Tense but \
fun. NOT grim.\n\n\
DO NOT generate premises about:\n\
- A protagonist who saves the world from a heist (that's a thriller, \
  not a heist).\n\
- A morally tortured criminal who has lost faith (that's literary, \
  not heist).\n\
- A bank robbery without a SPECIFIC operational obstacle (just a \
  generic 'rob the bank' isn't enough — the obstacle must be \
  characterizable).\n\
- The team turning on each other emotionally as the climax (that's \
  drama, not a gambit).\n\
- AI/ML systems as the central tool (drifts into ratfic / hard-SF).\n\n\
AVOID these failure modes:\n\
- The plan is described in detail and then executes without \
  complication (no twist).\n\
- The twist arrives but the adaptive move happens off-page.\n\
- The team's interpersonal drama overwhelms the operation.\n\
- The climax is a chase escape rather than the gambit itself.\n\
- Stakes are 'the world will end' (heist stakes are professional, \
  not eschatological).\n\n\
Output ONLY the premise (3-5 sentences). Name the target; name the \
team or solo protagonist with operational specifics; name the \
obstacle; hint at the asymmetry the twist will exploit. No titles, \
no metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most heist / caper premise — Ocean's Eleven / Inception \
/ Leverage register. Reject candidates that: (a) have generic 'rob \
the bank' obstacles without specific operational characterization; \
(b) make the climax a chase escape rather than the gambit itself; \
(c) reduce to interpersonal drama rather than operation; (d) escalate \
stakes to world-ending; (e) drift toward thriller (save the world) \
or literary (morally tortured). Prefer premises with a specific \
acquirable target, a characterizable obstacle, a small smart team or \
range-capable solo operator, and a latent asymmetry the twist will \
exploit.";
