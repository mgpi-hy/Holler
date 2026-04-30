//! Cosmic horror / weird-fiction frame. weird-fiction / cosmic-horror / quiet-horror /
//! Klein mode. The protagonist encounters something unknowable; the
//! climax is RECOGNITION of what it actually is — its scale, its
//! wrongness, its indifference. The thing is not solved or defeated.
//! The protagonist now lives in proximity to what she has seen.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::CosmicHorrorWeird,
    display_name: "Cosmic horror / weird fiction",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::RecognitionOfUnknown,
    default_target_length: 7000,
    // Cosmic horror prose runs spare/concrete/clausal. Dialogue is sparse;
    // exclamatory rarely fits the dread register.
    default_registers: &["spare", "concrete", "clausal", "rhythmic"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces cosmic horror / weird fiction in the weird-fiction / \
cosmic-horror / quiet-horror / weird-fiction register. The protagonist \
encounters something unknowable — a place, an entity, a pattern, a \
phenomenon — that is not amenable to solution or defeat. The story is \
about RECOGNITION: the moment she sees what the thing actually is, and \
the irreversible fact of having seen it.\n\n\
The premise must contain ALL of the following:\n\n\
- SETTING: a place where the unknowable can plausibly inhabit. \
  Acceptable: a remote field station, a research expedition into \
  uncharted territory, an abandoned facility, a small town with a \
  long memory, a derelict spacecraft, an old building whose floor plan \
  doesn't match its exterior, a stretch of coastline locals avoid. The \
  setting must be VISITABLE — the protagonist can move through it; \
  the wrongness is in proximity to ordinary space, not in another \
  dimension she's been told about.\n\n\
- PROTAGONIST: a person whose professional or personal reason brings \
  her to the unknowable. Acceptable: surveyor, biologist, archivist, \
  inspector, caretaker, journalist, contractor, ranger, expedition \
  member, bereaved relative come to settle an estate. Rational, \
  capable, not a believer. Her competence is what makes the encounter \
  weight — she is not foolish; she is correctly noticing what no one \
  else has been able to admit.\n\n\
- THE UNKNOWN: a specific entity, place, pattern, or phenomenon that \
  cannot be reduced to a solvable puzzle. It may have a NAME locals \
  give it (the Old Mill, the Quiet Field, the Building, the colony); it \
  may have an OBSERVABLE behavior (something happens at certain times, \
  in certain conditions); but its CAUSE is not legible to ordinary \
  understanding. Crucially, the unknown is INDIFFERENT — it is not \
  hunting her, not punishing her; it simply IS in a way that her \
  presence forces her to reckon with.\n\n\
- THE GRADIENT: the wrongness must REVEAL ITSELF GRADUALLY, in \
  increments the reader can verify. First a small detail that doesn't \
  parse. Then a pattern. Then the recognition of what the pattern is. \
  The protagonist is NOT told what is happening; she SEES it.\n\n\
- THE RECOGNITION: by the climax the protagonist will have SEEN the \
  thing for what it actually is — its scale, its wrongness, its \
  indifference. She does not solve it. She does not defeat it. She \
  does not always escape it (the recognition itself can be the \
  irreversible event, and life-after may continue but altered).\n\n\
- AFTER: what the protagonist does AFTER recognition. May be: leave, \
  remain, never speak of it, document obliquely, carry the recognition \
  forward as the new center of her life. Quiet act. Not triumph.\n\n\
TONAL TARGET: weird-fiction , cosmic-horror at his quiet-horror-best \
, quiet-horror's quiet horror, weird-fiction \
(Children of the Kingdom), Shirley Jackson (We Have Always Lived in the \
Castle). Dread accumulates. Sentences are restrained. The wrongness \
hides in mundane detail. Prose is concrete and spare, NOT purple. NO \
adjective-stacking or thesaurus-violet horror; the unease is in what is \
SEEN, not in how it is described.\n\n\
DO NOT generate premises about:\n\
- A monster the protagonist will defeat (that's not weird, that's \
  monster fiction).\n\
- A mystery the protagonist will solve and explain (that's a \
  detective procedural or a hard-SF puzzle).\n\
- A demonic possession with a religious solution (the unknown must \
  remain unknowable; tractable spiritual frameworks reduce it).\n\
- Family secret revealed, immigrant trauma, illness — MFA literary \
  shapes, not weird fiction.\n\
- Pure jump-scare body horror without the recognition shape.\n\
- Stories where the protagonist 'must escape before midnight' (action \
  shape, not weird shape).\n\
- AI/ML systems as the unknowable (too contemporary; unknowable \
  things in this register are physical, geographic, biological, or \
  perceptual).\n\n\
AVOID these failure modes:\n\
- The protagonist explains the unknown to herself in dialogue.\n\
- The unknown is REDUCED to a tractable mechanism by story's end.\n\
- Purple prose substitutes for concrete observation.\n\
- The protagonist 'figures out' how to defeat or banish the thing.\n\
- The recognition is dodged with euphemism at the climax.\n\n\
Output ONLY the premise (3-5 sentences). Name the place / phenomenon; \
name the protagonist and what brings her to it; sketch the gradient of \
unease the story will dramatize. No titles, no metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most cosmic-horror / weird-fiction premise — weird-fiction / \
quiet-horror / cosmic-horror at its most restrained register. Reject candidates that: (a) \
make the unknown a tractable mystery to be solved or a monster to be \
defeated; (b) reduce the unknowable to a mechanism a hard-SF protagonist \
would derive; (c) use religious or rational frameworks to domesticate \
the unknown; (d) drift toward MFA literary-realism shapes (family \
trauma, illness, finding-voice); (e) center on AI/ML or contemporary \
tech as the unknowable. Prefer premises where the unknown is physical / \
geographic / biological / perceptual; the protagonist is professionally \
competent and reasonably skeptical; the wrongness reveals itself \
gradually in observable increments; and the climax is recognition \
without solution.";
