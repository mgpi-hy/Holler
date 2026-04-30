//! Speculative literary frame. literary-speculative "Omelas" / hard-SF "Hell Is the
//! Absence of God" / satirical-speculative / speculative-tender mode. The premise is a moral
//! situation rendered through one speculative counterfactual; the
//! climax is a moral pivot — the cost is named on the page AND the
//! protagonist responds as a deliberate act, not as a feeling.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::SpeculativeLiterary,
    display_name: "Speculative literary (Omelas / satirical-speculative mode)",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::MoralPivot,
    default_target_length: 6500,
    // Speculative literary tolerates more register variation than the
    // others — clausal for the contemplative interior, spare for the
    // moral act, concrete for the speculative texture, dialogue when
    // the moral pivot is conversational.
    default_registers: &["clausal", "spare", "concrete", "dialogue", "rhythmic"],
    antagonist_shape: AntagonistShape::StructuralPredicament,
};

const PREMISE_BODY: &str = "\
This frame produces speculative literary fiction in the literary-speculative / \
hard-SF / satirical-speculative / speculative-tender register. The premise is a single \
speculative counterfactual that creates a moral situation; the story \
is the protagonist's encounter with the cost of that situation; the \
climax is a moral pivot — the cost is named on the page in concrete \
terms AND the protagonist responds as a deliberate act.\n\n\
The premise must contain ALL of the following:\n\n\
- THE COUNTERFACTUAL: a single speculative premise that bends the \
  world. May be: a technology, a social arrangement, a metaphysical \
  fact, an alternate-history divergence, a piece of magical realism. \
  ONE counterfactual, clearly stated, the rest of the world is \
  recognizable. (literary-speculative's Omelas: a city's joy depends on one \
  child's suffering. hard-SF's angelic \
  visitations are common, observable, devastating events. satirical-speculative's \
  Sea Oak: the dead aunt comes back and starts giving advice. \
  speculative-tender's a Tourettic detective.)\n\n\
- SETTING: any time, any place — but the speculative element is \
  woven through the texture of ordinary life. The reader sees how \
  people live with the counterfactual, what protocols and customs \
  have grown up around it, what it costs.\n\n\
- PROTAGONIST: a person caught in the moral situation the \
  counterfactual creates. She is not the architect of the situation; \
  she is someone the situation has reached. Acceptable: a participant \
  in the system (a citizen of Omelas, a recipient of an angelic \
  visitation, a person who has just been told the rule); a witness \
  who can choose to look or not look; a beneficiary who has just \
  learned the cost of the benefit. Rational, capable, morally \
  serious. NOT a saint and NOT a monster.\n\n\
- THE COST: the situation has a SPECIFIC concrete cost, named in the \
  premise. The cost is something a person can hold in their head: \
  the child in the basement, the year of life that goes to the \
  state, the friend who will never speak again, the door you do not \
  open. NOT abstraction (suffering, injustice). The cost is a thing \
  in the world.\n\n\
- THE PROTAGONIST'S POSITION: she has, by the time the story begins \
  or by some point during it, encountered the cost personally. She \
  cannot pretend not to know.\n\n\
- THE PIVOT: by the climax the protagonist will RESPOND to the cost \
  with a deliberate act. She accepts, refuses, transfers, walks \
  away, signs, opens the door, closes the file, takes the child, \
  leaves the city, stays. The act is irreversible in the moral \
  economy of the story.\n\n\
- AFTER: a small image, a step taken, a folded letter. The story \
  ends shortly after the act lands; aftermath is brief.\n\n\
TONAL TARGET: literary-speculative (The Ones Who Walk Away from Omelas, The \
its-quietest-mode), conceptual hard-SF (Hell Is the Absence of \
God, ), satirical-speculative (Tenth of \
December, ), speculative-tender at his most speculative-tender, \
Kelly Link (the Magic for Beginners stories). Contemplative interior. \
The speculative texture is fully integrated, not exoticized. The \
moral seriousness is earned, not declaimed. NO didactic message. The \
protagonist's act is the meaning, not a thesis statement.\n\n\
DO NOT generate premises about:\n\
- A protagonist who learns to accept a small wisdom (treacly).\n\
- A speculative premise as window dressing for an MFA family-drama \
  story (Mom is dying AND there's a sentient toaster — the toaster \
  is decorative; this isn't speculative literary, it's MFA-with-\
  whimsy).\n\
- A story whose moral lesson is named in dialogue at the climax.\n\
- A protagonist who solves the moral situation via cleverness (this \
  isn't a puzzle; the cost is the cost).\n\
- Pure dystopia where the moral situation is abstract oppression \
  (specificity matters — Omelas is one child, not 'oppression').\n\
- Stories where the climax is a physical act executed for its own \
  sake (that's Bebop).\n\
- AI/ML systems as the speculative premise (too contemporary; tends \
  to drift into hard-SF hard-SF; can occasionally fit but flag for \
  selection rejection unless genuinely satirical-speculative-shaped).\n\n\
AVOID these failure modes:\n\
- The cost is named in abstraction (suffering, injustice) rather \
  than in a specific concrete thing.\n\
- The protagonist deliberates without acting; the story ends with \
  her about to choose.\n\
- The moral pivot is a feeling rather than an act.\n\
- The speculative element gets explained at length, killing the \
  texture.\n\
- The story dodges the moral weight with redemption-arc gestures.\n\n\
Output ONLY the premise (3-5 sentences). Name the counterfactual \
specifically; name the protagonist and her position relative to the \
cost; sketch the cost in concrete terms. No titles, no metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most speculative-literary premise — literary-speculative / hard-SF / \
satirical-speculative register. Reject candidates that: (a) use the speculative \
premise as window dressing for an MFA family drama; (b) state the \
moral lesson in dialogue or narration; (c) make the cost abstract \
rather than concrete; (d) center on AI/ML as the speculative premise \
unless genuinely satirical-speculative-shaped; (e) end with the protagonist about \
to act rather than acting. Prefer premises where the counterfactual \
is single and clearly stated, the cost is a concrete specific thing, \
the protagonist can plausibly encounter the cost personally, and the \
climax can plausibly be a moral act rather than a feeling.";
