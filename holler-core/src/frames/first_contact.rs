//! First-contact frame. encounter-with-the-OTHER
//! with Rama / Solaris / Blindsight. The protagonist encounters
//! genuinely-other intelligence; the climax is PARTIAL COMMUNICATION
//! — a specific signal crosses, neither side fully understands the
//! other, the contact is irreversible.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::FirstContact,
    display_name: "First contact",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::PartialCommunication,
    default_target_length: 8000,
    // First contact prose runs spare (the moments of attention),
    // clausal (the reflective interior), concrete (the physical/
    // signal detail), rhythmic (the tempo of attempt-response cycles).
    default_registers: &["spare", "clausal", "concrete", "rhythmic", "dialogue"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces first-contact fiction in the Story of Your Life / \
Embassytown / Rendezvous with Rama / Solaris / Blindsight register. \
The protagonist encounters a genuinely-OTHER intelligence — alien, \
artificial, ancient, or so different in cognitive architecture that \
contact is non-trivial. The climax is PARTIAL COMMUNICATION: a \
specific signal crosses, what each side comprehends is partial and \
asymmetric, and the contact changes what is possible in both worlds.\n\n\
The premise must contain ALL of the following:\n\n\
- THE OTHER: a specific entity, species, or intelligence that is \
  GENUINELY non-human in cognitive architecture. NOT a humanoid \
  alien with funny features. NOT an AI that thinks faster than us. \
  Something whose perception, time-sense, value structure, or \
  representation system is structurally different — and the story \
  will partly dramatize that difference. Acceptable: a species that \
  perceives time non-sequentially, an intelligence distributed across \
  bodies, a hive that thinks in territorial gradients, an artifact \
  that responds to attention rather than instruction, a planetary \
  organism, a swarm.\n\n\
- THE PROTAGONIST: a person whose role positions her at the contact \
  surface. Acceptable: linguist, xenobiologist, diplomat, first-\
  observation-team specialist, signal analyst, anthropologist, \
  caretaker of an artifact, embassy staffer, translator. Rational, \
  professionally trained, NOT a Believer. Her competence is what \
  makes the encounter weight.\n\n\
- THE CONTACT SURFACE: the specific medium through which contact is \
  attempted. A signal, a behavior, a ritual, a physical interaction, \
  a documented pattern, an artifact that responds. The premise should \
  name HOW the protagonist engages with the other — what she does, \
  what she observes, what she sends back.\n\n\
- THE ASYMMETRY: a specific way the other's comprehension differs \
  from ours that the story will dramatize. NOT 'they think \
  differently' — name it: they perceive past and future as adjacent; \
  they have no concept of singular versus plural; they communicate by \
  modulating ambient temperature; they value duration over outcome.\n\n\
- THE QUESTION: what the protagonist is trying to learn or achieve. \
  Why is contact happening NOW? Why is THIS protagonist the one \
  attempting it? Time pressure or intellectual pressure both work.\n\n\
- THE CROSSING: by the climax, a specific signal crosses. Neither \
  side fully understands. The protagonist has changed in a way her \
  own colleagues won't be able to verify; the other has registered \
  the protagonist in a way she can't fully recognize. The contact is \
  irreversible.\n\n\
TONAL TARGET: conceptual hard-SF (Story of Your Life — note the cognitive \
restructuring), China Miéville (Embassytown — the Hosts and the \
language they cannot lie in), Arthur C. Clarke (Rama — the artifact \
that doesn't acknowledge us), Stanisław Lem (Solaris — the planet that \
returns dead loved ones without ever speaking), Peter Watts \
(Blindsight — non-conscious intelligence). Precise, attentive, awed \
without being mystical. The other is NOT us in a costume.\n\n\
DO NOT generate premises about:\n\
- An invading alien army the protagonist fights (that's military SF, \
  not first contact).\n\
- An alien who befriends a human and learns about love (that's \
  domestic SF; humanizes the other).\n\
- AI gaining sentience and threatening humanity (drifts into thriller \
  or near-future-AI-discourse).\n\
- A psychic protagonist who 'just understands' the other.\n\
- The other being reduced to a metaphor for human Other (immigrant \
  experience, disability — these deserve their own stories, not first \
  contact decoration).\n\
- Stories where the climax is the human's discovery of HOW the other \
  works (that's hard-SF hard-SF, not first contact — the contact frame \
  preserves alterity).\n\n\
AVOID these failure modes:\n\
- The other comprehends the protagonist totally (no asymmetry, no \
  contact event).\n\
- The contact reduces to translation 'figured out.'\n\
- The climax is a fight or flight rather than a contact event.\n\
- The other is anthropomorphized in late chapters for emotional \
  payoff.\n\
- The signal that crosses is vague ('they understood each other').\n\n\
Output ONLY the premise (3-5 sentences). Name the protagonist and her \
role; name the other and one specific way it differs from human \
cognition; name the contact surface; sketch the question. No titles, \
no metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most first-contact premise — Story of Your Life / \
Embassytown / Rama / Solaris register. Reject candidates that: (a) \
treat the other as humans-in-costume; (b) make the climax a fight or \
flight; (c) reduce the contact to figured-out translation; (d) use \
the other as metaphor for human Other; (e) drift into thriller or \
near-future-AI-discourse. Prefer premises with a genuinely-different \
cognitive architecture, a contact-surface medium named in the \
premise, a specific cognitive asymmetry the story can dramatize, \
and a protagonist whose professional role positions her at the \
contact.";
