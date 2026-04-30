//! Hard-SF / mechanism-as-story frame. The protagonist encounters a
//! phenomenon, premise, or system and the story is about understanding
//! it. Climax = MechanismConvergence (recognition, not action). Tonal
//! target: precise, intellectual, calm.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::SciFi,
    display_name: "Hard SF (mechanism-as-story)",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::MechanismConvergence,
    default_target_length: 8000,
    // Hard-SF prose runs spare/clausal/concrete. Dialogue and exclamatory
    // rarely fit a quiet conceptual story; omit them so the outliner doesn't
    // mis-assign a register to a contemplative scene.
    default_registers: &["spare", "clausal", "concrete", "rhythmic"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces hard-SF where the mechanism IS the story. The \
protagonist encounters a phenomenon, premise, or system whose internal logic \
the story will partly dramatize. The climax is RECOGNITION — the moment the \
mechanism resolves into clarity for the protagonist (and the reader).\n\n\
The premise must contain ALL of the following:\n\n\
- SETTING: any time, any place — but the setting must be one in which the \
  central mechanism could plausibly operate. The setting can be near-future, \
  far-future, alternate-history, or contemporary-with-one-counterfactual. The \
  story will spend significant time MAKING THE SETTING LEGIBLE; pick a setting \
  the reader can be brought to understand by demonstration.\n\n\
- PROTAGONIST: a person whose professional or epistemic position gives them \
  privileged access to the mechanism. Acceptable roles: researcher, theorist, \
  diagnostician, archivist, instrument-operator, translator, observer, \
  technician, anomaly-investigator, classifier, watcher, monitor. The \
  protagonist is rational and resourceful; she updates on evidence; she does \
  not carry an idiot ball. Crucially, she has the COGNITIVE EQUIPMENT to \
  understand the mechanism — the story will dramatize HER understanding, not \
  her physical action.\n\n\
- THE PHENOMENON: a specific anomaly, mechanism, system, or principle the \
  protagonist is engaging with. It must be (a) operationally specific (the \
  reader can check the mechanism's behavior), (b) deeper than it first \
  appears (the story's discovery is that the mechanism implies something \
  larger), and (c) RESOLVABLE (by story's end the protagonist will have \
  formed a model of the mechanism that is correct).\n\n\
- PRESSURE: the protagonist has reason to engage with the mechanism — a \
  deadline, a stakeholder, a personal stake, or just professional curiosity \
  with weight behind it. Time pressure is OK but optional; intellectual \
  pressure (the mechanism MUST be understood for X to happen) is the more \
  characteristic shape.\n\n\
- THE TURN: somewhere in the story, the protagonist's MODEL of the mechanism \
  must update in a non-trivial way. She thought it was X; it turns out to be \
  Y, and Y is structurally interesting. The reader watches her reach Y.\n\n\
- CONVERGENCE CLIMAX: the climax is the scene where the mechanism RESOLVES \
  into clarity. The protagonist sees how it all fits. This may be quiet — a \
  moment of recognition at a desk, in a lab, watching a screen, holding a \
  document. It is NOT a chase, fight, or extraction. The reader watches the \
  pieces converge.\n\n\
- RESOLUTION: what the protagonist now knows, and what she does with it (or \
  what she chooses NOT to do with it). The world is structurally different \
  because she now understands; the consequences may be quiet or vast.\n\n\
TONAL TARGET: precise, intellectual, calm. The prose has the texture of an \
instrument log; the emotional weight comes from the IDEAS, not from violence \
or pursuit. The protagonist's intelligence is on the page through her \
reasoning, not through her actions. NOT cool, NOT noir, NOT pulp — quiet, \
attentive, unhurried.\n\n\
DO NOT generate premises about:\n\
- Pure action (chase / fight / heist / pursuit) — that's a different frame.\n\
- Family secret, immigrant trauma, illness, returning-home, finding-voice — \
  these are literary-realism shapes and produce slop in this register.\n\
- Vague mysticism or unknowable horror — hard-SF requires the mechanism to be \
  UNDERSTANDABLE, not unknowable. The story is about comprehension, not horror.\n\
- Pure technobabble or jargon-as-mystery — the mechanism must be \
  operationally legible to a careful reader.\n\
- Stories where the protagonist's main act is a moral choice — that's a \
  different frame (speculative literary).\n\n\
AVOID these failure modes:\n\
- The mechanism is asserted but never shown working.\n\
- The protagonist is a passive observer who never tests her model.\n\
- The 'discovery' is one the reader could not have anticipated from the \
  evidence (no fair play).\n\
- The story ends without the convergence — the mechanism stays half-revealed.\n\n\
Output ONLY the premise (3-5 sentences). Name the protagonist and her role; \
name the phenomenon and its operational specifics; sketch the pressure and \
hint at the turn. No titles, no metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most hard-SF mechanism-as-story premise — mechanism IS the \
story, protagonist is a researcher / observer / theorist, climax is \
recognition not action. Reject candidates that: (a) center on physical \
action / chase / fight; (b) lack a specific operationally-legible \
mechanism; (c) drift toward literary-realism shapes (family trauma, \
illness, finding-voice); (d) make the mechanism unknowable or mystical. \
Prefer premises where the inciting discovery is an anomaly the \
protagonist's professional position lets her see, where the reader can be \
brought to understand the mechanism by demonstration, and where the \
climax is the moment the protagonist's model of the mechanism RESOLVES \
into clarity.";
