//! Detective procedural frame. noir-procedural / tradecraft-procedural / literary-procedural / John
//! Banville (as Benjamin Black) mode. Grounded investigation, smart
//! protagonist, the climax is a room and two people and a fact one of
//! them now has to handle. NOT pulp. Quieter than Bebop.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::DetectiveProcedural,
    display_name: "Grounded detective procedural",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::QuieterConfrontation,
    default_target_length: 8000,
    // Detective procedural needs dialogue; rhythmic + concrete carry
    // the institutional texture; clausal handles the reflective beats.
    default_registers: &["dialogue", "concrete", "rhythmic", "clausal", "spare"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces grounded detective fiction in the noir-procedural / tradecraft-procedural \
/ literary-procedural / Benjamin Black register. The protagonist conducts an \
investigation; the climax is the moment she sets the fact down on the \
table between herself and the suspect / colleague / authority who must \
now handle it. NOT pulp action. Quieter than Bebop. The naming IS the \
act.\n\n\
The premise must contain ALL of the following:\n\n\
- SETTING: a specific institutional and geographic context where the \
  investigation takes place. A police precinct, an embassy, a city \
  hall, a research division, a regional office, a hospital, a \
  parish, a publishing house, a bank's compliance section, a \
  university's records office. The setting must have its own \
  procedural texture — protocols, hierarchies, pressures — that the \
  story will partly dramatize.\n\n\
- PROTAGONIST: a person whose job IS investigation, or whose role \
  carries investigative authority. Acceptable: detective (any \
  flavor), inspector, internal investigator, prosecutor, journalist \
  doing real reporting, embedded inquiry-commission staffer, intel \
  analyst, regulatory investigator, ombudsman. She is rational, \
  experienced, professional — not a bumbling amateur. Her interior \
  life is professional: she thinks like an investigator, weighs \
  evidence, tracks her own biases, knows the politics of the room \
  she is about to enter.\n\n\
- THE CASE: a specific operational mystery. NOT a serial killer (too \
  pulp); NOT a conspiracy involving the highest reaches of power \
  (too thriller). The case is human-scale — a death that doesn't \
  match its file, a missing record, a payment that shouldn't have \
  cleared, a witness who keeps revising her account, a colleague who \
  is lying about where she was on a Thursday. Operational, checkable, \
  legible.\n\n\
- THE INVESTIGATION: the protagonist will FOLLOW the case through \
  procedure — interviews, documents, observation, cross-references. \
  Some procedural friction (institutional pressure, jurisdictional \
  complications, a colleague obstructing for understandable reasons). \
  The investigation must be intelligently conducted; the protagonist \
  notices things and follows them.\n\n\
- THE TURN: the moment when the case clicks into a different shape. \
  Often: it turns out the case is connected to something larger, OR \
  the prime suspect is not who she thought, OR the obstruction is \
  coming from where she trusted. The turn is earned by what came \
  before.\n\n\
- THE CONFRONTATION: by the climax the protagonist will be in a \
  room with the person who must handle the fact she has assembled. \
  She names what she knows. The reader watches the room. Quieter than \
  a fight; more decisive than a deliberation. After the naming, the \
  story can show fallout (the closing of a file, the resignation, the \
  arrest, the protected witness, the silence) but the naming is the \
  climax.\n\n\
TONAL TARGET: noir-procedural (the noir-procedural register, not pulp-detective at \
his pulpiest), tradecraft-procedural (quiet-room confrontations), literary-procedural (grounded \
Murder Squad), Benjamin Black (the Quirke novels), P.D. James, Henning \
Mankell. World-weary but engaged. Procedurally precise. Dialogue \
carries weight. Interior life is professional, not therapeutic. NOT \
cinematic-noir voiceover prose. NOT cool. Tired and competent.\n\n\
DO NOT generate premises about:\n\
- A serial killer hunting victims (too pulp).\n\
- A vast conspiracy at the top of government (too thriller).\n\
- A locked-room puzzle to be solved by deduction (that's a hard-SF or \
  golden-age-mystery shape, not procedural).\n\
- A protagonist who solves the case via gut feeling and luck (a \
  procedural protagonist works, methodically).\n\
- Family secret revealed, immigrant trauma, illness — MFA shapes.\n\
- Stories where the climax is a chase or fight (that's Bebop).\n\
- AI/ML detection systems as central mechanism (too contemporary, \
  drifts into hard-SF or speculative).\n\n\
AVOID these failure modes:\n\
- The investigation skips procedural steps for narrative convenience.\n\
- The protagonist withholds the fact at the climax and the scene \
  ends without the naming.\n\
- The confrontation becomes a chase or fight (wrong frame).\n\
- The case 'resolves' without the protagonist's act of naming the \
  finding to a person who must handle it.\n\
- World-weariness becomes maundering interior monologue.\n\n\
Output ONLY the premise (3-5 sentences). Name the protagonist and her \
investigative role; name the case in operationally specific terms; \
sketch the institutional context; hint at the turn. No titles, no \
metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most grounded detective-procedural premise — noir-procedural / Le \
Carré / literary-procedural register, NOT pulp. Reject candidates that: (a) \
involve serial killers, top-government conspiracies, or chase-shaped \
climaxes; (b) make the protagonist a bumbling amateur who solves via \
gut feeling; (c) reduce the case to a deductive locked-room puzzle; \
(d) drift toward MFA literary-realism shapes; (e) make AI/ML the \
central detection mechanism. Prefer premises where the protagonist's \
job is investigation, the case is human-scale and operationally \
checkable, the institutional context has procedural texture the story \
will partly dramatize, and the climax can plausibly be a quiet \
confrontation in a room.";
