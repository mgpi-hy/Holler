use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::BebopRatfic,
    display_name: "Action procedural noir-SF",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::PhysicalAction,
    default_target_length: 8000,
    default_registers: &["spare", "complex", "rhythmic", "dialogue", "exclamatory"],
    antagonist_shape: AntagonistShape::ThreeFactionEquilibrium,
};

const PREMISE_BODY: &str = "\
AESTHETIC ANCHOR for this session — generate a concrete premise that fits this \
8-word concept:\n\n\
    'Rational/resourceful Mars corpo detective burns three solarpunk corpos.'\n\n\
Read this anchor literally. The premise must contain ALL of the following:\n\
- SETTING: Mars, in a future where terraforming is partial and visible. The biosphere \
  is engineered, fragile, and politically owned. Solarpunk infrastructure (algae bioreactors, \
  vertical agriculture, distributed micro-grids, mycelium habitat panels, atmospheric \
  vapor towers) is the surface aesthetic; corporate capture of that infrastructure is \
  the underneath.\n\
- POLITICAL UNITS: exactly three named corpos, each controlling a different leg of the \
  Mars economy (e.g., one runs the regolith-to-soil bioreactors, one runs the orbital \
  freight, one runs the atmospheric processors — invent something specific). They are \
  not allies. They are not enemies in open war. They are in a stable extractive \
  equilibrium that the protagonist's investigation is going to break.\n\
- PROTAGONIST: rational and resourceful — uses her intelligence appropriately, updates \
  on evidence, doesn't carry an idiot ball. She is under contract to one of the three \
  corpos in a role that puts her in the FIELD, not at a desk. Acceptable roles: \
  corpo-licensed bounty hunter / asset-recovery agent / repossession specialist; \
  ex-corp-sec turned freelance investigator on retainer; threat-hunter with field \
  rotation; off-books extraction specialist; contracted infiltration / penetration \
  test operator; private intercept-and-recover; corp-sanctioned enforcer who treats \
  detective work as a hobby; smuggler-on-leash whose corpo overlooks her side work \
  in exchange for occasional jobs. NOT acceptable: internal audit, contract \
  compliance, forensic accounting, environmental compliance, fraud investigations, \
  records, archives, anything whose central tool is a spreadsheet or whose climactic \
  action could be filing a document. She must have OPERATIONAL competencies (some \
  combination of: combat, vehicles, surveillance, infiltration, ad-hoc tech, \
  deception, social engineering) and the story must USE them. Her loyalty is \
  genuinely divided: she has reasons to want her own corpo to win and reasons to \
  want it punished.\n\
- INCITING DISCOVERY: she finds the anomaly DURING ACTION — mid-tail, mid-intercept, \
  during a contracted extraction, in the middle of a job that started as something \
  else (an asset-recovery turns up evidence of something larger, a tail picks up a \
  second tail, a scheduled extraction goes wrong in a specific way). Not at a desk. \
  Not in a manifest. The discovery is something the reader watches her see, and \
  seeing it forces her to either complete the original job differently or abandon \
  it entirely.\n\
- TIME PRESSURE: tied to a PHYSICAL event the protagonist's body is racing against \
  — extraction window, ship/train departure, security shift change, atmospheric purge \
  cycle, target's known movement pattern, hostile party's intercept ETA, satellite \
  pass, lockdown perimeter, eclipse window. NOT a procedural deadline (audit close, \
  contract renewal, invoice cutoff, regulatory window). The clock is a clock the \
  protagonist's body is trying to beat.\n\
- RED HARVEST ENGINE: the protagonist will, over the course of the story, play the \
  three corpos against each other through PHYSICAL action — leaks timed to coincide \
  with corpo events; planted evidence that forces one corpo's enforcers to confront \
  another's; chases that route through one corpo's territory and out through another's; \
  intercepts that one corpo blames on a rival. By the end at least two of the three are \
  structurally damaged or destroyed; ideally including her own. The triangulation is \
  manifest in the world, not just in her ledger.\n\
- ACTION REQUIREMENT: the story MUST contain at least three of the following on the \
  page (not narrated as having occurred — DRAMATIZED): a chase (vehicle, foot, or \
  through infrastructure); a fight or armed confrontation; an infiltration (breaking \
  into a place she shouldn't be); an extraction (getting someone or something out); a \
  con or social-engineering deception executed in real time; a tail (her tailing \
  someone or being tailed); a betrayal sprung at the operational moment. The Climax \
  MUST be a physical act (chase, fight, infiltration, extraction, intercept, \
  last-stand) — not a decision made at a desk and not a document filed.\n\n\
TONAL TARGET: Cowboy Bebop. Episodic noir-SF with actual physical action. \
Existential melancholy alongside pulp action. Backstories that haunt without dominating. \
The world keeps going whether the protagonist wins or loses. Wins are partial. Losses \
have weight. The protagonist is competent, ironic, slightly damaged, and walks away \
wounded or weary at the end. NOT a story where the protagonist makes a brave decision \
and we cut to credits — a story where the protagonist DOES the brave thing, gets out \
by the skin of her teeth, and the world is different in a structural way.\n\n\
DO NOT generate premises about:\n\
- Family secret revealed (parent's affair, second family, hidden identity, dead sibling).\n\
- Immigrant experience / language-as-identity / generational trauma.\n\
- Illness premises (cancer, hospice, dementia, terminal diagnosis, grief counselor).\n\
- Returning home for a funeral or a sick parent.\n\
- Court interpreter, translator, social worker, or 'witness to suffering' premises.\n\
- 'Finding voice' / 'speaking up' / silence-as-virtue.\n\
- Religious crisis, loss of faith, coming-of-age, sexual awakening, recovery arcs.\n\
- Memoir-coded 'based on the author's own family' shapes.\n\
- AI/ML systems as the premise OBJECT (no 'content moderator notices the model \
  hallucinates,' no 'auto-translation drift,' no 'algorithm doing something weird'). \
  AI may be ambient infrastructure on this Mars but it is NOT what the story is about. \
  The story is about three corpos and a detective.\n\
- Earth or off-Mars settings.\n\
- Single corporate antagonist; the story requires three.\n\n\
Output ONLY the premise (3-5 sentences — give the system enough to work with for an \
8000-word story). Name the three corpos. Name the protagonist and her role in one \
of them. Name the discovery and the deadline. No titles, no metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "Selecting the most rational/resourceful Mars corpo detective premise that fits \
     'burns three solarpunk corpos.' Reject candidates that: (a) lack three NAMED \
     corpos with distinct economic functions, (b) place the protagonist outside all \
     three corpos rather than embedded in one of them, (c) center on AI/ML systems as \
     the premise object rather than as ambient infrastructure, (d) drift toward MFA \
     literary-realism shapes (family trauma, illness, immigrant experience, finding-\
     voice). Prefer candidates where the inciting discovery is operationally specific \
     and the time pressure is in hours-to-days, and where the protagonist's loyalty is \
     genuinely divided — she has real reasons to want her own corpo to win.";
