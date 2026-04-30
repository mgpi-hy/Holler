//! Espionage thriller frame. tradecraft-procedural at his Smiley-best / Charles
//! espionage-procedural / espionage-comic's Slow Horses. The protagonist operates in
//! intelligence work; the climax is the HANDLER REVEAL — who has
//! been running whom — delivered as operational fact and met with a
//! quiet, devastating response.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::EspionageThriller,
    display_name: "Espionage thriller (tradecraft-procedural register)",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::HandlerReveal,
    default_target_length: 8500,
    // Espionage prose runs dialogue (the briefings, the interrogations),
    // clausal (the long-game institutional reflection), spare (the act),
    // concrete (the tradecraft), rhythmic (the pacing of an operation).
    default_registers: &["dialogue", "clausal", "spare", "concrete", "rhythmic"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces espionage / spy thrillers in the tradecraft-procedural (Smiley- \
trilogy era) / Charles espionage-procedural / espionage-comic's Slow Horses register. \
The protagonist operates in intelligence work — case officer, \
analyst, asset, dead-letter-box runner, defector, retired-and-pulled- \
back. The climax is the HANDLER REVEAL: who has been running whom, \
delivered as a SPECIFIC operational fact (the agency, the operation, \
the date) and met with a quiet, devastating response.\n\n\
The premise must contain ALL of the following:\n\n\
- THE OPERATION: a specific intelligence operation the protagonist \
  is part of. Acceptable: a defector handling, a counter-intel \
  investigation, a long-running asset relationship, a mole hunt, a \
  signals-intercept program, a deep-cover insertion, a brush-pass \
  network, a debriefing of someone who came in from the cold. The \
  operation must be characterizable in 1-2 sentences (target, \
  method, expected outcome).\n\n\
- THE PROTAGONIST: a person inside the operation. Case officer, \
  analyst, asset, runner, defector, mole hunter, scratched-and-old, \
  freshly-recruited. Smart, professional, world-weary in the right \
  amount. Her tradecraft is on the page — what she watches for, how \
  she meets a contact, what tells her something is off.\n\n\
- THE INSTITUTIONAL FRAME: a specific service or services. CIA, KGB, \
  MI6, Mossad, BND, ASIS, Stasi residual, a private-sector intel \
  contractor, a friendly-or-unfriendly liaison service. The premise \
  should establish at least two services in some relation to each \
  other — friend, hostile, in-between.\n\n\
- THE ANOMALY: a specific operational discrepancy that the \
  protagonist notices. A meeting that didn't happen the way her \
  asset says. A document that crossed a desk it shouldn't have. A \
  defector whose biography keeps adjusting. A code phrase that \
  appears in two unconnected operations. The anomaly is the \
  operational seed for the reveal.\n\n\
- THE LONG GAME (latent in the premise): the operation she's been \
  inside has a structure she hasn't seen. Someone — her own service, \
  the opposition, a third party — has been running a longer game in \
  which she is a piece. By the climax, she'll learn the shape of \
  it.\n\n\
- THE REVEAL: who has been running whom, in operational-specific \
  terms. Name the handler, the agency, the operation, the date. NOT \
  'you've been used' — the specific fact: 'It was Karpov in Berlin, \
  1971, your file was the control.' The reveal makes prior scenes \
  legible in a new way.\n\n\
- THE RESPONSE: quiet, devastating. The protagonist sets the cup \
  down. Closes the file. Walks out of the room. Withholds the \
  signature. Does not break. Does not chase. The internal cost is \
  rendered in small physical detail.\n\n\
TONAL TARGET: John le Carré (the Smiley novels — Tinker Tailor, The \
Honourable Schoolboy, Smiley's People, A Perfect Spy), Charles \
espionage-procedural (the Tears of Autumn, the Paul Christopher novels), Mick \
Herron (Slow Horses), Olen Steinhauer, Lauren Wilkinson (American \
Spy), the early Alan Furst. Patient, procedurally precise, \
psychologically attentive. NOT Bond-style action. NOT Bourne. \
Tradecraft and weight.\n\n\
DO NOT generate premises about:\n\
- A globe-trotting action hero with gadgets.\n\
- A protagonist who saves the world by punching out the bad guy.\n\
- A sex-and-violence Bond-style romp.\n\
- A near-future cyber-espionage thriller (drifts into Bebop ratfic \
  with a thriller veneer).\n\
- A shadowy government conspiracy that goes 'all the way to the \
  top' (too thriller; espionage is institutional and mid-level).\n\
- A mole hunt with a clean reveal where the mole confesses (the \
  reveal must come from the protagonist's deduction or from a \
  document, not a confession).\n\n\
AVOID these failure modes:\n\
- The reveal is generic ('you've been betrayed').\n\
- The protagonist's response is action-shaped (chase, fight, \
  gunshot).\n\
- Tradecraft is decoration; the operation isn't actually \
  characterized.\n\
- The institutional frame is one-service-against-evil rather than \
  the morally textured field espionage actually is.\n\
- The story ends with the reveal and skips the response (the \
  response IS the climax's second beat).\n\n\
Output ONLY the premise (3-5 sentences). Name the operation; name \
the protagonist and her tradecraft role; name the institutional \
frame; name the anomaly; hint at the long game. No titles, no \
metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most espionage thriller premise — tradecraft-procedural (Smiley-era) \
/ espionage-procedural / Herron register. Reject candidates that: (a) center on \
action set-pieces (chase, fight, gunfight); (b) reduce intelligence \
work to gadget-driven globe-trotting; (c) deliver the reveal as \
generic 'you've been used'; (d) frame as conspiracy-at-the-top \
thriller; (e) drift into cyber-espionage / Bebop. Prefer premises \
with a specific characterizable operation, a tradecraft-grounded \
protagonist, named institutional frame with at least two services, \
a specific operational anomaly, and a latent long-game structure \
the climax can reveal in operational-specific terms.";
