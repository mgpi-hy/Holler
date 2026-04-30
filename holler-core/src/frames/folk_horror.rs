//! Folk horror frame. The Wicker Man / Midsommar / The Witch / Robert
//! quiet-horror / folk-horror's Fell. Rural / communal setting; the
//! protagonist arrives as outsider; the climax is RECOGNITION of what
//! the community has always been (or always done). Shares ClimaxMode
//! with cosmic_horror_weird (RecognitionOfUnknown) but the
//! unknowable here is communal/ritual rather than cosmic/inhuman.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::FolkHorror,
    display_name: "Folk horror",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::RecognitionOfUnknown,
    default_target_length: 7000,
    // Folk horror prose runs concrete (the texture of place and ritual),
    // spare (the moments of dread), clausal (the historical layering),
    // dialogue (the local voice).
    default_registers: &["concrete", "spare", "clausal", "dialogue", "rhythmic"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces folk horror in the Wicker Man / Midsommar / The \
Witch / quiet-horror / folk-horror register. A rural / \
communal / agricultural / island / hamlet setting; the protagonist \
arrives as outsider (researcher, inheritor, visitor, new resident, \
journalist); the community has its own logic / ritual / practice that \
the protagonist gradually recognizes. The climax is RECOGNITION of \
what the community has always been or always done — a recognition \
that cannot be undone.\n\n\
The premise must contain ALL of the following:\n\n\
- THE PLACE: a specific rural / island / hamlet / commune / \
  agricultural / fishing-village / monastic / festival setting. The \
  place must have its own LONG MEMORY — older than the protagonist's \
  arrival, with practices that are partly visible and partly hidden. \
  Acceptable: an island parish, a commune that survived the \
  60s and kept going, a hamlet that observes a saint's day no \
  almanac records, a research station whose full-time staff have \
  been there a generation, a homestead inherited from a relative \
  the protagonist barely knew, a religious community on retreat.\n\n\
- THE PROTAGONIST: an OUTSIDER who arrives by reasonable \
  professional or personal cause. Acceptable: anthropologist, \
  inheritor of property, journalist on assignment, contractor, \
  researcher, archivist returning to a family seat, doctor visiting \
  for a season, schoolteacher placed there. Rational, not \
  superstitious, not seeking the supernatural — but observant and \
  professionally trained to notice.\n\n\
- THE PRACTICE: a specific ritual, calendar, custom, or ongoing \
  practice that the community observes. The protagonist will \
  encounter it in fragments first — a phrase, a missed meeting, a \
  date marked with a chalk circle, a song that stops when she enters \
  the room, a pile of stones that wasn't there yesterday. The \
  practice must be NAMABLE — by the climax, she will see it whole.\n\n\
- THE GRADIENT: the practice reveals itself in increments. NOT a \
  jump-scare sequence; a slow accretion of detail that adds up. The \
  community is not malicious in the conventional sense; the \
  practice has its own internal logic that the protagonist comes to \
  see is incompatible with hers (or in some cases, IS hers, and that \
  is the horror).\n\n\
- THE PROTAGONIST'S ROLE IN THE PRACTICE: by the climax, she will \
  understand what the community sees in HER specifically — what she \
  is for, what was always going to happen on the day she arrived. \
  This is folk horror's distinguishing move: the outsider is not an \
  observer; she is the missing element.\n\n\
- THE RECOGNITION: she SEES what the practice is and what her \
  arrival was for. She may escape (Wicker Man inverse) or be \
  incorporated (Midsommar) or remain as something altered. The \
  recognition is irreversible.\n\n\
TONAL TARGET: The Wicker Man (1973), Midsommar, The Witch (Eggers), \
quiet-horror's quiet uncanny, folk-horror (The Loney, \
Devil's Day), Daisy Johnson, Sarah Hall, Catriona Ward (Sundial). \
Slow accretion. Sentences are restrained. The wrongness is in what \
the protagonist NOTICES, not in adjective-stacked dread. The \
community speaks; the texture of local idiom matters.\n\n\
DO NOT generate premises about:\n\
- Modern witchcraft as costume (the practice must have weight, not \
  decoration).\n\
- A village hiding a literal demon to be defeated (folk horror is \
  not exorcism).\n\
- A tourist getting murdered (slasher, not folk horror).\n\
- The protagonist being magically chosen by destiny (she is chosen \
  by the practice's logic, which is mundane and structural).\n\
- AI/ML/contemporary tech as central element (folk horror is \
  resolutely embodied and slow).\n\
- Family secret revealed shapes — even if a family is involved, the \
  story is about the practice, not the secret.\n\n\
AVOID these failure modes:\n\
- The community's practice is generic 'pagan ritual' without \
  specific named features.\n\
- The protagonist solves the practice by deduction (she recognizes \
  it; she does not solve it).\n\
- The horror is jump-scare physical violence rather than recognition.\n\
- The recognition is dodged with euphemism at the climax.\n\
- The community is reduced to villains; folk horror requires the \
  practice to have its own integrity.\n\n\
Output ONLY the premise (3-5 sentences). Name the place and its \
specific feature; name the protagonist and what brings her; name \
the practice's first observable signs; hint at her role in it. No \
titles, no metadata.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the most folk horror premise — Wicker Man / Midsommar / \
quiet-horror / folk-horror register. Reject candidates that: (a) treat the \
practice as costume rather than load-bearing structure; (b) reduce \
the community to villains; (c) make the climax violence rather than \
recognition; (d) make the protagonist solve the practice rather than \
recognize it; (e) drift into modern-witchcraft camp or slasher. \
Prefer premises where the place has long memory, the practice has \
specific named features, the protagonist arrives by reasonable \
professional or personal cause, and the protagonist's specific role \
in the practice can be revealed at the climax.";
