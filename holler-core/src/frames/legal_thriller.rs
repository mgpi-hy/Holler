//! Legal thriller frame. Procedure, record, witness pressure, and a
//! courtroom or deposition climax where a specific fact becomes binding.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::LegalThriller,
    display_name: "Legal thriller",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::QuieterConfrontation,
    default_target_length: 7500,
    default_registers: &["dialogue", "content-heavy", "flat", "cataloguing", "spare"],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces legal thriller / procedural fiction. The story turns on \
records, filings, testimony, discovery, chain of custody, and the pressure of \
making a fact legally binding. The climax is not a fistfight; it is the moment \
a witness, document, admission, or procedural move changes what the court or \
agency must recognize.\n\n\
The premise must contain: a protagonist with a legal or quasi-legal role; a \
case or proceeding with a concrete deadline; a specific document, witness, or \
evidentiary gap; an opposing party with a procedural advantage; and a climax \
where a fact is forced onto the record. Avoid generic conspiracy. Avoid speechy \
justice monologues. Output ONLY the premise in 3-5 sentences.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the strongest legal thriller premise. Prefer concrete procedure, \
specific evidence, deadlines, and quiet confrontations where law turns because \
the record changes. Reject generic courtroom melodrama or vague corruption.";
