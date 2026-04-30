//! Gothic romance frame. Intimacy, inheritance, enclosure, withheld history,
//! and a revelation that changes the emotional terms of the house.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::GothicRomance,
    display_name: "Gothic romance",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::RecognitionOfUnknown,
    default_target_length: 7000,
    default_registers: &[
        "clausal",
        "dialogue",
        "spare",
        "lexically-rich",
        "parenthetical",
    ],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces gothic romance: an enclosed place, a charged attachment, \
inheritance or debt, a withheld history, and an atmosphere where desire and \
danger share the same architecture. The climax is revelation: the protagonist \
understands what the house, family, lover, or institution has been concealing, \
and the intimacy can no longer remain innocent.\n\n\
The premise must contain: a protagonist entering or returning to an enclosed \
estate/institution/household; a person or bond that exerts emotional pressure; \
a specific prohibition or locked history; a material symbol of the secret; and \
a revelation that forces a choice. Avoid pure monster stories and generic \
romance beats. Output ONLY the premise in 3-5 sentences.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the strongest gothic romance premise. Prefer enclosure, emotional \
ambivalence, inheritance/debt, material secrets, and a revelation that changes \
the protagonist's relation to desire and danger.";
