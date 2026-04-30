//! Social satire frame. Institution, absurd rule, status games, and a moral
//! pivot where the protagonist either exploits or refuses the system.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::SocialSatire,
    display_name: "Social satire",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::MoralPivot,
    default_target_length: 6500,
    default_registers: &["flat", "academic", "dialogue", "nominal", "parenthetical"],
    antagonist_shape: AntagonistShape::StructuralPredicament,
};

const PREMISE_BODY: &str = "\
This frame produces social / institutional satire. A rule, metric, office, \
market, school, platform, or committee has made a grotesque arrangement seem \
normal. The story follows a protagonist who knows how the system works and is \
tempted to benefit from it. The climax is a moral or strategic pivot: exploit \
the absurd rule, expose it, refuse it, or become its perfect instrument.\n\n\
The premise must contain: the institution; the absurd rule; the protagonist's \
role and incentive; the concrete person or object harmed by the rule; and the \
pivot that will make the satire bite. Avoid generic dystopia and lecture. \
Output ONLY the premise in 3-5 sentences.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the strongest social satire premise. Prefer sharp institutions, \
specific rules, status incentives, comic procedural detail, and a final act \
that reveals the system without explaining the joke.";
