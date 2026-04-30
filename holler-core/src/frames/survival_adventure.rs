//! Survival adventure frame. Competence under environmental pressure,
//! scarce resources, and a physical climax where a practiced skill matters.

use super::{AntagonistShape, ClimaxMode, FrameConfig, FrameId};

pub static FRAME: FrameConfig = FrameConfig {
    id: FrameId::SurvivalAdventure,
    display_name: "Survival adventure",
    premise_body: PREMISE_BODY,
    premise_selection_context: PREMISE_SELECTION_CONTEXT,
    climax_mode: ClimaxMode::PhysicalAction,
    default_target_length: 7000,
    default_registers: &[
        "concrete",
        "spare",
        "cataloguing",
        "monosyllabic-functional",
        "dialogue",
    ],
    antagonist_shape: AntagonistShape::SingleOpposingForce,
};

const PREMISE_BODY: &str = "\
This frame produces survival adventure: a competent protagonist under specific \
environmental pressure, working with limited resources, imperfect maps, failing \
equipment, and time. The climax is a physical survival act where a previously \
established skill, tool, or environmental fact matters.\n\n\
The premise must contain: a precise landscape or vessel; the environmental \
threat; the resource constraint; a companion, rival, or obligation that makes \
simple escape impossible; and the skill that can plausibly matter at the \
climax. Avoid generic disaster spectacle. Output ONLY the premise in 3-5 \
sentences.";

const PREMISE_SELECTION_CONTEXT: &str = "\
Selecting the strongest survival adventure premise. Prefer concrete terrain, \
tools, scarcity, weather, bodily constraint, and a climax solved by competence \
rather than luck.";
