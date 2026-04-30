//! Genre frame dispatch. Per-frame prompt content + climax-shape validation.
//! Shared infrastructure (scaffold types, validators, StoryFacts, dedupe,
//! retries) lives outside frames/.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum FrameId {
    BebopRatfic,
    SciFi,
    CosmicHorrorWeird,
    DetectiveProcedural,
    SpeculativeLiterary,
    HeistCaper,
    TimeLoopPuzzle,
    FirstContact,
    FolkHorror,
    EspionageThriller,
    LegalThriller,
    GothicRomance,
    SurvivalAdventure,
    SocialSatire,
}

impl FrameId {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "action_procedural" | "bebop" | "bebop_ratfic" | "ratfic" => Some(FrameId::BebopRatfic),
            "sci_fi" | "scifi" | "hard_sf" | "chiang" | "chiang_hard_sf" => Some(FrameId::SciFi),
            "cosmic" | "cosmic_horror" | "cosmic_horror_weird" | "weird" => {
                Some(FrameId::CosmicHorrorWeird)
            }
            "detective" | "detective_procedural" | "procedural" => {
                Some(FrameId::DetectiveProcedural)
            }
            "speculative" | "speculative_literary" | "literary" => {
                Some(FrameId::SpeculativeLiterary)
            }
            "heist" | "heist_caper" | "caper" => Some(FrameId::HeistCaper),
            "loop" | "time_loop" | "time_loop_puzzle" => Some(FrameId::TimeLoopPuzzle),
            "first_contact" | "contact" => Some(FrameId::FirstContact),
            "folk" | "folk_horror" => Some(FrameId::FolkHorror),
            "espionage" | "espionage_thriller" | "spy" => Some(FrameId::EspionageThriller),
            "legal" | "legal_thriller" | "courtroom" => Some(FrameId::LegalThriller),
            "gothic" | "gothic_romance" | "romantic_gothic" => Some(FrameId::GothicRomance),
            "survival" | "survival_adventure" | "adventure_survival" => {
                Some(FrameId::SurvivalAdventure)
            }
            "satire" | "social_satire" | "institutional_satire" => Some(FrameId::SocialSatire),
            _ => None,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            FrameId::BebopRatfic => "action_procedural",
            FrameId::SciFi => "sci_fi",
            FrameId::CosmicHorrorWeird => "cosmic_horror_weird",
            FrameId::DetectiveProcedural => "detective_procedural",
            FrameId::SpeculativeLiterary => "speculative_literary",
            FrameId::HeistCaper => "heist_caper",
            FrameId::TimeLoopPuzzle => "time_loop_puzzle",
            FrameId::FirstContact => "first_contact",
            FrameId::FolkHorror => "folk_horror",
            FrameId::EspionageThriller => "espionage_thriller",
            FrameId::LegalThriller => "legal_thriller",
            FrameId::GothicRomance => "gothic_romance",
            FrameId::SurvivalAdventure => "survival_adventure",
            FrameId::SocialSatire => "social_satire",
        }
    }
}

impl Default for FrameId {
    fn default() -> Self {
        FrameId::BebopRatfic
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ClimaxMode {
    /// Bebop default — chase, fight, infiltration, extraction.
    /// Validator wants active-voice physical verbs in the climactic paragraph.
    PhysicalAction,
    /// Hard-SF mechanism-as-story shape — the scene where the mechanism
    /// resolves into clarity. Validator wants verbs of convergence
    /// (resolves, fits, completes).
    MechanismConvergence,
    /// Cosmic horror / weird — the scene where the protagonist sees
    /// the unknowable and recognizes its scale or wrongness. Validator
    /// wants verbs of perception + estrangement (saw, understood, the
    /// way the wall was actually a face, the wrongness, the not-quite-
    /// right). Recognition is irreversible; what was seen cannot be
    /// unseen. NOT solved or explained — confronted.
    RecognitionOfUnknown,
    /// Detective procedural — noir / tradecraft grounded. Climax is
    /// confrontation, naming, accusation, or the moment the suspect
    /// breaks (or doesn't). Quieter than Bebop — a room and two people
    /// and a fact one of them now has to handle. Validator wants verbs
    /// of confrontation (named, accused, set down on the table, asked,
    /// closed the door behind them).
    QuieterConfrontation,
    /// Speculative literary — Omelas-shape moral-counterfactual.
    /// Climax is moral pivot: the cost is named,
    /// accepted, refused, or transferred. Validator wants the cost to
    /// be made explicit AND a deliberate response to it (walks away,
    /// signs, accepts, refuses, takes the child, leaves the city, opens
    /// the door, closes the file).
    MoralPivot,
    /// Heist / caper — Ocean's Eleven / Inception / The Italian Job
    /// shape. Climax is the GAMBIT LANDING: the plan executes, a twist
    /// flips the plan, and the protagonist's quick adaptation makes it
    /// work anyway (or makes it fail in a way the audience didn't see
    /// coming). Validator wants the plan-step + the twist + the
    /// adaptive move all on the page in active voice.
    GambitLands,
    /// First contact — encounter with genuinely-OTHER intelligence.
    /// Climax is PARTIAL COMMUNICATION achieved between human and
    /// other intelligence: neither side fully understands the other,
    /// but a specific signal crosses, and the crossing changes what is
    /// possible. Validator wants the signal to be specific,
    /// asymmetric, and irreversible.
    PartialCommunication,
    /// Espionage / tradecraft-procedural. Climax is the HANDLER
    /// REVEAL: the protagonist learns who has been running whom, OR
    /// the counter-intel reversal lands. Validator wants the reveal as
    /// a specific named operational fact (not a vague "you've been
    /// betrayed") and a quiet, devastating response.
    HandlerReveal,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum AntagonistShape {
    /// Three-named-corpos in extractive equilibrium (Bebop / Red Harvest).
    ThreeFactionEquilibrium,
    /// Single antagonist or impersonal force (hard-SF / cosmic horror).
    SingleOpposingForce,
    /// No antagonist in the conventional sense — the antagonist is
    /// the moral situation itself or the structure of the world.
    /// (Speculative literary / Omelas-shape.)
    StructuralPredicament,
}

#[derive(Clone, Debug)]
pub struct FrameConfig {
    pub id: FrameId,
    pub display_name: &'static str,
    /// Per-frame premise system body. Wrapped at runtime by
    /// PREMISE_HEADER + RATFIC_SHARED_DIRECTIVES.
    pub premise_body: &'static str,
    pub premise_selection_context: &'static str,
    pub climax_mode: ClimaxMode,
    pub default_target_length: u32,
    pub default_registers: &'static [&'static str],
    pub antagonist_shape: AntagonistShape,
}

pub fn for_id(id: FrameId) -> &'static FrameConfig {
    match id {
        FrameId::BebopRatfic => &bebop_ratfic::FRAME,
        FrameId::SciFi => &sci_fi::FRAME,
        FrameId::CosmicHorrorWeird => &cosmic_horror_weird::FRAME,
        FrameId::DetectiveProcedural => &detective_procedural::FRAME,
        FrameId::SpeculativeLiterary => &speculative_literary::FRAME,
        FrameId::HeistCaper => &heist_caper::FRAME,
        FrameId::TimeLoopPuzzle => &time_loop_puzzle::FRAME,
        FrameId::FirstContact => &first_contact::FRAME,
        FrameId::FolkHorror => &folk_horror::FRAME,
        FrameId::EspionageThriller => &espionage_thriller::FRAME,
        FrameId::LegalThriller => &legal_thriller::FRAME,
        FrameId::GothicRomance => &gothic_romance::FRAME,
        FrameId::SurvivalAdventure => &survival_adventure::FRAME,
        FrameId::SocialSatire => &social_satire::FRAME,
    }
}

pub mod bebop_ratfic;
pub mod classifier;
pub mod cosmic_horror_weird;
pub mod detective_procedural;
pub mod espionage_thriller;
pub mod first_contact;
pub mod folk_horror;
pub mod gothic_romance;
pub mod heist_caper;
pub mod legal_thriller;
pub mod sci_fi;
pub mod social_satire;
pub mod speculative_literary;
pub mod survival_adventure;
pub mod time_loop_puzzle;
