use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::{CharacterId, MotifId, SceneId, ThreadId};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DesireType {
    Acquisition, // I want the thing
    Relief,      // I want the pain to stop
    Knowledge,   // I want to understand
    Being,       // I want to exist / be recognized
}

impl Default for DesireType {
    fn default() -> Self {
        DesireType::Acquisition
    }
}

impl DesireType {
    /// Kinetic desires (Acquisition, Relief) drive external action plots
    /// and expect a binary forced-choice climax. Static desires (Knowledge,
    /// Being) drive epistemic/identity plots and expect terminal-recognition
    /// or irreversible-shift climaxes. Plot validators branch on this.
    pub fn is_kinetic(&self) -> bool {
        matches!(self, DesireType::Acquisition | DesireType::Relief)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CharacterRole {
    Protagonist,
    Antagonist,
    ImpactCharacter,
    Relational,
    Ambient,
    /// A character whose parallel situation illuminates the protagonist's
    /// misbelief by diverging from it in a specific, observable way.
    Foil,
}

impl Default for CharacterRole {
    fn default() -> Self {
        CharacterRole::Ambient
    }
}

/// Causal connector between consecutive scenes. Parker/Stone rule: only
/// "but" (reversal) or "therefore" (consequence) is valid. "And then" is
/// rejected. Braided plots use Scene.cross_cuts_to rather than a
/// connector variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CausalConnector {
    Therefore, // the predecessor's disaster produces this scene's goal
    But,       // this scene reverses or complicates the predecessor
}

impl Default for CausalConnector {
    fn default() -> Self {
        CausalConnector::Therefore
    }
}

/// Structural role a scene plays in the story's causal spine.
/// Follows Coyne's Five Commandments (Inciting, Complication, Crisis,
/// Climax, Resolution) with Midpoint added between Complication and
/// Crisis as the flaw-disaster turning point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SceneRole {
    Inciting,
    Complication,
    Midpoint,
    Crisis,
    Climax,
    Resolution,
    /// Connective tissue. Not all scenes are spine nodes.
    Ambient,
    /// Sentinel: no scene_role key was present in the source data.
    /// Downstream validators treat this as "outliner failed to assign a
    /// role" and flag it. Distinct from Ambient (setup/connective scenes
    /// explicitly assigned by the outliner).
    Unassigned,
}

impl Default for SceneRole {
    fn default() -> Self {
        SceneRole::Unassigned
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BeatType {
    // Kinetic beats (acquisition/relief desires)
    CharacterIntroduced,
    DesireEstablished,
    ObstacleEncountered,
    AttemptAndFailure,
    Reversal,
    Escalation,
    Climax,
    Aftermath,
    // Static beats (knowledge/being desires)
    Recognition,
    Deepening,
    Recursion,
    Intensification,
    Dissolution,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BeatLayer {
    Surface,
    Epistemic,
}

impl Default for BeatLayer {
    fn default() -> Self {
        BeatLayer::Surface
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Beat {
    pub beat_type: BeatType,
    pub normalized_position: f32,
    pub description: String,
    #[serde(default)]
    pub layer: BeatLayer,
}

/// Schema version emitted by holler_ml Python modules. Bump whenever the
/// on-disk JSON contract changes in a breaking way. Deserializers warn on
/// mismatch; files without the field default to 0 (legacy).
pub const HOLLER_ML_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeatTemplate {
    #[serde(default)]
    pub schema_version: u32,
    pub source_cluster: String,
    #[serde(default)]
    pub desire_type: DesireType,
    pub beats: Vec<Beat>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PacingTarget {
    pub normalized_position: f32,
    pub sentence_length: f32,
    pub vocabulary_richness: f32,
    pub syntactic_complexity: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PacingProfile {
    #[serde(default)]
    pub schema_version: u32,
    pub source_cluster: String,
    pub targets: Vec<PacingTarget>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StoryMap {
    pub metadata: StoryMetadata,
    pub characters: Vec<Character>,
    pub scenes: Vec<Scene>,
    pub threads: Vec<Thread>,
    pub motifs: Vec<Motif>,
    #[serde(default)]
    pub beats: Vec<Beat>,
    /// Frozen plot scaffold produced by PlotDesign. Optional for
    /// backward compatibility with story maps generated before the
    /// plot-rework pipeline; new runs always populate it.
    #[serde(default)]
    pub plot_scaffold: Option<PlotScaffold>,
}

/// Plot scaffold produced by the PlotDesign sub-stage. Its fields are
/// injected as frozen prefix into every downstream generation call:
/// outline development, scene drafting, revision, and all validators.
/// The scaffold is never regenerated after PlotCheck passes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlotScaffold {
    pub controlling_idea: String,
    /// The binary choice the protagonist must face at the climax.
    /// For kinetic desires: "X (surface desire) vs Y (buried need)".
    /// For static desires: the specific observation that cannot be unseen.
    pub forced_choice: String,
    pub antagonist_name: String,
    pub antagonist_incompatibility: String,
    pub protagonist_name: String,
    pub protagonist_misbelief: String,
    /// Causal spine: one node per SceneRole (Inciting, Complication,
    /// Midpoint, Crisis, Climax, Resolution). Produced by PlotDesign's
    /// causal spine sub-call with Loom fan-out.
    pub causal_spine: Vec<SpineNode>,
    /// One sentence describing what irreversible physical action at the
    /// climax cannot be undone. Captured by PlotDesign; injected into
    /// all downstream generation calls.
    #[serde(default)]
    pub irreversibility_test: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpineNode {
    pub role: SceneRole,
    pub summary: String,
    #[serde(default)]
    pub causal_connector_to_next: Option<CausalConnector>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StoryMetadata {
    pub title: String,
    pub premise: String,
    pub target_length: u32,
    pub registers: Vec<String>,
    pub structural_authors: Vec<String>,
    pub disposable_ending_count: u32,
    #[serde(default)]
    pub desire: String,
    #[serde(default)]
    pub obstacle: String,
    #[serde(default)]
    pub stakes: String,
    #[serde(default)]
    pub desire_type: DesireType,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Character {
    pub id: CharacterId,
    pub name: String,
    pub history: String,
    pub personality: String,
    pub speech_patterns: String,
    pub mentions: Vec<String>,
    pub avoids: Vec<String>,
    pub relationships: HashMap<CharacterId, String>,

    // --- Plot-rework fields (all default for backward compatibility) ---
    /// Structural role this character plays in the plot. Protagonist and
    /// Antagonist are load-bearing; the rest are informational.
    #[serde(default)]
    pub role: CharacterRole,
    /// What the character thinks they want. Required for Protagonist and
    /// Antagonist; empty for others.
    #[serde(default)]
    pub desire_surface: String,
    /// How the character intends to get what they want. Required for
    /// Antagonist. Concrete plan, not a vibe.
    #[serde(default)]
    pub plan: String,
    /// The lie the character believes about themselves (character-arc /
    /// Dan Harmon). Format: "Because X happened, the world is Y,
    /// therefore I must Z." Required for Protagonist.
    #[serde(default)]
    pub misbelief: String,
    /// What the character actually needs to resolve their arc (Truby).
    /// Structurally opposed to desire_surface. Required for Protagonist.
    #[serde(default)]
    pub need_buried: String,
    /// Past wound driving the misbelief (Truby's "ghost"). Optional.
    #[serde(default)]
    pub ghost: String,
    /// Specific moment the antagonist's plan collides with the
    /// protagonist's goal. Required for Antagonist.
    #[serde(default)]
    pub collision: String,
    /// One-sentence statement of why antagonist's desire and
    /// protagonist's desire cannot both be satisfied. Required for
    /// Antagonist. Truby's incompatibility test.
    #[serde(default)]
    pub incompatibility: String,

    // --- Foil-specific fields (all default; meaningful only when role == Foil) ---
    /// Name of the character this foil contrasts with (usually the
    /// protagonist). None for non-Foil characters.
    #[serde(default)]
    pub foil_of: Option<String>,
    /// The analogous pressure this foil faces — same kind as the
    /// protagonist's, different specific instance.
    #[serde(default)]
    pub foil_pressure: String,
    /// How this character's response diverges from the protagonist's,
    /// illuminating the protagonist's misbelief by contrast.
    #[serde(default)]
    pub foil_divergence: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub id: SceneId,
    pub summary: String,
    pub purpose: String,
    pub register: String,
    pub characters_present: Vec<CharacterId>,
    pub foreshadowing_plants: Vec<ThreadId>,
    pub foreshadowing_payoffs: Vec<ThreadId>,
    pub motifs: Vec<MotifId>,
    pub emotional_target: String,
    pub precedes: Option<SceneId>,
    pub estimated_paragraphs: u32,

    // --- Plot-rework fields (all default for backward compatibility) ---
    /// Swain scene: what the POV character is trying to do.
    #[serde(default)]
    pub goal: String,
    /// Swain scene: what opposes the goal.
    #[serde(default)]
    pub conflict: String,
    /// Swain scene: what goes worse-than-expected. Not a failure
    /// (expected bad outcome) but a complication the character did not
    /// see coming.
    #[serde(default)]
    pub disaster: String,
    /// Causal relationship to the next scene. Parker rule: Therefore or
    /// But only. And-then chains are rejected by PlotCheck.
    #[serde(default)]
    pub causal_connector: Option<CausalConnector>,
    /// Structural role in the causal spine.
    #[serde(default)]
    pub scene_role: SceneRole,
    /// Swain sequel (optional): emotional reaction to the disaster.
    #[serde(default)]
    pub reaction: String,
    /// Swain sequel (optional): forced choice between bad options.
    #[serde(default)]
    pub dilemma: String,
    /// Swain sequel (optional): what the character commits to next. When
    /// present, this must logically produce the next scene's goal.
    #[serde(default)]
    pub decision: String,
    /// For braided/cross-cutting plots: scene in a parallel thread this
    /// scene cross-cuts to. Orthogonal to causal_connector.
    #[serde(default)]
    pub cross_cuts_to: Option<SceneId>,
    /// One sentence: what got worse by the end of this scene, externally
    /// observable. Empty string when not yet assigned.
    #[serde(default)]
    pub stakes_delta: String,
    /// Specific outcomes the scene must accomplish by its end.
    /// Mandatory for scene_role::Ambient setup/ally-introduction scenes
    /// where the danger is "introduces something without using it."
    /// Empty vec is permissive (no required outcomes — drafter improvises).
    #[serde(default)]
    pub required_outcomes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Thread {
    pub id: ThreadId,
    pub description: String,
    pub planted_in: SceneId,
    pub echoed_in: Vec<SceneId>,
    pub paid_off_in: Option<SceneId>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Motif {
    pub id: MotifId,
    pub description: String,
    pub appearances: Vec<SceneId>,
}

/// A single established story fact.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum FactValue {
    /// A numeric value with units (e.g., "42:01" timer, "-38.4 ppm").
    Number { value: String, units: String },
    /// A date or date-range (free-form ISO-ish string).
    Date(String),
    /// A named entity (character, organization, place).
    Name(String),
    /// A count or tally (e.g., "filings_today: 42").
    Count(u32),
}

impl std::fmt::Display for FactValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FactValue::Number { value, units } => {
                if units.is_empty() {
                    write!(f, "{}", value)
                } else {
                    write!(f, "{} {}", value, units)
                }
            }
            FactValue::Date(s) => write!(f, "{}", s),
            FactValue::Name(s) => write!(f, "{}", s),
            FactValue::Count(n) => write!(f, "{}", n),
        }
    }
}

/// Established story facts to be maintained across paragraphs.
/// Drafter consults before generating a paragraph; updates after.
/// Persisted alongside StoryMap to survive resume.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StoryFacts {
    pub facts: HashMap<String, FactValue>,
    pub motif_uses: HashMap<String, u32>,
}

impl StoryFacts {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a fact; existing key with different value is RETURNED in Err so
    /// caller can flag a contradiction for the editor to surface.
    pub fn record(&mut self, key: &str, value: FactValue) -> Result<(), FactValue> {
        if let Some(existing) = self.facts.get(key) {
            if existing != &value {
                return Err(existing.clone());
            }
        }
        self.facts.insert(key.to_string(), value);
        Ok(())
    }

    /// Increment a motif usage counter and return the new count.
    pub fn use_motif(&mut self, motif: &str) -> u32 {
        let count = self.motif_uses.entry(motif.to_string()).or_insert(0);
        *count += 1;
        *count
    }

    pub fn get(&self, key: &str) -> Option<&FactValue> {
        self.facts.get(key)
    }

    pub fn motif_count(&self, motif: &str) -> u32 {
        *self.motif_uses.get(motif).unwrap_or(&0)
    }
}
