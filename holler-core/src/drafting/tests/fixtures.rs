//! Shared test fixtures for drafting tests: mock model client, harness
//! builder, and factory helpers for characters, scenes, threads, motifs,
//! story maps, paragraph records, and paragraph plans.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use chrono::Utc;

use crate::harness::{
    CompletionRequest, CompletionResponse, Harness, HollerError, Logger, ModelClient, TokenCount,
};
use crate::ledger::Ledger;
use crate::types::*;

use crate::drafting::types::{DraftingConfig, ParagraphPlan};

pub(super) struct MockModelClient {
    responses: Vec<String>,
    call_count: AtomicUsize,
}

impl MockModelClient {
    pub(super) fn new(responses: Vec<String>) -> Self {
        Self {
            responses,
            call_count: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl ModelClient for MockModelClient {
    async fn complete(
        &self,
        _request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError> {
        let idx = self.call_count.fetch_add(1, Ordering::SeqCst);
        let text = self
            .responses
            .get(idx % self.responses.len())
            .cloned()
            .unwrap_or_else(|| format!("mock response {}", idx));

        Ok(CompletionResponse {
            text,
            token_count: TokenCount {
                input: 100,
                output: 50,
            },
            model: ModelId::from("mock-model"),
            request_id: format!("mock-{}", idx),
            timestamp: Utc::now(),
        })
    }
}

pub(super) fn test_harness(responses: Vec<String>) -> Arc<Harness> {
    let log_path = std::env::temp_dir()
        .join("holler_drafting_tests")
        .join(format!("test_{}.jsonl", uuid::Uuid::new_v4()));
    let _ = std::fs::create_dir_all(log_path.parent().unwrap());

    let client = Arc::new(MockModelClient::new(responses));
    let logger = Logger::new(log_path);
    Arc::new(Harness::new(client, logger, 10))
}

pub(super) fn make_drafting_config() -> DraftingConfig {
    DraftingConfig {
        author_model: ModelId::from("mock-author"),
        dialogue_model: ModelId::from("mock-dialogue"),
        dialogue_candidates: 3,
        max_retries: 2,
        continuity_bridge_paragraphs: 2,
        register_profiles: None,
    }
}

pub(super) fn make_character(id: &str, name: &str) -> Character {
    Character {
        id: CharacterId::from(id),
        name: name.to_string(),
        history: format!("{} has a long history.", name),
        personality: "measured and deliberate".to_string(),
        speech_patterns: "formal, precise".to_string(),
        mentions: vec![],
        avoids: vec![],
        relationships: HashMap::new(),
        ..Default::default()
    }
}

pub(super) fn make_scene(id: &str, register: &str, estimated_paragraphs: u32) -> Scene {
    Scene {
        id: SceneId::from(id),
        summary: format!("The {} scene", id),
        purpose: "Establish the opening tension".to_string(),
        register: register.to_string(),
        characters_present: vec![CharacterId::from("char_001"), CharacterId::from("char_002")],
        foreshadowing_plants: vec![],
        foreshadowing_payoffs: vec![],
        motifs: vec![],
        emotional_target: "dread, anticipation".to_string(),
        precedes: None,
        estimated_paragraphs,
        ..Default::default()
    }
}

pub(super) fn make_thread(id: &str, planted_in: &str) -> Thread {
    Thread {
        id: ThreadId::from(id),
        description: format!("thread {}", id),
        planted_in: SceneId::from(planted_in),
        echoed_in: vec![],
        paid_off_in: None,
    }
}

pub(super) fn make_motif(id: &str, scene_id: &str) -> Motif {
    Motif {
        id: MotifId::from(id),
        description: format!("motif {}", id),
        appearances: vec![SceneId::from(scene_id)],
    }
}

/// Build a Scene with full Swain structure fields and a non-Unassigned role.
pub(super) fn make_scene_with_scaffold(id: &str, register: &str) -> Scene {
    use crate::types::{CausalConnector, SceneRole};
    Scene {
        id: SceneId::from(id),
        summary: format!("The {} confrontation scene", id),
        purpose: "Land the reversal".to_string(),
        register: register.to_string(),
        characters_present: vec![
            CharacterId::from("char_001"),
            CharacterId::from("char_002"),
            CharacterId::from("char_003"),
        ],
        foreshadowing_plants: vec![],
        foreshadowing_payoffs: vec![],
        motifs: vec![],
        emotional_target: "dread, exposure".to_string(),
        precedes: None,
        estimated_paragraphs: 3,
        goal: "Protagonist tries to retrieve the letter before it is read.".to_string(),
        conflict: "The antagonist is already reading it.".to_string(),
        disaster: "The antagonist reveals they have known for months.".to_string(),
        stakes_delta: "The secret is out; antagonist now holds all the power.".to_string(),
        scene_role: SceneRole::Crisis,
        causal_connector: Some(CausalConnector::But),
        reaction: "Protagonist freezes, unable to speak.".to_string(),
        dilemma: "Confess everything now or deny and lose the last chance to be believed."
            .to_string(),
        decision: "Protagonist walks out without speaking.".to_string(),
        ..Default::default()
    }
}

/// Build a Character with full Protagonist scaffold fields.
pub(super) fn make_protagonist(id: &str, name: &str) -> Character {
    use crate::types::CharacterRole;
    Character {
        id: CharacterId::from(id),
        name: name.to_string(),
        history: format!("{} survived by concealment.", name),
        personality: "guarded and precise".to_string(),
        speech_patterns: "clipped sentences, long silences".to_string(),
        mentions: vec![],
        avoids: vec![],
        relationships: HashMap::new(),
        role: CharacterRole::Protagonist,
        desire_surface: "Retrieve the letter before Soren reads it.".to_string(),
        need_buried: "To be known and still loved.".to_string(),
        misbelief: "Because I survived by hiding, I must keep hiding forever.".to_string(),
        ghost: "Her mother left when she told the truth at age eight.".to_string(),
        ..Default::default()
    }
}

/// Build a Character with full Foil scaffold fields.
pub(super) fn make_foil(id: &str, name: &str, foil_of: &str) -> Character {
    use crate::types::CharacterRole;
    Character {
        id: CharacterId::from(id),
        name: name.to_string(),
        history: format!("{} chose honesty at great cost.", name),
        personality: "open and direct".to_string(),
        speech_patterns: "plain declaratives".to_string(),
        mentions: vec![],
        avoids: vec![],
        relationships: HashMap::new(),
        role: CharacterRole::Foil,
        foil_of: Some(foil_of.to_string()),
        foil_pressure: "Also faced a ruinous secret; also had someone to protect.".to_string(),
        foil_divergence: "Chose disclosure; lost the thing they were protecting but kept themselves."
            .to_string(),
        ..Default::default()
    }
}

/// Build a StoryMap with fully populated scaffold (PlotScaffold + scene Swain
/// fields + Protagonist/Foil characters). Used by scaffold injection tests.
pub(super) fn make_story_map_with_scaffold() -> StoryMap {
    use crate::types::{CharacterRole, PlotScaffold, SceneRole, SpineNode};
    let protagonist = make_protagonist("char_001", "Maren");
    let foil = make_foil("char_003", "Lena", "Maren");
    let scene = make_scene_with_scaffold("scene_001", "spare");

    StoryMap {
        metadata: StoryMetadata {
            title: "The Letter".to_string(),
            premise: "A woman discovers a letter she was never meant to read.".to_string(),
            target_length: 5000,
            registers: vec!["spare".to_string()],
            structural_authors: vec!["reflective-domestic".to_string()],
            disposable_ending_count: 0,
            desire: "Maren wants to destroy the letter before Soren reads it.".to_string(),
            obstacle: "The letter has already been read.".to_string(),
            stakes: "Maren's marriage and everything she has built on silence.".to_string(),
            desire_type: DesireType::Acquisition,
        },
        characters: vec![
            protagonist,
            make_character("char_002", "Soren"),
            foil,
        ],
        scenes: vec![scene],
        threads: vec![make_thread("thread_001", "scene_001")],
        motifs: vec![make_motif("motif_001", "scene_001")],
        beats: vec![],
        plot_scaffold: Some(PlotScaffold {
            controlling_idea: "Silence destroys what it was meant to protect.".to_string(),
            forced_choice: "Confess (lose the marriage) vs deny (lose herself).".to_string(),
            antagonist_name: "Soren".to_string(),
            antagonist_incompatibility:
                "Soren needs truth; Maren's survival depends on concealment.".to_string(),
            protagonist_name: "Maren".to_string(),
            protagonist_misbelief: "Because I survived by hiding, I must keep hiding forever."
                .to_string(),
            causal_spine: vec![SpineNode {
                role: SceneRole::Crisis,
                summary: "The letter is read.".to_string(),
                causal_connector_to_next: None,
            }],
            irreversibility_test: "Maren burns the second letter in front of Soren.".to_string(),
        }),
    }
}

pub(super) fn make_story_map_single_scene() -> StoryMap {
    StoryMap {
        metadata: StoryMetadata {
            title: "Test Story".to_string(),
            premise: "A woman discovers a letter she was never meant to read.".to_string(),
            target_length: 5000,
            registers: vec!["sparse".to_string(), "lyrical".to_string()],
            structural_authors: vec!["reflective-domestic".to_string()],
            disposable_ending_count: 0,
            desire: String::new(),
            obstacle: String::new(),
            stakes: String::new(),
            desire_type: DesireType::default(),
        },
        characters: vec![
            make_character("char_001", "Maren"),
            make_character("char_002", "Soren"),
        ],
        scenes: vec![make_scene("scene_001", "sparse", 4)],
        threads: vec![make_thread("thread_001", "scene_001")],
        motifs: vec![make_motif("motif_001", "scene_001")],
        beats: vec![],
        ..Default::default()
    }
}

pub(super) fn make_story_map_two_scenes() -> StoryMap {
    let mut map = make_story_map_single_scene();
    map.scenes.push(make_scene("scene_002", "lyrical", 3));
    map.threads[0].echoed_in.push(SceneId::from("scene_002"));
    map
}

pub(super) async fn save_paragraph_for_scene(
    ledger: &Ledger,
    scene_id: &str,
    text: &str,
) -> ParagraphId {
    let id = ParagraphId::new();
    let record = ParagraphRecord {
        id: id.clone(),
        scene_id: SceneId::from(scene_id),
        register: "sparse".to_string(),
        is_dialogue: false,
        is_disposable: false,
        annotations: Annotations {
            foreshadowing: vec![],
            motifs: vec![],
            purpose: "test paragraph".to_string(),
        },
        versions: vec![Version {
            number: 1,
            text: text.to_string(),
            source: VersionSource::Drafted,
            timestamp: Utc::now(),
        }],
        current_version: 1,
    };
    ledger.save_paragraph(&record).await.unwrap();
    id
}

pub(super) fn make_paragraph_plan(index: usize, is_dialogue: bool) -> ParagraphPlan {
    ParagraphPlan {
        index,
        purpose: format!("paragraph {} purpose", index),
        register: "sparse".to_string(),
        is_dialogue,
        active_threads: vec![ThreadId::from("thread_001")],
        active_motifs: vec![MotifId::from("motif_001")],
        instruction: "Write this paragraph.".to_string(),
        delta: String::new(),
    }
}
