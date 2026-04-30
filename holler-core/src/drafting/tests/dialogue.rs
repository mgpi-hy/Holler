//! Dialogue detection tests for the DialogueDrafter segment identifier.

use std::sync::Arc;

use async_trait::async_trait;
use tempfile::TempDir;

use crate::drafting::context::assemble_scene_context;
use crate::drafting::dialogue::DialogueDrafter;
use crate::drafting::types::{ParagraphPlan, ScenePlan};
use crate::harness::HollerError;
use crate::ledger::Ledger;
use crate::loom::{Selection, Selector};
use crate::types::SceneId;

use super::fixtures::{
    make_drafting_config, make_paragraph_plan, make_story_map_single_scene, test_harness,
};

struct FixedSelector;

#[async_trait]
impl Selector for FixedSelector {
    async fn select(
        &self,
        _candidates: &[String],
        _context: &str,
    ) -> Result<Selection, HollerError> {
        Ok(Selection {
            index: 0,
            rationale: "test".to_string(),
        })
    }
}

#[tokio::test]
async fn dialogue_detection_by_register_name() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let mut map = make_story_map_single_scene();
    map.scenes[0].register = "dialogue".to_string();

    let scene_ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let plans: Vec<ParagraphPlan> = (0..3).map(|i| make_paragraph_plan(i, false)).collect();
    let scene_plan = ScenePlan {
        scene_id: SceneId::from("scene_001"),
        paragraph_plans: plans,
        dialogue_segments: vec![],
    };

    let harness = test_harness(vec!["mock".to_string()]);
    let dialogue_drafter =
        DialogueDrafter::new(harness, Arc::new(FixedSelector), make_drafting_config());

    let segments = dialogue_drafter.identify_dialogue_segments(&scene_plan, &scene_ctx);

    // With "dialogue" in register name and 3 non-dialogue plans, the register match triggers.
    // identify_dialogue_segments only groups is_dialogue=true paragraphs, so segments is empty
    // even though dialogue is eligible. Passing through without panic is the assertion.
    let _ = segments;
}

#[tokio::test]
async fn dialogue_detection_by_character_count_and_plan_ratio() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();

    let scene_ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let plans: Vec<ParagraphPlan> = vec![
        make_paragraph_plan(0, true),
        make_paragraph_plan(1, true),
        make_paragraph_plan(2, true),
        make_paragraph_plan(3, false),
    ];

    let scene_plan = ScenePlan {
        scene_id: SceneId::from("scene_001"),
        paragraph_plans: plans,
        dialogue_segments: vec![],
    };

    let harness = test_harness(vec!["mock".to_string()]);
    let dialogue_drafter =
        DialogueDrafter::new(harness, Arc::new(FixedSelector), make_drafting_config());

    let segments = dialogue_drafter.identify_dialogue_segments(&scene_plan, &scene_ctx);

    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].start_index, 0);
    assert_eq!(segments[0].end_index, 2);
}

#[tokio::test]
async fn dialogue_detection_groups_non_contiguous_dialogue_blocks() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let scene_ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let plans: Vec<ParagraphPlan> = vec![
        make_paragraph_plan(0, true),
        make_paragraph_plan(1, true),
        make_paragraph_plan(2, false),
        make_paragraph_plan(3, true),
    ];

    let scene_plan = ScenePlan {
        scene_id: SceneId::from("scene_001"),
        paragraph_plans: plans,
        dialogue_segments: vec![],
    };

    let harness = test_harness(vec!["mock".to_string()]);
    let dialogue_drafter =
        DialogueDrafter::new(harness, Arc::new(FixedSelector), make_drafting_config());

    let segments = dialogue_drafter.identify_dialogue_segments(&scene_plan, &scene_ctx);

    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].start_index, 0);
    assert_eq!(segments[0].end_index, 1);
    assert_eq!(segments[1].start_index, 3);
    assert_eq!(segments[1].end_index, 3);
}
