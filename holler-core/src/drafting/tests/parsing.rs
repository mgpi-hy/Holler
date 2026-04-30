//! Scene plan parsing tests (via SceneDrafter.plan_scene with mock responses),
//! and plan index/scene_id invariants.

use tempfile::TempDir;

use crate::drafting::context::assemble_scene_context;
use crate::drafting::scene_drafter::SceneDrafter;
use crate::ledger::Ledger;
use crate::types::{SceneId, ThreadId};

use super::fixtures::{make_drafting_config, make_story_map_single_scene, test_harness};

#[tokio::test]
async fn plan_scene_parses_valid_json_response() {
    let json_response = r#"[
        {"index": 0, "purpose": "open the scene", "is_dialogue": false, "active_threads": ["thread_001"], "active_motifs": ["motif_001"], "instruction": "Write the opening paragraph."},
        {"index": 1, "purpose": "develop tension", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Heighten the tension."},
        {"index": 2, "purpose": "dialogue break", "is_dialogue": true, "active_threads": ["thread_001"], "active_motifs": [], "instruction": "Write the exchange."}
    ]"#;

    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let harness = test_harness(vec![json_response.to_string()]);
    let drafter = SceneDrafter::new(harness, make_drafting_config());

    let plan = drafter.plan_scene(&ctx).await.unwrap();

    assert_eq!(plan.paragraph_plans.len(), 3);
    assert_eq!(plan.paragraph_plans[0].purpose, "open the scene");
    assert!(!plan.paragraph_plans[0].is_dialogue);
    assert!(plan.paragraph_plans[2].is_dialogue);
    assert_eq!(
        plan.paragraph_plans[0].active_threads,
        vec![ThreadId::from("thread_001")]
    );
}

#[tokio::test]
async fn plan_scene_falls_back_on_garbage_response() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let harness = test_harness(vec!["this is not json at all".to_string()]);
    let drafter = SceneDrafter::new(harness, make_drafting_config());

    let plan = drafter.plan_scene(&ctx).await.unwrap();

    assert_eq!(plan.paragraph_plans.len(), 4);
    assert_eq!(plan.scene_id, SceneId::from("scene_001"));
    assert!(plan.paragraph_plans.iter().all(|p| !p.is_dialogue));
}

#[tokio::test]
async fn plan_scene_falls_back_on_empty_json_array() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let harness = test_harness(vec!["[]".to_string()]);
    let drafter = SceneDrafter::new(harness, make_drafting_config());

    let plan = drafter.plan_scene(&ctx).await.unwrap();

    assert!(!plan.paragraph_plans.is_empty());
}

#[tokio::test]
async fn plan_scene_handles_json_wrapped_in_prose() {
    let wrapped = r#"Here is the paragraph plan for the scene:
[{"index": 0, "purpose": "establish mood", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Open with setting."},
 {"index": 1, "purpose": "introduce conflict", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Show the tension."}]
This plan should cover the scene effectively."#;

    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let harness = test_harness(vec![wrapped.to_string()]);
    let drafter = SceneDrafter::new(harness, make_drafting_config());

    let plan = drafter.plan_scene(&ctx).await.unwrap();

    assert_eq!(plan.paragraph_plans.len(), 2);
    assert_eq!(plan.paragraph_plans[0].purpose, "establish mood");
}

#[tokio::test]
async fn plan_indices_are_sequential_zero_based() {
    let plan_json = r#"[
        {"index": 0, "purpose": "a", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "x"},
        {"index": 1, "purpose": "b", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "y"},
        {"index": 2, "purpose": "c", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "z"}
    ]"#;

    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let harness = test_harness(vec![plan_json.to_string()]);
    let drafter = SceneDrafter::new(harness, make_drafting_config());
    let plan = drafter.plan_scene(&ctx).await.unwrap();

    for (i, pp) in plan.paragraph_plans.iter().enumerate() {
        assert_eq!(pp.index, i, "paragraph plan index should match position");
    }
}

#[tokio::test]
async fn plan_scene_id_matches_scene() {
    let plan_json = r#"[{"index": 0, "purpose": "open", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Write."}]"#;

    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let harness = test_harness(vec![plan_json.to_string()]);
    let drafter = SceneDrafter::new(harness, make_drafting_config());
    let plan = drafter.plan_scene(&ctx).await.unwrap();

    assert_eq!(plan.scene_id, SceneId::from("scene_001"));
}
