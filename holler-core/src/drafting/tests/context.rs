//! Scene and paragraph context assembly tests.

use tempfile::TempDir;

use crate::drafting::context::{assemble_paragraph_context, assemble_scene_context};
use crate::ledger::Ledger;
use crate::types::{MotifId, SceneId, ThreadId};

use super::fixtures::{
    make_paragraph_plan, make_story_map_single_scene, make_story_map_two_scenes,
    save_paragraph_for_scene,
};

#[tokio::test]
async fn context_first_scene_has_no_bridge() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();

    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    assert!(
        ctx.continuity_bridge.is_none(),
        "first scene should have no bridge"
    );
    assert_eq!(ctx.scene_index, 0);
    assert_eq!(ctx.total_scenes, 1);
}

#[tokio::test]
async fn context_subsequent_scene_gets_bridge() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_two_scenes();

    save_paragraph_for_scene(&ledger, "scene_001", "First paragraph of scene one.").await;
    save_paragraph_for_scene(&ledger, "scene_001", "Second paragraph of scene one.").await;

    let ctx = assemble_scene_context(&map, &SceneId::from("scene_002"), 1, &ledger, 2)
        .await
        .unwrap();

    assert!(
        ctx.continuity_bridge.is_some(),
        "scene 2 should have a bridge"
    );
    let bridge = ctx.continuity_bridge.unwrap();
    assert!(bridge.contains("First paragraph of scene one."));
    assert!(bridge.contains("Second paragraph of scene one."));
}

#[tokio::test]
async fn context_bridge_respects_paragraph_count_limit() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_two_scenes();

    save_paragraph_for_scene(&ledger, "scene_001", "Para one.").await;
    save_paragraph_for_scene(&ledger, "scene_001", "Para two.").await;
    save_paragraph_for_scene(&ledger, "scene_001", "Para three.").await;
    save_paragraph_for_scene(&ledger, "scene_001", "Para four.").await;

    let ctx = assemble_scene_context(&map, &SceneId::from("scene_002"), 1, &ledger, 2)
        .await
        .unwrap();

    let bridge = ctx.continuity_bridge.unwrap();
    assert!(!bridge.contains("Para one."));
    assert!(!bridge.contains("Para two."));
    assert!(bridge.contains("Para three."));
    assert!(bridge.contains("Para four."));
}

#[tokio::test]
async fn context_scene_not_found_errors() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();

    let result =
        assemble_scene_context(&map, &SceneId::from("nonexistent_scene"), 0, &ledger, 2).await;

    assert!(result.is_err(), "should error on missing scene");
    let err_msg = result.err().unwrap().to_string();
    assert!(err_msg.contains("scene not found") || err_msg.contains("nonexistent_scene"));
}

#[tokio::test]
async fn context_collects_active_threads() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();

    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    assert_eq!(ctx.threads.len(), 1);
    assert_eq!(ctx.threads[0].id, ThreadId::from("thread_001"));
}

#[tokio::test]
async fn context_collects_active_motifs() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();

    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    assert_eq!(ctx.motifs.len(), 1);
    assert_eq!(ctx.motifs[0].id, MotifId::from("motif_001"));
}

#[tokio::test]
async fn context_collects_characters_present() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();

    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    assert_eq!(ctx.characters.len(), 2);
    let names: Vec<&str> = ctx.characters.iter().map(|c| c.name.as_str()).collect();
    assert!(names.contains(&"Maren"));
    assert!(names.contains(&"Soren"));
}

#[tokio::test]
async fn context_previous_scene_empty_gives_no_bridge() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_two_scenes();

    let ctx = assemble_scene_context(&map, &SceneId::from("scene_002"), 1, &ledger, 2)
        .await
        .unwrap();

    assert!(ctx.continuity_bridge.is_none());
}

#[tokio::test]
async fn paragraph_context_preserves_plan_and_index() {
    let plan = make_paragraph_plan(2, false);
    let drafted_so_far = vec!["First.".to_string(), "Second.".to_string()];
    let total = 5;

    let ctx = assemble_paragraph_context(&plan, &drafted_so_far, total, Default::default());

    assert_eq!(ctx.paragraph_index, 2);
    assert_eq!(ctx.total_planned, 5);
    assert_eq!(ctx.paragraphs_so_far.len(), 2);
    assert_eq!(ctx.paragraphs_so_far[0], "First.");
}
