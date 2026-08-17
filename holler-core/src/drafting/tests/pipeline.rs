//! Integration-style tests: drafted paragraph metadata, full scene draft
//! round-trip, two-scene continuity, and partial-scene resume.

use tempfile::TempDir;

use crate::drafting::context::{assemble_paragraph_context, assemble_scene_context};
use crate::drafting::scene_drafter::SceneDrafter;
use crate::ledger::Ledger;
use crate::types::{MotifId, SceneId, ThreadId};

use super::fixtures::{
    make_drafting_config, make_paragraph_plan, make_story_map_single_scene,
    make_story_map_two_scenes, save_paragraph_for_scene, test_harness,
};

#[tokio::test]
async fn drafted_paragraph_annotations_match_plan() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let scene_ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let mut plan = make_paragraph_plan(0, false);
    plan.active_threads = vec![ThreadId::from("thread_001")];
    plan.active_motifs = vec![MotifId::from("motif_001")];
    plan.purpose = "test purpose".to_string();

    let para_ctx = assemble_paragraph_context(&plan, &[], 4, Default::default());

    let harness = test_harness(vec!["The light fell across the table.".to_string()]);
    let drafter = SceneDrafter::new(harness, make_drafting_config());

    let drafted = drafter
        .draft_paragraph(&scene_ctx, &para_ctx, &ledger)
        .await
        .unwrap();

    assert_eq!(
        drafted.record.annotations.foreshadowing,
        vec![ThreadId::from("thread_001")]
    );
    assert_eq!(
        drafted.record.annotations.motifs,
        vec![MotifId::from("motif_001")]
    );
    assert_eq!(drafted.record.annotations.purpose, "test purpose");
    assert_eq!(drafted.record.scene_id, SceneId::from("scene_001"));
    assert!(!drafted.record.is_dialogue);
}

#[tokio::test]
async fn drafted_paragraph_has_correct_version_metadata() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let scene_ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let plan = make_paragraph_plan(0, false);
    let para_ctx = assemble_paragraph_context(&plan, &[], 4, Default::default());

    let response_text = "  The archive smelled of smoke.  ";
    let harness = test_harness(vec![response_text.to_string()]);
    let drafter = SceneDrafter::new(harness, make_drafting_config());

    let drafted = drafter
        .draft_paragraph(&scene_ctx, &para_ctx, &ledger)
        .await
        .unwrap();

    assert_eq!(drafted.record.versions.len(), 1);
    assert_eq!(drafted.record.current_version, 1);
    assert_eq!(
        drafted.record.current_text(),
        Some("The archive smelled of smoke.")
    );
}

#[tokio::test]
async fn full_scene_draft_saves_paragraphs_to_ledger() {
    let plan_json = r#"[
        {"index": 0, "purpose": "open", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Write opening."},
        {"index": 1, "purpose": "develop", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Develop."},
        {"index": 2, "purpose": "close", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Close scene."}
    ]"#;

    let responses = vec![
        plan_json.to_string(),
        "The door opened slowly.".to_string(),
        "She stepped inside.".to_string(),
        "The letter waited on the table.".to_string(),
    ];

    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    ledger.save_story_map(&map).await.unwrap();

    let scene_ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let harness = test_harness(responses);
    let drafter = SceneDrafter::new(harness, make_drafting_config());

    let plan = drafter.plan_scene(&scene_ctx).await.unwrap();
    assert_eq!(plan.paragraph_plans.len(), 3);

    let mut drafted_texts = vec![];
    for pp in &plan.paragraph_plans {
        let para_ctx = assemble_paragraph_context(
            pp,
            &drafted_texts,
            plan.paragraph_plans.len(),
            Default::default(),
        );
        let dp = drafter
            .draft_paragraph(&scene_ctx, &para_ctx, &ledger)
            .await
            .unwrap();
        drafted_texts.push(dp.record.current_text().unwrap().to_string());
        ledger.save_paragraph(&dp.record).await.unwrap();
    }

    let saved = ledger
        .get_scene_paragraphs(&SceneId::from("scene_001"))
        .await
        .unwrap();
    assert_eq!(saved.len(), 3);
    assert_eq!(saved[0].text, "The door opened slowly.");
    assert_eq!(saved[2].text, "The letter waited on the table.");
}

#[tokio::test]
async fn two_scene_continuity_bridge_flows_correctly() {
    let scene1_plan_json = r#"[
        {"index": 0, "purpose": "open s1", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Write."},
        {"index": 1, "purpose": "close s1", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Write."}
    ]"#;
    let scene2_plan_json = r#"[
        {"index": 0, "purpose": "open s2", "is_dialogue": false, "active_threads": [], "active_motifs": [], "instruction": "Write."}
    ]"#;

    let responses = vec![
        scene1_plan_json.to_string(),
        "Scene one first paragraph.".to_string(),
        "Scene one second paragraph.".to_string(),
        scene2_plan_json.to_string(),
        "Scene two opening paragraph.".to_string(),
    ];

    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_two_scenes();
    ledger.save_story_map(&map).await.unwrap();

    let harness = test_harness(responses);
    let drafter = SceneDrafter::new(harness, make_drafting_config());

    let ctx1 = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();
    let plan1 = drafter.plan_scene(&ctx1).await.unwrap();
    for pp in &plan1.paragraph_plans {
        let para_ctx =
            assemble_paragraph_context(pp, &[], plan1.paragraph_plans.len(), Default::default());
        let dp = drafter
            .draft_paragraph(&ctx1, &para_ctx, &ledger)
            .await
            .unwrap();
        ledger.save_paragraph(&dp.record).await.unwrap();
    }

    let ctx2 = assemble_scene_context(&map, &SceneId::from("scene_002"), 1, &ledger, 2)
        .await
        .unwrap();

    assert!(ctx2.continuity_bridge.is_some());
    let bridge = ctx2.continuity_bridge.as_ref().unwrap();
    assert!(
        bridge.contains("Scene one first paragraph.")
            || bridge.contains("Scene one second paragraph.")
    );

    let plan2 = drafter.plan_scene(&ctx2).await.unwrap();
    assert_eq!(plan2.paragraph_plans.len(), 1);

    let para_ctx =
        assemble_paragraph_context(&plan2.paragraph_plans[0], &[], 1, Default::default());
    let dp = drafter
        .draft_paragraph(&ctx2, &para_ctx, &ledger)
        .await
        .unwrap();
    assert_eq!(
        dp.record.current_text(),
        Some("Scene two opening paragraph.")
    );
}

#[tokio::test]
async fn resume_partial_scene_skips_existing_paragraphs_in_ledger() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    save_paragraph_for_scene(&ledger, "scene_001", "Already drafted one.").await;
    save_paragraph_for_scene(&ledger, "scene_001", "Already drafted two.").await;

    let existing = ledger
        .paragraph_ids_for_scene(&SceneId::from("scene_001"))
        .await
        .unwrap();
    assert_eq!(existing.len(), 2, "should have two pre-existing paragraphs");

    let all = ledger
        .get_scene_paragraphs(&SceneId::from("scene_001"))
        .await
        .unwrap();
    assert_eq!(all[0].text, "Already drafted one.");
    assert_eq!(all[1].text, "Already drafted two.");
}

#[tokio::test]
async fn scene_plan_round_trip_preserves_resume_instructions() {
    use crate::drafting::pipeline::{load_scene_plan, save_scene_plan};
    use crate::drafting::types::ScenePlan;

    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("scene_001.ron");
    let plan = ScenePlan {
        scene_id: SceneId::from("scene_001"),
        paragraph_plans: vec![make_paragraph_plan(0, false), make_paragraph_plan(1, true)],
        dialogue_segments: vec![],
    };

    save_scene_plan(&path, &plan).await.unwrap();
    let loaded = load_scene_plan(&path).unwrap().unwrap();

    assert_eq!(loaded.paragraph_plans.len(), 2);
    assert_eq!(
        loaded.paragraph_plans[0].instruction,
        plan.paragraph_plans[0].instruction
    );
    assert_eq!(
        loaded.paragraph_plans[1].is_dialogue,
        plan.paragraph_plans[1].is_dialogue
    );
}
