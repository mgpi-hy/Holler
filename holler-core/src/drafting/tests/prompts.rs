//! Planning and drafting prompt construction tests.

use tempfile::TempDir;

use crate::drafting::context::{assemble_paragraph_context, assemble_scene_context};
use crate::drafting::prompts::{
    build_drafting_prompt, build_drafting_user_message, build_planning_prompt,
    build_planning_user_message,
};
use crate::ledger::Ledger;
use crate::types::SceneId;

use super::fixtures::{
    make_paragraph_plan, make_story_map_single_scene, make_story_map_two_scenes,
    make_story_map_with_scaffold, save_paragraph_for_scene,
};

#[tokio::test]
async fn planning_prompt_includes_story_and_scene_sections() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let prompt = build_planning_prompt(&ctx);

    assert!(prompt.contains("Test Story"), "should include story title");
    assert!(
        prompt.contains("CURRENT SCENE"),
        "should include scene header"
    );
    assert!(
        prompt.contains("JSON array"),
        "should mention JSON output format"
    );
    assert!(
        prompt.contains("is_dialogue"),
        "should list required JSON fields"
    );
    assert!(prompt.contains("Maren"), "should include character names");
}

#[tokio::test]
async fn planning_prompt_includes_threads_and_motifs() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let prompt = build_planning_prompt(&ctx);

    assert!(prompt.contains("thread_001"), "should include thread IDs");
    assert!(prompt.contains("motif_001"), "should include motif IDs");
}

#[tokio::test]
async fn planning_user_message_includes_estimated_paragraphs() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let msg = build_planning_user_message(&ctx);

    assert!(
        msg.contains('4'),
        "should reference estimated paragraph count"
    );
}

#[tokio::test]
async fn drafting_prompt_includes_register_skill_fallback() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let prompt = build_drafting_prompt(&ctx, &ledger, None);

    assert!(
        prompt.contains("sparse") && prompt.contains("REGISTER"),
        "should include register fallback when skill file absent"
    );
    assert!(
        prompt.contains("Write prose fiction"),
        "should include drafting instruction"
    );
}

#[tokio::test]
async fn drafting_user_message_opening_marker_on_first_paragraph() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let plan = make_paragraph_plan(0, false);
    let para_ctx = assemble_paragraph_context(&plan, &[], 4, Default::default());

    let msg = build_drafting_user_message(&ctx, &para_ctx);

    assert!(
        msg.contains("opening of the story"),
        "first paragraph of first scene should get the opening marker"
    );
}

#[tokio::test]
async fn drafting_user_message_includes_paragraphs_so_far() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let plan = make_paragraph_plan(2, false);
    let drafted_so_far = vec![
        "First paragraph text.".to_string(),
        "Second paragraph text.".to_string(),
    ];
    let para_ctx = assemble_paragraph_context(&plan, &drafted_so_far, 4, Default::default());

    let msg = build_drafting_user_message(&ctx, &para_ctx);

    assert!(
        msg.contains("RECENT CONTEXT"),
        "should include drafted paragraphs section with new RECENT CONTEXT label"
    );
    assert!(msg.contains("First paragraph text."));
    assert!(msg.contains("Second paragraph text."));
}

#[tokio::test]
async fn drafting_user_message_includes_continuity_bridge() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_two_scenes();
    save_paragraph_for_scene(&ledger, "scene_001", "The letter lay on the table.").await;
    save_paragraph_for_scene(&ledger, "scene_001", "She did not reach for it.").await;

    let ctx = assemble_scene_context(&map, &SceneId::from("scene_002"), 1, &ledger, 2)
        .await
        .unwrap();

    let plan = make_paragraph_plan(0, false);
    let para_ctx = assemble_paragraph_context(&plan, &[], 3, Default::default());

    let msg = build_drafting_user_message(&ctx, &para_ctx);

    assert!(
        msg.contains("THE READER HAS ALREADY READ"),
        "should include continuity section"
    );
    assert!(msg.contains("The letter lay on the table."));
    assert!(msg.contains("She did not reach for it."));
}

#[tokio::test]
async fn drafting_user_message_includes_active_threads() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let plan = make_paragraph_plan(0, false);
    let para_ctx = assemble_paragraph_context(&plan, &[], 4, Default::default());

    let msg = build_drafting_user_message(&ctx, &para_ctx);

    assert!(
        msg.contains("thread_001") || msg.contains("thread"),
        "should reference active threads"
    );
}

// ---------------------------------------------------------------------------
// Scaffold injection tests
// ---------------------------------------------------------------------------

/// Drafter system prompt must surface all six scaffold fields when the
/// StoryMap has fully populated PlotScaffold, scene Swain fields, and
/// Protagonist/Foil characters.
#[tokio::test]
async fn drafting_prompt_contains_scaffold_substrings_when_scaffold_populated() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_with_scaffold();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let prompt = build_drafting_prompt(&ctx, &ledger, None);

    // Scene Swain fields: injected via append_scene_structure
    assert!(
        prompt.contains("Goal"),
        "drafter prompt should include Goal label from scene scaffold, got:\n{prompt}"
    );
    assert!(
        prompt.contains("Conflict"),
        "drafter prompt should include Conflict label from scene scaffold, got:\n{prompt}"
    );
    assert!(
        prompt.contains("Disaster"),
        "drafter prompt should include Disaster label from scene scaffold, got:\n{prompt}"
    );
    // "Stakes delta" is the label; it's injected from scene.stakes_delta
    assert!(
        prompt.contains("Stakes delta"),
        "drafter prompt should include Stakes delta label from scene scaffold, got:\n{prompt}"
    );

    // Protagonist misbelief: injected via append_character_scaffold
    assert!(
        prompt.contains("misbelief") || prompt.contains("keep hiding forever"),
        "drafter prompt should include protagonist misbelief, got:\n{prompt}"
    );

    // Foil pressure: injected via append_character_scaffold for the Foil character
    assert!(
        prompt.contains("Faces analogous pressure") || prompt.contains("ruinous secret"),
        "drafter prompt should include foil pressure field, got:\n{prompt}"
    );
}

/// Backward compatibility: a StoryMap with no scaffold fields (empty desire,
/// obstacle, stakes; no PlotScaffold; Unassigned scene role) must render the
/// drafter prompt without crashing and must not emit dangling "Goal: " lines.
#[tokio::test]
async fn drafting_prompt_backward_compat_empty_scaffold_no_dangling_lines() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    // Must not panic
    let prompt = build_drafting_prompt(&ctx, &ledger, None);

    // Must not contain dangling goal/conflict/disaster/stakes lines
    assert!(
        !prompt.contains("Goal: \n") && !prompt.contains("Goal:\n"),
        "prompt should not have empty Goal: line, got:\n{prompt}"
    );
    assert!(
        !prompt.contains("Conflict: \n") && !prompt.contains("Conflict:\n"),
        "prompt should not have empty Conflict: line, got:\n{prompt}"
    );
    assert!(
        !prompt.contains("Disaster: \n") && !prompt.contains("Disaster:\n"),
        "prompt should not have empty Disaster: line, got:\n{prompt}"
    );
    assert!(
        !prompt.contains("Stakes delta: \n") && !prompt.contains("Stakes delta:\n"),
        "prompt should not have empty Stakes delta: line, got:\n{prompt}"
    );

    // Story pillars section must not be injected when all fields are empty
    assert!(
        !prompt.contains("STORY PILLARS"),
        "prompt should not contain STORY PILLARS section when metadata fields are empty, got:\n{prompt}"
    );
}
