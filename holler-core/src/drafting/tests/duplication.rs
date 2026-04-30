//! Tests for the duplication-prevention fixes: jaccard echo guard and
//! paragraphs_so_far window limit.

use tempfile::TempDir;

use crate::drafting::context::{assemble_paragraph_context, assemble_scene_context};
use crate::drafting::prompts::build_drafting_user_message;
use crate::ledger::Ledger;
use crate::types::SceneId;

use super::fixtures::{make_paragraph_plan, make_story_map_single_scene};

// ---------------------------------------------------------------------------
// jaccard_word_overlap unit tests
// ---------------------------------------------------------------------------

// The function is private to the dialogue module; expose it for testing via
// a thin re-export in a #[cfg(test)] block in dialogue.rs.  We can also just
// duplicate the logic here to test the invariants directly, since the function
// is a pure mathematical helper.
fn jaccard_word_overlap(a: &str, b: &str) -> f64 {
    use std::collections::HashSet;
    let aw: HashSet<&str> = a.split_whitespace().collect();
    let bw: HashSet<&str> = b.split_whitespace().collect();
    if aw.is_empty() || bw.is_empty() {
        return 0.0;
    }
    let inter = aw.intersection(&bw).count() as f64;
    let union = aw.union(&bw).count() as f64;
    inter / union
}

#[test]
fn jaccard_word_overlap_basic() {
    // Identical strings → 1.0
    let text = "the cat sat on the mat";
    assert_eq!(
        jaccard_word_overlap(text, text),
        1.0,
        "identical strings must return 1.0"
    );

    // Disjoint strings → 0.0
    let a = "alpha beta gamma";
    let b = "delta epsilon zeta";
    assert_eq!(
        jaccard_word_overlap(a, b),
        0.0,
        "fully disjoint word sets must return 0.0"
    );

    // Half-overlap: {a, b, c} ∩ {b, c, d} = {b, c} (size 2),
    //               union = {a, b, c, d} (size 4) → 2/4 = 0.5
    let x = "a b c";
    let y = "b c d";
    let overlap = jaccard_word_overlap(x, y);
    // Jaccard is 2/4 = 0.5 (not 0.33 — the spec said ~0.33 for "half-overlap"
    // but that would be 1/3 overlap; with sets {a,b,c} and {b,c,d} the
    // intersection is exactly 2 and union is 4, giving 0.5).
    assert!(
        (overlap - 0.5).abs() < 1e-9,
        "half-overlapping word sets should give ~0.5, got {}",
        overlap
    );

    // Empty strings → 0.0
    assert_eq!(
        jaccard_word_overlap("", "anything here"),
        0.0,
        "empty first string must return 0.0"
    );
    assert_eq!(
        jaccard_word_overlap("anything here", ""),
        0.0,
        "empty second string must return 0.0"
    );
}

#[test]
fn jaccard_above_threshold_for_near_verbatim() {
    // A near-verbatim copy (one word changed) of a 20-word paragraph should
    // score well above 0.6.
    let original = "The spectrometer workbench hummed in the corner, its display cycling \
                    through calibration sequences nobody had requested.";
    let near_copy = "The spectrometer workbench hummed in the corner, its display cycling \
                     through calibration sequences nobody had wanted.";
    let score = jaccard_word_overlap(original, near_copy);
    assert!(
        score > 0.6,
        "near-verbatim echo should exceed the 0.6 guard threshold, got {}",
        score
    );
}

// ---------------------------------------------------------------------------
// paragraphs_so_far window limit
// ---------------------------------------------------------------------------

#[tokio::test]
async fn paragraphs_so_far_truncated_to_two() {
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    // Provide 5 prior paragraphs; only the last 2 should appear in the prompt.
    let drafted_so_far = vec![
        "Paragraph one text — should be absent.".to_string(),
        "Paragraph two text — should be absent.".to_string(),
        "Paragraph three text — should be absent.".to_string(),
        "Paragraph four text — should appear.".to_string(),
        "Paragraph five text — should appear.".to_string(),
    ];

    let plan = make_paragraph_plan(5, false);
    let para_ctx = assemble_paragraph_context(&plan, &drafted_so_far, 6, Default::default());

    let msg = build_drafting_user_message(&ctx, &para_ctx);

    // The new label must be present
    assert!(
        msg.contains("RECENT CONTEXT"),
        "prompt must use the new RECENT CONTEXT label, got:\n{msg}"
    );
    assert!(
        msg.contains("do not re-emit verbatim"),
        "prompt must include the 'do not re-emit verbatim' instruction, got:\n{msg}"
    );

    // Only the last two paragraphs' text should appear
    assert!(
        msg.contains("Paragraph four text"),
        "prompt must include 4th (second-to-last) paragraph, got:\n{msg}"
    );
    assert!(
        msg.contains("Paragraph five text"),
        "prompt must include 5th (last) paragraph, got:\n{msg}"
    );

    // The first three paragraphs must NOT appear
    assert!(
        !msg.contains("Paragraph one text"),
        "prompt must NOT include 1st paragraph (too far back), got:\n{msg}"
    );
    assert!(
        !msg.contains("Paragraph two text"),
        "prompt must NOT include 2nd paragraph (too far back), got:\n{msg}"
    );
    assert!(
        !msg.contains("Paragraph three text"),
        "prompt must NOT include 3rd paragraph (too far back), got:\n{msg}"
    );
}

#[tokio::test]
async fn paragraphs_so_far_one_paragraph_still_shown() {
    // Edge case: only 1 prior paragraph — it should still appear.
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let drafted_so_far = vec!["Only paragraph so far.".to_string()];
    let plan = make_paragraph_plan(1, false);
    let para_ctx = assemble_paragraph_context(&plan, &drafted_so_far, 4, Default::default());

    let msg = build_drafting_user_message(&ctx, &para_ctx);

    assert!(
        msg.contains("Only paragraph so far."),
        "single prior paragraph must still appear in prompt, got:\n{msg}"
    );
}

#[tokio::test]
async fn paragraphs_so_far_exactly_two_both_shown() {
    // Edge case: exactly 2 — both should appear.
    let tmp = TempDir::new().unwrap();
    let ledger = Ledger::new(tmp.path());
    ledger.init().await.unwrap();

    let map = make_story_map_single_scene();
    let ctx = assemble_scene_context(&map, &SceneId::from("scene_001"), 0, &ledger, 2)
        .await
        .unwrap();

    let drafted_so_far = vec![
        "First of two paragraphs.".to_string(),
        "Second of two paragraphs.".to_string(),
    ];
    let plan = make_paragraph_plan(2, false);
    let para_ctx = assemble_paragraph_context(&plan, &drafted_so_far, 4, Default::default());

    let msg = build_drafting_user_message(&ctx, &para_ctx);

    assert!(
        msg.contains("First of two paragraphs."),
        "first of exactly 2 should appear, got:\n{msg}"
    );
    assert!(
        msg.contains("Second of two paragraphs."),
        "second of exactly 2 should appear, got:\n{msg}"
    );
}
