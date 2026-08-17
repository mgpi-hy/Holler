//! Ending-specific reviewer. One Sonnet call in parallel with the
//! human-style test readers, with a prompt scoped to the final passage.
//!
//! Motivation: the general test reader asks "is this a story." It will
//! pass a story that ends on fade-out — a cursor blinking, a phone
//! going face-down, procedure resuming. Those are valid closures but
//! only when in tension with what the story required. When a story
//! that demanded a choice instead resumes its routine, the general
//! reader often misses it. This reviewer asks a narrower question.

use std::sync::Arc;

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::ledger::Ledger;
use crate::types::{Issue, IssueId, ModelId, ReaderFeedback, Severity};

/// Approximate tail size (as a fraction of total story length) the
/// ending reviewer focuses on. The reviewer reads the whole story but
/// is instructed to evaluate this trailing slice specifically.
const ENDING_FRACTION: f32 = 0.15;

/// Run the ending reviewer. Reads the full story, scopes its critique
/// to the final ~15% of paragraphs, returns ReaderFeedback.
pub async fn run_ending_review(
    ledger: &Ledger,
    harness: Arc<Harness>,
    model: &ModelId,
) -> Result<ReaderFeedback, HollerError> {
    let story_text = ledger.export_plain_text().await?;
    if story_text.is_empty() {
        return Err(HollerError::Pipeline(
            "no story text for ending review".to_string(),
        ));
    }

    let paragraph_ids = ledger.paragraph_ids_in_order().await?;
    let total = paragraph_ids.len();
    if total == 0 {
        return Err(HollerError::Pipeline(
            "no paragraphs for ending review".to_string(),
        ));
    }

    // Compute the trailing slice: last ENDING_FRACTION of paragraphs,
    // minimum 3 paragraphs, maximum 20.
    let tail_n = ((total as f32 * ENDING_FRACTION).ceil() as usize)
        .clamp(3, 20)
        .min(total);
    let tail_start = total - tail_n;
    let tail_ids: Vec<crate::types::ParagraphId> = paragraph_ids[tail_start..].to_vec();

    let system_prompt = build_ending_reviewer_prompt(tail_start, total);

    let request = CompletionRequest {
        model: model.clone(),
        system_prompt: Some(system_prompt),
        messages: vec![Message {
            role: Role::User,
            content: story_text,
        }],
        temperature: 0.3,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        max_tokens: 2048,
        lora_adapter: None,
        effort: Some("high".into()),
    };

    let call_context = CallContext {
        stage: "TestReader".to_string(),
        module: "ending_reviewer".to_string(),
    };

    let response = harness.complete(&request, &call_context).await?;

    parse_ending_feedback(&response.text, &tail_ids)
}

fn build_ending_reviewer_prompt(tail_start: usize, total: usize) -> String {
    format!(
        "You are an ending-quality reviewer for literary fiction. You have been \
         given the full manuscript. Read it. Then evaluate ONLY the ending — \
         paragraphs {} through {} (the final {} paragraphs of the story).\n\n\
         THE QUESTION YOU ARE ANSWERING:\n\
         Does the final passage refuse something the rest of the story required?\n\n\
         A strong literary ending rests on a gesture that is in tension with what \
         the story spent its length building toward. A character trained the whole \
         piece to keep something invisible finally has to be seen. A woman whose \
         procedure held for nine years has to break it. A hand on a key that \
         chooses not to turn. The ending earns its place by refusing something the \
         story would have otherwise demanded.\n\n\
         A weak ending, by contrast, RESUMES the procedure. The protagonist returns \
         to work. Another case loads. A cursor blinks. The steno case sits by the \
         door. These gestures can be strong, but only when in tension with what the \
         story built. If the story could have ended at any similar routine beat \
         without loss, the ending has faded out rather than closed.\n\n\
         CRITERIA:\n\
         1. Does the final gesture put load on a choice or a refusal?\n\
         2. Does the ending foreground a specific object, detail, or sentence that \
            the earlier story has weighted?\n\
         3. If you deleted the final paragraph, would the story be meaningfully \
            incomplete, or would it feel about the same?\n\
         4. Is there a fade-out tic (cursor blinking, phone going face-down, \
            refrigerator humming, routine resuming) that is standing in for a \
            decision the story needed to make?\n\
         5. CODA CHECK: If the final paragraph is dialogue or narration that \
            re-states what the prior paragraph(s) already dramatized, flag it \
            as a [major] explanatory coda. Test: if you cut the final paragraph, \
            does the story end at a more decisive point? If yes, the coda is \
            gloss. The scaffold's Climax IS the resolution — anything after the \
            climactic physical action that explains the choice rather than showing \
            its consequence is gloss. Specifically flag: (a) a character speaking \
            aloud what the prior paragraph's physical action already communicated; \
            (b) narration that re-names the protagonist's decision after the \
            decision was shown as a gesture; (c) any paragraph whose removal \
            would make the story end more cleanly on the climactic action.\n\n\
         You MUST flag at least one issue with paragraph_indices pointing into \
         the ending slice, unless the ending genuinely does the work in (1) and (2). \
         A review with no criticism of a weak ending is a failed review. If the \
         ending is strong, note what makes it strong in `strengths` and flag \
         a minor observation about any residual weakness.\n\n\
         DO NOT flag the ending for being quiet or understated. Quiet endings can \
         carry enormous load. Flag endings that are quiet AND without tension — \
         fade-outs masquerading as restraint.\n\n\
         Respond with ONLY a JSON object (paragraph_indices are 0-based over \
         the FULL story, not the ending slice):\n\
         {{\n\
           \"overall_rating\": <1-10>,\n\
           \"structural_issues\": [{{\n\
             \"severity\": \"minor|major|critical\",\n\
             \"paragraph_indices\": [<0-based>],\n\
             \"description\": \"...\"\n\
           }}],\n\
           \"prose_issues\": [],\n\
           \"strengths\": [\"what the ending does well (if anything)\"],\n\
           \"diagnostics\": \"Which gesture carries the ending? What, if anything, is it in tension with? If the answer is 'nothing,' say so.\"\n\
         }}",
        tail_start,
        total - 1,
        total - tail_start
    )
}

fn parse_ending_feedback(
    text: &str,
    _ending_paragraph_ids: &[crate::types::ParagraphId],
) -> Result<ReaderFeedback, HollerError> {
    let json_text = extract_json_object(text).unwrap_or(text);
    let value: serde_json::Value = serde_json::from_str(json_text).map_err(|e| {
        HollerError::Pipeline(format!("could not parse ending reviewer feedback: {}", e))
    })?;

    let overall_rating = value
        .get("overall_rating")
        .and_then(|v| v.as_u64())
        .unwrap_or(5) as u8;

    // Ending reviewer reports paragraph indices in 0-based story-order,
    // same as test reader, so we can reuse its parse logic by loading
    // the same paragraph_ids slice the editor pipeline already has.
    // For now, return the raw description and let the aggregator handle
    // deduplication; issues without paragraph_indices still land.
    let structural_issues = parse_issues(
        value.get("structural_issues").and_then(|v| v.as_array()),
        _ending_paragraph_ids,
    );

    let strengths = value
        .get("strengths")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    let emotional_response = value
        .get("diagnostics")
        .or_else(|| value.get("emotional_response"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Ok(ReaderFeedback {
        reader_id: "ending_reviewer".to_string(),
        overall_rating,
        structural_issues,
        prose_issues: Vec::new(),
        strengths,
        emotional_response,
    })
}

/// Returns true if the ending reviewer prompt contains the CODA CHECK
/// instruction. Used in tests to guard against accidental removal.
#[cfg(test)]
fn prompt_has_coda_check(prompt: &str) -> bool {
    prompt.contains("CODA CHECK")
}

fn parse_issues(
    arr: Option<&Vec<serde_json::Value>>,
    ending_paragraph_ids: &[crate::types::ParagraphId],
) -> Vec<Issue> {
    let Some(arr) = arr else {
        return Vec::new();
    };

    arr.iter()
        .filter_map(|item| {
            let description = item
                .get("description")
                .and_then(|v| v.as_str())?
                .to_string();

            let severity = match item
                .get("severity")
                .and_then(|v| v.as_str())
                .unwrap_or("major")
            {
                "critical" => Severity::Critical,
                "minor" => Severity::Minor,
                _ => Severity::Major,
            };

            // Paragraph indices from the reviewer are 0-based story-order
            // indices, not ending-slice indices. But we don't have the
            // full paragraph list here; as a fallback, if indices are
            // supplied, we attach them to the end of the story. The
            // ending-slice IDs are the best-effort target.
            let paragraphs: Vec<crate::types::ParagraphId> = item
                .get("paragraph_indices")
                .and_then(|v| v.as_array())
                .map(|_| ending_paragraph_ids.to_vec())
                .unwrap_or_else(|| ending_paragraph_ids.to_vec());

            Some(Issue {
                id: IssueId::new(),
                paragraphs,
                severity,
                description: format!("[ending] {}", description),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ParagraphId;

    // -----------------------------------------------------------------------
    // Prompt content guard
    // -----------------------------------------------------------------------

    #[test]
    fn ending_reviewer_prompt_contains_coda_check() {
        let prompt = build_ending_reviewer_prompt(30, 40);
        assert!(
            prompt_has_coda_check(&prompt),
            "ending reviewer prompt must contain CODA CHECK instruction"
        );
    }

    // -----------------------------------------------------------------------
    // Coda detector: parse_ending_feedback round-trips
    //
    // These tests exercise parse_ending_feedback with pre-constructed JSON
    // representing an LLM that detected (or correctly did not detect) a coda.
    // They verify that (a) a coda-flagged response produces a major Issue and
    // (b) a clean-ending response with no coda produces no structural issues.
    // -----------------------------------------------------------------------

    fn make_paragraph_ids(n: usize) -> Vec<ParagraphId> {
        (0..n).map(|_| ParagraphId::new()).collect()
    }

    /// A story where the final paragraph re-states the climactic gesture:
    /// the LLM returns a major structural issue flagging an explanatory coda.
    /// We assert that parse_ending_feedback surfaces at least one major issue
    /// whose description mentions the ending.
    #[test]
    fn coda_flagged_produces_major_issue() {
        let ids = make_paragraph_ids(5);
        let json = r#"{
            "overall_rating": 5,
            "structural_issues": [
                {
                    "severity": "major",
                    "paragraph_indices": [4],
                    "description": "explanatory coda: the final dialogue paragraph re-states the refusal already shown by the preceding physical action; cutting it would leave the story at a more decisive close"
                }
            ],
            "prose_issues": [],
            "strengths": [],
            "diagnostics": "The climactic gesture (closing the bag) is the resolution. The following dialogue is gloss."
        }"#;

        let feedback = parse_ending_feedback(json, &ids).expect("should parse");
        assert_eq!(feedback.overall_rating, 5);
        assert!(
            !feedback.structural_issues.is_empty(),
            "a coda-shaped ending must produce at least one structural issue"
        );
        let first = &feedback.structural_issues[0];
        assert!(
            matches!(first.severity, Severity::Major),
            "explanatory coda must be flagged as major"
        );
        assert!(
            first.description.contains("[ending]"),
            "issue description must carry the [ending] prefix"
        );
    }

    /// A story whose final paragraph shows a NEW consequence (not re-narration):
    /// the LLM returns no structural issues. We assert the feedback has no
    /// structural issues, confirming the check does not over-fire.
    #[test]
    fn new_consequence_produces_no_coda_issue() {
        let ids = make_paragraph_ids(5);
        let json = r#"{
            "overall_rating": 9,
            "structural_issues": [],
            "prose_issues": [],
            "strengths": ["Final paragraph shows a new consequence — the corridor is empty now, which was not shown before; the story ends on new information not a re-statement"],
            "diagnostics": "The climactic gesture closes the scene. The final paragraph shows the physical aftermath (empty corridor) without explaining the prior action. No coda."
        }"#;

        let feedback = parse_ending_feedback(json, &ids).expect("should parse");
        assert_eq!(feedback.overall_rating, 9);
        assert!(
            feedback.structural_issues.is_empty(),
            "a new-consequence ending must not produce coda issues"
        );
    }
}
