use std::sync::Arc;

use chrono::Utc;
use tracing::info;

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::loom::{DialogueCharacter, DialogueTurn, Dialoom, Selector};
use crate::types::{Annotations, ParagraphId, ParagraphRecord, Version, VersionSource};

use super::context::SceneContext;
use super::types::{DialogueSegment, DraftedParagraph, DraftingConfig, ParagraphPlan, ScenePlan};

/// Handles dialogue detection within a scene plan and drafts dialogue
/// segments using Dialoom, converting turns into ParagraphRecords.
pub struct DialogueDrafter {
    harness: Arc<Harness>,
    dialoom: Dialoom,
    config: DraftingConfig,
}

impl DialogueDrafter {
    pub fn new(harness: Arc<Harness>, selector: Arc<dyn Selector>, config: DraftingConfig) -> Self {
        let dialoom = Dialoom::new(Arc::clone(&harness), selector, config.dialogue_candidates);
        Self {
            harness,
            dialoom,
            config,
        }
    }

    /// Identify contiguous runs of dialogue paragraphs in the scene plan.
    /// Returns DialogueSegments with character lists and index ranges.
    pub fn identify_dialogue_segments(
        &self,
        scene_plan: &ScenePlan,
        scene_ctx: &SceneContext,
    ) -> Vec<DialogueSegment> {
        let plans = &scene_plan.paragraph_plans;
        if plans.is_empty() {
            return Vec::new();
        }

        // Check if this scene qualifies for dialogue at all
        if !should_use_dialogue(scene_ctx, plans) {
            return Vec::new();
        }

        // Group contiguous dialogue paragraphs into segments
        let mut segments = Vec::new();
        let mut seg_start: Option<usize> = None;

        for (i, plan) in plans.iter().enumerate() {
            if plan.is_dialogue {
                if seg_start.is_none() {
                    seg_start = Some(i);
                }
            } else if let Some(start) = seg_start.take() {
                segments.push(build_segment(start, i - 1, scene_ctx));
            }
        }

        // Close any trailing segment
        if let Some(start) = seg_start {
            segments.push(build_segment(start, plans.len() - 1, scene_ctx));
        }

        segments
    }

    /// Draft a dialogue segment using Dialoom, then split the result
    /// into ParagraphRecords.
    ///
    /// Each long turn becomes its own paragraph. Short rapid exchanges
    /// (3+ turns under 15 words each) collapse into a single paragraph.
    pub async fn draft_dialogue_segment(
        &self,
        segment: &DialogueSegment,
        scene_ctx: &SceneContext,
        paragraphs_before: &[String],
        plan_for_segment: &[ParagraphPlan],
    ) -> Result<Vec<DraftedParagraph>, HollerError> {
        // Build DialogueCharacter configs
        let dialogue_chars: Vec<DialogueCharacter> = segment
            .characters
            .iter()
            .filter_map(|cid| {
                scene_ctx
                    .characters
                    .iter()
                    .find(|c| &c.id == cid)
                    .map(|c| DialogueCharacter {
                        character: c.clone(),
                        model: self.config.dialogue_model.clone(),
                        lora_adapter: None,
                    })
            })
            .collect();

        if dialogue_chars.is_empty() {
            return Err(HollerError::Pipeline(
                "no characters found for dialogue segment".to_string(),
            ));
        }

        // Build scene context string for Dialoom
        let mut scene_context_str = format!(
            "Scene: {}\nPurpose: {}\nEmotional target: {}",
            scene_ctx.scene.summary, scene_ctx.scene.purpose, scene_ctx.scene.emotional_target
        );

        if !paragraphs_before.is_empty() {
            scene_context_str.push_str("\n\nPreceding text:\n");
            // Include last 2 paragraphs for context
            let start = paragraphs_before.len().saturating_sub(2);
            for text in &paragraphs_before[start..] {
                scene_context_str.push_str(text);
                scene_context_str.push_str("\n\n");
            }
        }

        if !segment.context_note.is_empty() {
            scene_context_str.push_str(&format!("\nDialogue goal: {}", segment.context_note));
        }

        // Estimate max turns from the plan: roughly 2-3 turns per planned dialogue paragraph
        let max_turns = (segment.end_index - segment.start_index + 1) * 3;

        let result = self
            .dialoom
            .generate(
                &dialogue_chars,
                &scene_context_str,
                max_turns,
                &self.config.author_model,
            )
            .await?;

        info!(
            scene = %scene_ctx.scene.id,
            turns = result.turns.len(),
            segment_start = segment.start_index,
            "dialogue segment generated"
        );

        // Convert turns into ParagraphRecords using grouping logic.
        // First pass: mechanical prose formatting from raw dialogue lines.
        let mut drafted =
            group_turns_into_paragraphs(&result.turns, scene_ctx, segment, plan_for_segment);

        // Second pass: send the ENTIRE segment's mechanical dialogue to Opus
        // as one batch, so it sees the full exchange and doesn't re-narrate
        // setup (e.g., "Phil picked up on the fourth ring") in every paragraph.
        let mechanical_full: String = drafted
            .iter()
            .filter_map(|dp| dp.record.current_text().map(String::from))
            .collect::<Vec<_>>()
            .join("\n\n---\n\n");

        if !mechanical_full.is_empty() {
            let rewritten = self
                .integrate_dialogue_prose(&mechanical_full, scene_ctx, paragraphs_before)
                .await;

            if let Ok(new_text) = rewritten {
                if !new_text.is_empty() {
                    // Split the rewritten text back into paragraphs on double newlines.
                    // If the model returned fewer/more paragraphs than we have records,
                    // assign what we can and leave the rest unchanged.
                    let sections: Vec<&str> = new_text
                        .split("\n\n")
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty() && *s != "---")
                        .collect();

                    for (i, dp) in drafted.iter_mut().enumerate() {
                        if let Some(section) = sections.get(i) {
                            // Echo guard #1: skip v2 if the section has substantial
                            // verbatim overlap with any preceding prose paragraph.
                            // Catches the case where the model re-emits the
                            // injected context text instead of new dialogue prose.
                            let is_echo = paragraphs_before.iter().any(|prior| {
                                jaccard_word_overlap(section, prior) > 0.6
                            });
                            if is_echo {
                                tracing::warn!(
                                    paragraph_index = i,
                                    "integrate_dialogue_prose: v2 echo detected \
                                     (jaccard > 0.6 against preceding prose); keeping v1"
                                );
                                continue;
                            }
                            // Echo guard #2: dedupe internally-repeated dialogue
                            // lines within the same section. Opus occasionally
                            // emits a line as initial dialogue and then again
                            // when "X pressed on" — the result is the same
                            // quoted text appearing twice in one paragraph.
                            let cleaned = dedupe_repeated_quoted_lines(section);
                            dp.record.versions.push(Version {
                                number: 2,
                                text: cleaned,
                                source: VersionSource::Drafted,
                                timestamp: Utc::now(),
                            });
                            dp.record.current_version = 2;
                        }
                    }
                }
            }
        }

        Ok(drafted)
    }

    /// Rewrite mechanically-formatted dialogue into integrated prose fiction.
    /// Takes `"Line," name said.` format and produces literary prose with
    /// action beats, varied attribution, and narrative texture.
    async fn integrate_dialogue_prose(
        &self,
        mechanical_text: &str,
        scene_ctx: &SceneContext,
        paragraphs_before: &[String],
    ) -> Result<String, HollerError> {
        let mut context = format!(
            "Scene: {}\nRegister: {}\nEmotional target: {}",
            scene_ctx.scene.summary, scene_ctx.scene.register, scene_ctx.scene.emotional_target
        );

        if !paragraphs_before.is_empty() {
            if let Some(last) = paragraphs_before.last() {
                let suffix = preceding_prose_suffix(last);
                context.push_str(&format!(
                    "\n\nPreceding prose: [The preceding paragraph ends with: \"...{}\"]",
                    suffix
                ));
            }
        }

        let system_prompt = format!(
            "You are integrating dialogue into literary prose fiction.\n\n\
             Context:\n{}\n\n\
             You will receive a dialogue exchange with mechanical attribution \
             (\"Line,\" name said.), possibly split into sections with --- dividers.\n\n\
             Rewrite it as integrated prose fiction:\n\
             - Preserve every line of dialogue exactly (do not change the words spoken)\n\
             - Replace mechanical attribution with action beats, gestures, internal thought\n\
             - Weave the dialogue into the story's prose register\n\
             - Use \"said\" sparingly; prefer no attribution when the speaker is clear\n\
             - Add brief sensory or physical detail between lines\n\
             - Do NOT repeat setup actions (phone ringing, door opening, etc.) across sections\n\
             - Each section becomes one paragraph; separate paragraphs with blank lines\n\
             - The exchange is ONE continuous scene, not multiple takes of the same event\n\n\
             Output ONLY the rewritten paragraphs. No commentary.",
            context
        );

        let request = CompletionRequest {
            model: self.config.author_model.clone(),
            system_prompt: Some(system_prompt),
            messages: vec![Message {
                role: Role::User,
                content: mechanical_text.to_string(),
            }],
            temperature: 0.4,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            // Multi-paragraph dialogue exchange. Was 1024 — sometimes truncated
            // long dialogue blocks. 2048 fits even verbose multi-turn rewrites.
            max_tokens: 2048,
            lora_adapter: None,
            effort: None, // drafting: medium
        };

        let call_context = CallContext {
            stage: "Drafting".to_string(),
            module: "dialogue_integration".to_string(),
        };

        let response = self.harness.complete(&request, &call_context).await?;
        Ok(response.text.trim().to_string())
    }
}

// ---------------------------------------------------------------------------
// Dialogue detection logic
// ---------------------------------------------------------------------------

/// Three-tier check: explicit register, character heuristic + plan markings.
fn should_use_dialogue(ctx: &SceneContext, plans: &[ParagraphPlan]) -> bool {
    // Tier 1: explicit register match
    if ctx.scene.register.to_lowercase().contains("dialogue") {
        return true;
    }

    // Tier 2: 2+ characters AND 40%+ of paragraphs marked dialogue by Opus
    if ctx.scene.characters_present.len() >= 2 {
        let dialogue_count = plans.iter().filter(|p| p.is_dialogue).count();
        let ratio = dialogue_count as f64 / plans.len().max(1) as f64;
        if ratio >= 0.4 {
            return true;
        }
    }

    // Tier 3: any dialogue paragraphs at all (trust Opus's markings)
    plans.iter().any(|p| p.is_dialogue)
}

fn build_segment(start: usize, end: usize, ctx: &SceneContext) -> DialogueSegment {
    DialogueSegment {
        start_index: start,
        end_index: end,
        characters: ctx.scene.characters_present.clone(),
        context_note: format!(
            "Paragraphs {}-{} of scene: {}",
            start + 1,
            end + 1,
            ctx.scene.purpose
        ),
    }
}

// ---------------------------------------------------------------------------
// Turn-to-paragraph grouping
// ---------------------------------------------------------------------------

/// Convert dialogue turns into ParagraphRecords.
/// Short rapid exchanges collapse; long turns stay separate.
fn group_turns_into_paragraphs(
    turns: &[DialogueTurn],
    scene_ctx: &SceneContext,
    segment: &DialogueSegment,
    plans: &[ParagraphPlan],
) -> Vec<DraftedParagraph> {
    if turns.is_empty() {
        return Vec::new();
    }

    let mut results = Vec::new();
    let mut group: Vec<&DialogueTurn> = Vec::new();

    for turn in turns {
        let word_count = turn.text.split_whitespace().count();
        let is_short = word_count < 15;

        if is_short {
            group.push(turn);
        } else {
            // Flush any accumulated short turns first
            if group.len() >= 3 {
                results.push(flush_group(
                    &group,
                    scene_ctx,
                    segment,
                    plans,
                    results.len(),
                ));
            } else {
                // Not enough short turns to collapse; emit individually
                for t in &group {
                    results.push(single_turn_paragraph(
                        t,
                        scene_ctx,
                        segment,
                        plans,
                        results.len(),
                    ));
                }
            }
            group.clear();

            // Emit the long turn as its own paragraph
            results.push(single_turn_paragraph(
                turn,
                scene_ctx,
                segment,
                plans,
                results.len(),
            ));
        }
    }

    // Flush remaining group
    if group.len() >= 3 {
        results.push(flush_group(
            &group,
            scene_ctx,
            segment,
            plans,
            results.len(),
        ));
    } else {
        for t in &group {
            results.push(single_turn_paragraph(
                t,
                scene_ctx,
                segment,
                plans,
                results.len(),
            ));
        }
    }

    results
}

/// Collapse a group of short rapid-fire turns into a single paragraph.
fn flush_group(
    group: &[&DialogueTurn],
    scene_ctx: &SceneContext,
    segment: &DialogueSegment,
    plans: &[ParagraphPlan],
    result_idx: usize,
) -> DraftedParagraph {
    let text: String = group
        .iter()
        .map(|t| format_dialogue_line(t))
        .collect::<Vec<_>>()
        .join("\n\n");

    let plan = plan_for_result(plans, segment, result_idx);

    DraftedParagraph {
        record: make_dialogue_record(&text, scene_ctx, &plan),
        plan,
    }
}

fn single_turn_paragraph(
    turn: &DialogueTurn,
    scene_ctx: &SceneContext,
    segment: &DialogueSegment,
    plans: &[ParagraphPlan],
    result_idx: usize,
) -> DraftedParagraph {
    let text = format_dialogue_line(turn);
    let plan = plan_for_result(plans, segment, result_idx);

    DraftedParagraph {
        record: make_dialogue_record(&text, scene_ctx, &plan),
        plan,
    }
}

/// Format a dialogue turn as prose fiction, not screenplay.
/// Strips stray quotes, adds proper punctuation inside the closing quote,
/// and appends a lowercase attribution: `"Line," name said.`
fn format_dialogue_line(turn: &DialogueTurn) -> String {
    let line = turn.text.trim();

    // Strip any quotation marks the model may have added
    let line = line
        .trim_matches('"')
        .trim_matches('\u{201c}')
        .trim_matches('\u{201d}')
        .trim();

    let name = &turn.character_name;

    if turn.was_interrupted {
        // Interrupted: line ends with dash, attribution notes the interruption
        let trimmed = line.trim_end_matches(|c: char| c.is_ascii_punctuation());
        return format!("\"{trimmed}\u{2014}\" {name} started.");
    }

    // If the line already ends with terminal punctuation, keep it inside the quote
    if line.ends_with('?') || line.ends_with('!') {
        format!("\"{line}\" {name} said.")
    } else {
        // Strip trailing period (will add comma instead for attribution)
        let trimmed = line.trim_end_matches('.');
        format!("\"{trimmed},\" {name} said.")
    }
}

fn preceding_prose_suffix(text: &str) -> &str {
    let min_start = text.len().saturating_sub(150);
    let start = text
        .char_indices()
        .map(|(idx, _)| idx)
        .find(|idx| *idx >= min_start)
        .unwrap_or(text.len());
    &text[start..]
}

/// Get the ParagraphPlan for a given result index within the segment,
/// or create a generic one if we've produced more paragraphs than planned.
fn plan_for_result(
    plans: &[ParagraphPlan],
    segment: &DialogueSegment,
    result_idx: usize,
) -> ParagraphPlan {
    if result_idx < plans.len() {
        plans[result_idx].clone()
    } else {
        // More paragraphs than planned; create a generic dialogue plan
        ParagraphPlan {
            index: segment.start_index + result_idx,
            purpose: "dialogue continuation".to_string(),
            register: "dialogue".to_string(),
            is_dialogue: true,
            active_threads: Vec::new(),
            active_motifs: Vec::new(),
            instruction: "Continue the dialogue.".to_string(),
            delta: String::new(),
        }
    }
}

/// Compute Jaccard similarity over word sets for two strings.
/// Returns a value in [0.0, 1.0]; 1.0 means identical word sets.
/// Used as an echo guard: if sections[i] is too similar to a preceding
/// paragraph, we skip writing v2 and keep v1.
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

/// Remove substantially-repeated quoted dialogue lines that appear more than
/// once within the same paragraph. The integrate_dialogue_prose Opus call
/// occasionally emits the same quoted line twice — first as initial dialogue
/// and again later when the model writes "X pressed on" or similar continuation.
/// Walks the text quote-by-quote; when a quoted span has already appeared
/// (case-insensitive, normalized whitespace), drops the second occurrence
/// along with its immediately-following attribution clause if any.
pub fn dedupe_repeated_quoted_lines(text: &str) -> String {
    use std::collections::HashSet;
    // Normalized form for comparison: lowercase + collapsed whitespace.
    fn norm(s: &str) -> String {
        // Strip ASCII punctuation so two quoted lines that differ only by
        // trailing comma vs. period (e.g. `bay,` vs `bay.`) compare equal.
        // Without this, the dedupe misses the common pattern where Opus
        // emits the same dialogue line twice with different attribution
        // tags, where one ends in a comma (mid-sentence quote) and the
        // other ends in a period (terminal quote).
        s.chars()
            .filter(|c| !c.is_ascii_punctuation())
            .collect::<String>()
            .to_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }
    // Collect spans (by char index) of quoted strings ≥ 6 words.
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut quote_spans: Vec<(usize, usize)> = Vec::new(); // (start_byte, end_byte) inclusive of quotes
    let mut in_quote = false;
    let mut start: usize = 0;
    let quote_chars: &[char] = &['"', '\u{201C}', '\u{201D}'];
    for (i, c) in &chars {
        if quote_chars.contains(c) {
            if !in_quote {
                start = *i;
                in_quote = true;
            } else {
                quote_spans.push((start, *i + c.len_utf8()));
                in_quote = false;
            }
        }
    }
    if quote_spans.len() < 2 {
        return text.to_string();
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut drop_ranges: Vec<(usize, usize)> = Vec::new();
    for (s, e) in &quote_spans {
        let inner = &text[*s..*e];
        let n = norm(inner);
        if n.split_whitespace().count() < 6 {
            continue; // too short to be meaningful repetition
        }
        if seen.contains(&n) {
            // Extend to consume immediately-following attribution clause
            // up to the next sentence boundary (period followed by space or end).
            let mut end = *e;
            let tail = &text[end..];
            if let Some(pos) = tail.find(['.', '!', '?']) {
                end += pos + 1;
            } else {
                end = text.len();
            }
            // Walk back from start to consume preceding leading whitespace/comma
            let mut start = *s;
            let prefix = &text[..start];
            let trimmed = prefix.trim_end_matches(|c: char| c.is_whitespace() || c == ',');
            start = trimmed.len();
            drop_ranges.push((start, end));
        } else {
            seen.insert(n);
        }
    }
    if drop_ranges.is_empty() {
        return text.to_string();
    }
    // Apply drops in reverse so byte indices stay valid.
    let mut out = text.to_string();
    drop_ranges.sort_by(|a, b| b.0.cmp(&a.0));
    for (s, e) in drop_ranges {
        if e <= out.len() && s <= e {
            out.replace_range(s..e, "");
        }
    }
    // Collapse double spaces / leading-trailing whitespace introduced by the cut.
    out.split_whitespace().collect::<Vec<_>>().join(" ").trim().to_string()
}

#[cfg(test)]
mod dedupe_tests {
    use super::{dedupe_repeated_quoted_lines, preceding_prose_suffix};

    #[test]
    fn drops_second_occurrence_of_repeated_quoted_line() {
        let text = "\"Receipt is what is being asked, by your hand, against whatever ledger entry,\" she said. The room was quiet. \"Receipt is what is being asked, by your hand, against whatever ledger entry,\" she pressed on.";
        let out = dedupe_repeated_quoted_lines(text);
        let count = out.matches("Receipt is what is being asked").count();
        assert_eq!(count, 1, "expected exactly one occurrence after dedupe, got: {}", out);
    }

    #[test]
    fn preserves_short_repeated_phrases() {
        // Short phrases like "yes" or "no" can repeat legitimately.
        let text = "\"Yes,\" he said. She paused. \"Yes,\" he said again.";
        let out = dedupe_repeated_quoted_lines(text);
        assert_eq!(out.matches("\"Yes,\"").count(), 2);
    }

    #[test]
    fn passes_through_text_with_no_quotes() {
        let text = "Just narration here. Nothing quoted.";
        let out = dedupe_repeated_quoted_lines(text);
        assert!(out.contains("Just narration here"));
    }

    #[test]
    fn dedupes_quotes_differing_only_in_trailing_punctuation() {
        // The pattern from sparse-1: same quoted line emitted twice, once
        // with a trailing comma (mid-sentence quote with attribution after)
        // and once with a trailing period (terminal quote). Without
        // punctuation-stripping in the normalizer these were treated as
        // distinct strings and both survived.
        let text = "\"Hannah. Hannah, come away in. You'll wake the bay,\" Effie Macritchie said. Effie came as far as the schoolhouse step and no farther. \"Hannah. Hannah, come away in. You'll wake the bay.\"";
        let out = dedupe_repeated_quoted_lines(text);
        let count = out.matches("come away in").count();
        assert_eq!(count, 1, "expected exactly one occurrence after dedupe, got: {}", out);
    }

    #[test]
    fn preceding_prose_suffix_handles_utf8_boundary() {
        let text = "\u{00e9}".repeat(76) + "a";

        let suffix = preceding_prose_suffix(&text);

        assert!(suffix.len() <= 150);
        assert!(text.ends_with(suffix));
    }
}

fn make_dialogue_record(
    text: &str,
    scene_ctx: &SceneContext,
    plan: &ParagraphPlan,
) -> ParagraphRecord {
    ParagraphRecord {
        id: ParagraphId::new(),
        scene_id: scene_ctx.scene.id.clone(),
        register: plan.register.clone(),
        is_dialogue: true,
        is_disposable: false,
        annotations: Annotations {
            foreshadowing: plan.active_threads.clone(),
            motifs: plan.active_motifs.clone(),
            purpose: plan.purpose.clone(),
        },
        versions: vec![Version {
            number: 1,
            text: text.to_string(),
            source: VersionSource::Drafted,
            timestamp: Utc::now(),
        }],
        current_version: 1,
    }
}
