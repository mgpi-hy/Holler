use std::path::Path;
use std::sync::Arc;

use tracing::{info, warn};

use crate::harness::{Harness, HollerError};
use crate::loom::Selector;
use crate::orchestrator::Orchestrator;
use crate::types::{ChunkState, FactValue, SceneId, StoryFacts, StoryMap};

use super::context::{assemble_paragraph_context, assemble_scene_context};
use super::dialogue::DialogueDrafter;
use super::scene_drafter::SceneDrafter;
use super::types::{DialogueSegment, DraftedParagraph, DraftingConfig, ScenePlan};

pub(crate) fn load_scene_plan(path: &Path) -> Result<Option<ScenePlan>, HollerError> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path)?;
    Ok(Some(ron::from_str(&raw)?))
}

pub(crate) async fn save_scene_plan(path: &Path, plan: &ScenePlan) -> Result<(), HollerError> {
    let pretty = ron::ser::PrettyConfig::default()
        .struct_names(true)
        .enumerate_arrays(true);
    let serialized = ron::ser::to_string_pretty(plan, pretty)?;
    crate::ledger::atomic_write(path, &serialized).await?;
    Ok(())
}

/// The top-level entry point for Stage 3 (Drafting).
/// Iterates over scenes in order, plans each one, drafts paragraphs,
/// persists to Ledger, registers chunks with Orchestrator.
pub struct DraftingPipeline {
    scene_drafter: SceneDrafter,
    dialogue_drafter: DialogueDrafter,
    config: DraftingConfig,
}

impl DraftingPipeline {
    pub fn new(harness: Arc<Harness>, selector: Arc<dyn Selector>, config: DraftingConfig) -> Self {
        let scene_drafter = SceneDrafter::new(Arc::clone(&harness), config.clone());
        let dialogue_drafter = DialogueDrafter::new(Arc::clone(&harness), selector, config.clone());

        Self {
            scene_drafter,
            dialogue_drafter,
            config,
        }
    }

    /// Execute the full drafting stage. Call this from the Orchestrator
    /// when `stage == PipelineStage::Drafting`.
    pub async fn execute(&self, orchestrator: &mut Orchestrator) -> Result<(), HollerError> {
        let reconciled = orchestrator.reconcile_chunks_from_ledger().await?;
        if reconciled > 0 {
            warn!(
                reconciled,
                "restored interrupted paragraphs to pipeline state"
            );
        }

        let story_map = orchestrator
            .ledger()
            .load_story_map()
            .await?
            .ok_or_else(|| HollerError::Pipeline("no story map found".to_string()))?;

        let target_words = story_map.metadata.target_length as usize;
        // Hard cap: 120% of target to allow natural paragraph boundaries
        let word_ceiling = (target_words as f64 * 1.2) as usize;
        let mut cumulative_words: usize = orchestrator
            .ledger()
            .export_plain_text()
            .await?
            .split_whitespace()
            .count();

        info!(
            scenes = story_map.scenes.len(),
            target_words, word_ceiling, "starting drafting stage"
        );

        for (scene_index, scene) in story_map.scenes.iter().enumerate() {
            // Word budget check: stop drafting if we've hit the ceiling
            if cumulative_words >= word_ceiling {
                warn!(
                    scene = %scene.id,
                    scene_index,
                    cumulative_words,
                    word_ceiling,
                    "word ceiling reached, skipping remaining scenes"
                );
                break;
            }

            // Resume check: how many paragraphs already exist for this scene?
            let existing = orchestrator
                .ledger()
                .paragraph_ids_for_scene(&scene.id)
                .await?;

            info!(
                scene = %scene.id,
                scene_index,
                existing = existing.len(),
                estimated = scene.estimated_paragraphs,
                cumulative_words,
                "checking scene"
            );

            // Draft the scene (handles resume internally)
            let drafted = self
                .draft_scene(
                    &scene.id,
                    scene_index,
                    &story_map,
                    orchestrator,
                    existing.len(),
                )
                .await?;

            // Paragraph state is checkpointed immediately after each ledger
            // write inside draft_scene; only aggregate the word count here.
            for dp in &drafted {
                if let Some(text) = dp.record.current_text() {
                    cumulative_words += text.split_whitespace().count();
                }
            }

            // Persist state after each scene
            orchestrator.save_state().await?;

            info!(
                scene = %scene.id,
                new_paragraphs = drafted.len(),
                cumulative_words,
                "scene drafted"
            );
        }

        info!(cumulative_words, target_words, "drafting stage complete");
        Ok(())
    }

    /// Draft a single scene. Handles resume (skips already-drafted paragraphs).
    /// Returns only the newly drafted paragraphs.
    async fn draft_scene(
        &self,
        scene_id: &SceneId,
        scene_index: usize,
        story_map: &StoryMap,
        orchestrator: &mut Orchestrator,
        already_drafted: usize,
    ) -> Result<Vec<DraftedParagraph>, HollerError> {
        let ledger = orchestrator.ledger();

        // Assemble scene context
        let scene_ctx = assemble_scene_context(
            story_map,
            scene_id,
            scene_index,
            ledger,
            self.config.continuity_bridge_paragraphs,
        )
        .await?;

        // Persist the generated scene plan before drafting any paragraph. Resume
        // must use the same instructions rather than offsetting into a new plan.
        let plan_path = orchestrator
            .project_dir()
            .join("drafting_plans")
            .join(format!("scene_{scene_index:04}.ron"));
        let scene_plan = match load_scene_plan(&plan_path)? {
            Some(plan) => {
                if plan.scene_id != *scene_id {
                    return Err(HollerError::Pipeline(format!(
                        "saved drafting plan {} belongs to scene {}, expected {}",
                        plan_path.display(),
                        plan.scene_id,
                        scene_id
                    )));
                }
                plan
            }
            None => {
                let mut plan = self.scene_drafter.plan_scene(&scene_ctx).await?;
                plan.dialogue_segments = self
                    .dialogue_drafter
                    .identify_dialogue_segments(&plan, &scene_ctx);
                save_scene_plan(&plan_path, &plan).await?;
                plan
            }
        };
        let total_planned = scene_plan.paragraph_plans.len();

        // If already fully drafted, skip
        if already_drafted >= total_planned {
            info!(scene = %scene_id, "scene already drafted, skipping");
            return Ok(Vec::new());
        }

        // Load established story facts so each paragraph prompt can reference them.
        // Updated and saved after each drafted paragraph so subsequent paragraphs
        // see the latest established values (timer, isotope readings, etc).
        let mut story_facts = ledger.load_story_facts().await?;

        // Collect already-drafted paragraph texts for context
        let existing_paragraphs = ledger.get_scene_paragraphs(scene_id).await?;
        let mut drafted_texts: Vec<String> =
            existing_paragraphs.iter().map(|p| p.text.clone()).collect();

        let mut new_paragraphs: Vec<DraftedParagraph> = Vec::new();

        // Walk through paragraph plans, starting after already-drafted ones
        let mut i = already_drafted;
        while i < total_planned {
            // Check if this paragraph starts a dialogue segment
            if let Some(segment) = find_segment_starting_at(&scene_plan.dialogue_segments, i) {
                // Draft the whole dialogue segment at once
                let segment_plans: Vec<_> = scene_plan.paragraph_plans
                    [segment.start_index..=segment.end_index.min(total_planned - 1)]
                    .to_vec();

                match self
                    .dialogue_drafter
                    .draft_dialogue_segment(&segment, &scene_ctx, &drafted_texts, &segment_plans)
                    .await
                {
                    Ok(dialogue_paragraphs) => {
                        for dp in dialogue_paragraphs {
                            // Save to Ledger
                            orchestrator.ledger().save_paragraph(&dp.record).await?;
                            orchestrator.register_chunk(dp.record.id.clone(), ChunkState::Drafted);
                            orchestrator.record_success(&dp.record.id);
                            orchestrator.save_state().await?;
                            let text = dp.record.current_text().unwrap_or("").to_string();
                            for (k, v) in extract_facts_from_prose(&text) {
                                if let Err(prior) = story_facts.record(&k, v.clone()) {
                                    warn!(key = %k, prior = ?prior, new = ?v, "story fact contradiction");
                                }
                            }
                            let _ = orchestrator.ledger().save_story_facts(&story_facts).await;
                            drafted_texts.push(text);
                            new_paragraphs.push(dp);
                        }
                    }
                    Err(e) => {
                        warn!(
                            scene = %scene_id,
                            segment_start = segment.start_index,
                            error = %e,
                            "dialogue segment failed, drafting as narrative"
                        );
                        // Fall through to draft these paragraphs as narrative
                        for plan_idx in
                            segment.start_index..=segment.end_index.min(total_planned - 1)
                        {
                            let plan = &scene_plan.paragraph_plans[plan_idx];
                            self.draft_single_narrative(
                                plan,
                                &scene_ctx,
                                &drafted_texts,
                                total_planned,
                                story_facts.clone(),
                                orchestrator,
                                &mut new_paragraphs,
                            )
                            .await?;
                            if let Some(last) = new_paragraphs.last() {
                                drafted_texts
                                    .push(last.record.current_text().unwrap_or("").to_string());
                            }
                        }
                    }
                }

                // Skip past the segment
                i = segment.end_index + 1;
            } else {
                // Regular narrative paragraph
                let plan = &scene_plan.paragraph_plans[i];
                self.draft_single_narrative(
                    plan,
                    &scene_ctx,
                    &drafted_texts,
                    total_planned,
                    story_facts.clone(),
                    orchestrator,
                    &mut new_paragraphs,
                )
                .await?;

                if let Some(last) = new_paragraphs.last() {
                    let text = last.record.current_text().unwrap_or("").to_string();
                    for (k, v) in extract_facts_from_prose(&text) {
                        if let Err(prior) = story_facts.record(&k, v.clone()) {
                            warn!(key = %k, prior = ?prior, new = ?v, "story fact contradiction");
                        }
                    }
                    let _ = orchestrator.ledger().save_story_facts(&story_facts).await;
                    drafted_texts.push(text);
                }

                i += 1;
            }
        }

        Ok(new_paragraphs)
    }

    /// Draft a single narrative paragraph with error recovery.
    #[allow(clippy::too_many_arguments)]
    async fn draft_single_narrative(
        &self,
        plan: &super::types::ParagraphPlan,
        scene_ctx: &super::context::SceneContext,
        drafted_texts: &[String],
        total_planned: usize,
        story_facts: StoryFacts,
        orchestrator: &mut Orchestrator,
        results: &mut Vec<DraftedParagraph>,
    ) -> Result<(), HollerError> {
        let para_ctx = assemble_paragraph_context(plan, drafted_texts, total_planned, story_facts);

        // Stable ID across retries and process restarts so the recovery counter
        // survives an interrupted invocation before a paragraph record exists.
        let retry_id =
            crate::types::ParagraphId(format!("draft-retry:{}:{}", scene_ctx.scene.id, plan.index));

        loop {
            match self
                .scene_drafter
                .draft_paragraph(scene_ctx, &para_ctx, orchestrator.ledger())
                .await
            {
                Ok(mut dp) => {
                    // Run the same dialogue-dedupe guard the dialogue
                    // integration path runs. Catches the case where a
                    // narrative paragraph contains a quoted dialogue
                    // line rendered twice (e.g., once with attribution,
                    // once with action beat) — visible across every
                    // dialogue paragraph in cosmic-smoke-1.
                    if let Some(text) = dp.record.current_text() {
                        let cleaned = super::dialogue::dedupe_repeated_quoted_lines(text);
                        if cleaned.len() != text.len() {
                            tracing::warn!(
                                paragraph = %dp.record.id,
                                before_len = text.len(),
                                after_len = cleaned.len(),
                                "narrative paragraph dedupe: dropped repeated quoted line"
                            );
                            // Replace the current version's text in place.
                            if let Some(v) = dp.record.versions.last_mut() {
                                v.text = cleaned;
                            }
                        }
                    }
                    orchestrator.ledger().save_paragraph(&dp.record).await?;
                    orchestrator.register_chunk(dp.record.id.clone(), ChunkState::Drafted);
                    orchestrator.record_success(&retry_id);
                    orchestrator.record_success(&dp.record.id);
                    orchestrator.save_state().await?;
                    results.push(dp);
                    return Ok(());
                }
                Err(e) => {
                    let skipped = orchestrator
                        .record_failure_and_save(&retry_id, &e.to_string(), self.config.max_retries)
                        .await?;

                    if skipped {
                        warn!(
                            scene = %scene_ctx.scene.id,
                            paragraph = plan.index,
                            error = %e,
                            "paragraph skipped after max retries"
                        );
                        return Err(HollerError::Pipeline(format!(
                            "paragraph {} in scene {} failed after {} retries: {}",
                            plan.index, scene_ctx.scene.id, self.config.max_retries, e
                        )));
                    }

                    warn!(
                        scene = %scene_ctx.scene.id,
                        paragraph = plan.index,
                        error = %e,
                        "paragraph draft failed, retrying"
                    );
                    // Loop retries
                }
            }
        }
    }
}

/// Find a dialogue segment that starts at the given paragraph index.
/// Best-effort fact extraction from drafted prose. Pulls timer values
/// (HH:MM countdown) and ppm/per-mil isotope readings into the
/// StoryFacts registry so subsequent paragraphs see the latest values
/// and don't contradict them. UTF-8-safe via regex.
pub fn extract_facts_from_prose(text: &str) -> Vec<(String, FactValue)> {
    use regex::Regex;
    use std::sync::OnceLock;

    static TIMER_RE: OnceLock<Regex> = OnceLock::new();
    static ISOTOPE_RE: OnceLock<Regex> = OnceLock::new();

    let timer_re = TIMER_RE.get_or_init(|| Regex::new(r"\b(\d{1,3}:\d{2}(?::\d{2})?)\b").unwrap());
    // Match optional ASCII minus '-' OR Unicode minus '−' (U+2212), digits with
    // a decimal, and one of ppm / per mil / ‰.
    let isotope_re = ISOTOPE_RE
        .get_or_init(|| Regex::new(r"([-\u{2212}]?\d+\.\d+)\s*(ppm|per mil|\u{2030})").unwrap());

    let mut out = Vec::new();

    // Latest timer wins — countdowns are monotonic, only the last value matters.
    if let Some(last) = timer_re.find_iter(text).last() {
        out.push((
            "latest_timer".to_string(),
            FactValue::Number {
                value: last.as_str().to_string(),
                units: "timer".to_string(),
            },
        ));
    }

    // All isotope readings get an indexed key (won't contradict across paragraphs
    // because each invocation re-extracts; record() catches actual contradictions).
    for (i, cap) in isotope_re.captures_iter(text).enumerate() {
        let value = cap
            .get(1)
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        let units = cap
            .get(2)
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        if value.is_empty() || units.is_empty() {
            continue;
        }
        let key = format!("isotope_{}_{}", units.replace(' ', "_"), i);
        out.push((key, FactValue::Number { value, units }));
    }

    out
}

fn find_segment_starting_at(segments: &[DialogueSegment], index: usize) -> Option<DialogueSegment> {
    segments.iter().find(|s| s.start_index == index).cloned()
}

#[cfg(test)]
mod fact_extractor_tests {
    use super::*;

    #[test]
    fn extracts_latest_timer() {
        let text = "Her badge ticked from 42:01 to 42:00. The lamp warmed.";
        let facts = extract_facts_from_prose(text);
        assert!(facts.iter().any(|(k, v)| k == "latest_timer"
            && matches!(v, FactValue::Number { value, .. } if value == "42:00")));
    }

    #[test]
    fn extracts_ppm_with_unicode_minus() {
        let text = "The reading was \u{2212}38.4 ppm against the reference of \u{2212}38.5 ppm.";
        let facts = extract_facts_from_prose(text);
        let count = facts
            .iter()
            .filter(|(k, _)| k.starts_with("isotope_ppm"))
            .count();
        assert!(count >= 2, "expected at least 2 ppm hits, got {}", count);
    }

    #[test]
    fn extracts_ppm_with_ascii_minus() {
        let text = "The reading was -31.4 ppm.";
        let facts = extract_facts_from_prose(text);
        assert!(facts.iter().any(|(k, _)| k.starts_with("isotope_ppm")));
    }

    #[test]
    fn empty_text_yields_no_facts() {
        assert!(extract_facts_from_prose("").is_empty());
        assert!(extract_facts_from_prose("Some prose with no patterns at all.").is_empty());
    }
}
