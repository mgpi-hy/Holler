use std::sync::Arc;

use tracing::{info, warn};

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::loom::{Loom, Selector};
use crate::prompts::outlining;
use crate::types::{
    Beat, BeatLayer, BeatTemplate, BeatType, CausalConnector, Character, CharacterId,
    CharacterRole, DesireType, ModelId, Motif, MotifId, PacingProfile, Scene, SceneId, SceneRole,
    StoryMap, StoryMetadata, Thread, ThreadId,
};

/// Implements Stages 1+2: Outlining and Story Map Construction.
/// Uses Opus for generation and Loom for fan-out/select on premises and arcs.
pub struct Outliner {
    loom: Arc<Loom>,
    harness: Arc<Harness>,
    author_model: ModelId,
    judge_model: ModelId,
    outline_candidates: usize,
    pacing_profile: Option<PacingProfile>,
    beat_template: Option<BeatTemplate>,
    /// Max retries for PlotCheck failures on the outline-development call.
    /// 0 disables PlotCheck retry (runs validators but does not re-prompt).
    /// 2 is the default recommended by the design doc §6.2.
    plot_check_retries: u32,
    /// Frame this outliner generates premises for. Determines which
    /// frame-specific premise body + selection context get injected.
    frame: crate::frames::FrameId,
}

impl Outliner {
    pub fn new(
        harness: Arc<Harness>,
        selector: Arc<dyn Selector>,
        author_model: ModelId,
        outline_candidates: usize,
    ) -> Self {
        let loom = Arc::new(Loom::new(Arc::clone(&harness), selector));
        Self {
            judge_model: author_model.clone(),
            loom,
            harness,
            author_model,
            outline_candidates,
            pacing_profile: None,
            beat_template: None,
            plot_check_retries: 2,
            frame: crate::frames::FrameId::default(),
        }
    }

    /// Set the genre frame the outliner uses. Defaults to BebopRatfic.
    /// Called by the orchestrator after pitch classification.
    pub fn with_frame(mut self, frame: crate::frames::FrameId) -> Self {
        self.frame = frame;
        self
    }

    /// Override the judge model used by PlotCheck LLM validators.
    /// Defaults to the author model; callers usually want a Sonnet-class
    /// model here for cost reasons per design doc §6.8.
    pub fn with_judge_model(mut self, judge_model: ModelId) -> Self {
        self.judge_model = judge_model;
        self
    }

    /// Set the PlotCheck retry budget. 0 disables retries.
    pub fn with_plot_check_retries(mut self, retries: u32) -> Self {
        self.plot_check_retries = retries;
        self
    }

    /// Set an optional pacing profile to constrain scene planning.
    pub fn with_pacing_profile(mut self, profile: PacingProfile) -> Self {
        self.pacing_profile = Some(profile);
        self
    }

    /// Set an optional beat template to constrain narrative structure.
    pub fn with_beat_template(mut self, template: BeatTemplate) -> Self {
        self.beat_template = Some(template);
        self
    }

    /// Stage 1: Generate an outline from a premise prompt.
    /// Generates N premise candidates via Loom, selects the best,
    /// runs PlotDesign to produce a frozen scaffold, then develops
    /// the full outline conditioned on that scaffold.
    pub async fn generate_outline(
        &self,
        premise_prompt: &str,
        target_length: u32,
        registers: &[String],
    ) -> Result<StoryMap, HollerError> {
        use crate::integration::plot_design;

        // Step 1: Generate and select a premise
        let premise = self.generate_premise(premise_prompt).await?;
        info!(premise = %premise, "premise selected");

        // Step 2: PlotDesign — four sub-calls producing a frozen PlotScaffold.
        // Loom fan-out applies to the causal spine sub-call.
        let scaffold = plot_design::run_plot_design(
            &premise,
            Arc::clone(&self.harness),
            Arc::clone(self.loom.selector()),
            &self.author_model,
            self.outline_candidates,
        )
        .await?;

        // Step 3: Develop the full outline conditioned on the scaffold,
        // with PlotCheck retry loop. On failure, re-prompt with the
        // specific validator failure messages (iterative deepening
        // per design doc §6.2).
        let mut story_map = self
            .develop_outline_with_plot_check(&premise, target_length, registers, &scaffold)
            .await?;
        story_map.plot_scaffold = Some(scaffold);

        // Step 4: Enforce paragraph budget. If the outline planned too many
        // paragraphs, trim scenes from the end until we're within budget.
        let max_paragraphs = (target_length / 150).max(3) as usize;
        let total_planned: usize = story_map
            .scenes
            .iter()
            .map(|s| s.estimated_paragraphs as usize)
            .sum();

        if total_planned > max_paragraphs {
            info!(
                total_planned,
                max_paragraphs,
                scenes_before = story_map.scenes.len(),
                "outline exceeds paragraph budget, trimming scenes"
            );

            // Keep scenes until we hit the budget, then trim the rest
            let mut running_total = 0;
            let mut keep_count = 0;
            for scene in &story_map.scenes {
                running_total += scene.estimated_paragraphs as usize;
                keep_count += 1;
                if running_total >= max_paragraphs {
                    break;
                }
            }
            // Always keep at least 2 scenes
            keep_count = keep_count.max(2);
            story_map.scenes.truncate(keep_count);

            info!(
                scenes_after = story_map.scenes.len(),
                estimated_paragraphs = running_total.min(max_paragraphs),
                "outline trimmed to budget"
            );
        }

        // Step 5: Title generation. parse_story_map seeds the title with
        // the premise's first sentence as a fallback; replace it with a
        // proper short title derived from premise + scaffold. If the call
        // fails, keep the fallback rather than blocking the pipeline.
        match self
            .generate_title(&premise, story_map.plot_scaffold.as_ref())
            .await
        {
            Ok(title) => {
                info!(title = %title, "title generated");
                story_map.metadata.title = title;
            }
            Err(e) => {
                warn!(error = %e, "title generation failed; keeping fallback");
            }
        }

        info!(
            scenes = story_map.scenes.len(),
            characters = story_map.characters.len(),
            threads = story_map.threads.len(),
            "story map constructed"
        );

        Ok(story_map)
    }

    /// Generate a short story title from the premise and scaffold. One
    /// shot, low temperature, JSON-shaped reply. Returns 2-6 words. No
    /// Loom — single call is sufficient for a title.
    async fn generate_title(
        &self,
        premise: &str,
        scaffold: Option<&crate::types::PlotScaffold>,
    ) -> Result<String, HollerError> {
        const SYSTEM: &str = "\
You title literary short stories. Output a SHORT, evocative title — 2 to 6 \
words — that fits the premise and the protagonist's situation. Do not \
restate the plot. Do not use the protagonist's full name. Avoid generic \
labels like 'The Story', 'Untitled', or 'A Tale Of'. Avoid colons and \
subtitles. Reply with strict JSON: {\"title\": \"...\"}.";

        let mut user = format!("Premise:\n{}\n", premise);
        if let Some(s) = scaffold {
            if !s.protagonist_name.is_empty() {
                user.push_str(&format!("\nProtagonist: {}", s.protagonist_name));
            }
            if !s.controlling_idea.is_empty() {
                user.push_str(&format!("\nControlling idea: {}", s.controlling_idea));
            }
            if !s.antagonist_name.is_empty() {
                user.push_str(&format!("\nAntagonist: {}", s.antagonist_name));
            }
        }

        let request = CompletionRequest {
            model: self.author_model.clone(),
            system_prompt: Some(SYSTEM.to_string()),
            messages: vec![Message {
                role: Role::User,
                content: user,
            }],
            temperature: 0.7,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 64,
            lora_adapter: None,
            effort: Some("low".into()),
        };

        let call_context = CallContext {
            stage: "Outlining".to_string(),
            module: "title_generation".to_string(),
        };

        let response = self.harness.complete(&request, &call_context).await?;
        let json_text = extract_json_object(&response.text).unwrap_or(&response.text);
        let value: serde_json::Value = serde_json::from_str(json_text).map_err(|e| {
            HollerError::Pipeline(format!("title generation returned unparseable JSON: {}", e))
        })?;
        let title = value
            .get("title")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().trim_matches('"').to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| HollerError::Pipeline("title generation: empty title field".into()))?;

        // Defensive cap — even if the model ignores the 2-6 word rule,
        // never emit a "title" longer than 80 chars (the same cap the
        // submission packet defends against).
        if title.chars().count() > 80 {
            return Err(HollerError::Pipeline(format!(
                "title generation: oversized title ({} chars)",
                title.chars().count()
            )));
        }
        Ok(title)
    }

    /// Generate N premise candidates and select the best.
    async fn generate_premise(&self, prompt: &str) -> Result<String, HollerError> {
        let request = CompletionRequest {
            model: self.author_model.clone(),
            system_prompt: Some(outlining::premise_system_for(crate::frames::for_id(
                self.frame,
            ))),
            messages: vec![Message {
                role: Role::User,
                content: format!(
                    "Generate a story premise inspired by this seed idea. \
                     Do NOT analyze or critique the seed -- write a NEW premise \
                     (person, want, complication) in 2-3 sentences.\n\nSeed: {}",
                    prompt
                ),
            }],
            temperature: 0.9,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 256,
            lora_adapter: None,
            effort: Some("high".into()),
        };

        let call_context = CallContext {
            stage: "Outlining".to_string(),
            module: "premise_generation".to_string(),
        };

        let result = self
            .loom
            .weave(
                &request,
                self.outline_candidates,
                outlining::premise_selection_context_for(crate::frames::for_id(self.frame)),
                &call_context,
            )
            .await?;

        Ok(result.selected)
    }

    /// Develop the outline and run PlotCheck; re-prompt on failure up
    /// to `plot_check_retries` times. Each retry injects the validator
    /// failure messages into the outline-development user message.
    async fn develop_outline_with_plot_check(
        &self,
        premise: &str,
        target_length: u32,
        registers: &[String],
        scaffold: &crate::types::PlotScaffold,
    ) -> Result<StoryMap, HollerError> {
        use crate::integration::plot_check;

        let mut retry_context = String::new();
        let max_attempts = self.plot_check_retries + 1;

        for attempt in 0..max_attempts {
            info!(
                attempt = attempt + 1,
                max_attempts, "outline development attempt"
            );

            let outline_json = self
                .develop_outline(
                    premise,
                    target_length,
                    registers,
                    Some(scaffold),
                    &retry_context,
                )
                .await?;

            let mut story_map = parse_story_map(&outline_json, premise, target_length, registers)?;
            // Attach scaffold before PlotCheck runs (forced_choice validator
            // needs it).
            story_map.plot_scaffold = Some(scaffold.clone());

            let outcome = plot_check::run_plot_check(
                &story_map,
                Arc::clone(&self.harness),
                &self.judge_model,
            )
            .await?;

            if outcome.passed {
                info!(attempt = attempt + 1, "PlotCheck passed");
                return Ok(story_map);
            }

            warn!(
                attempt = attempt + 1,
                failures = outcome.failures.len(),
                "PlotCheck failed"
            );
            for f in &outcome.failures {
                warn!(validator = f.validator, message = %f.message, "PlotCheck failure");
            }

            if attempt + 1 >= max_attempts {
                // Budget exhausted. Return the last map with a warning
                // rather than failing the pipeline — PlotCoherence will
                // catch issues post-draft and the user can still evaluate.
                warn!(
                    "PlotCheck retry budget exhausted; proceeding with last outline \
                     and flagging issues for PlotCoherence"
                );
                return Ok(story_map);
            }

            // Build retry context: include the failure messages so the
            // next develop_outline call has specific scaffolding to
            // correct against.
            retry_context = outcome.retry_message();
        }

        // Unreachable: loop always returns.
        Err(HollerError::Pipeline(
            "outline development loop exited unexpectedly".to_string(),
        ))
    }

    /// Develop a premise into a full outline with characters, scenes, threads, motifs.
    /// When `scaffold` is Some, its fields are injected as frozen-context
    /// prefix so the outline populates matching character and scene fields.
    /// `retry_context` is appended to the user message on retry attempts.
    async fn develop_outline(
        &self,
        premise: &str,
        target_length: u32,
        registers: &[String],
        scaffold: Option<&crate::types::PlotScaffold>,
        retry_context: &str,
    ) -> Result<String, HollerError> {
        // Derive scene/paragraph budget from target word count.
        // ~150 words per paragraph is a reasonable estimate for literary fiction.
        let total_paragraphs = (target_length / 150).max(3);
        let max_scenes = (total_paragraphs / 2).clamp(1, 12);

        // Build optional constraint sections
        let mut optional_sections = String::new();

        // Narrative requirements (always present)
        optional_sections.push_str(outlining::NARRATIVE_REQUIREMENTS);

        // Pacing profile constraint (when available)
        if let Some(ref profile) = self.pacing_profile {
            optional_sections.push_str("\nPACING GUIDE:\n");
            for target in &profile.targets {
                optional_sections.push_str(&format!(
                    "At position {:.0}%: sentence length ~{:.0} words, \
                     vocabulary richness ~{:.2}, complexity ~{:.1}\n",
                    target.normalized_position * 100.0,
                    target.sentence_length,
                    target.vocabulary_richness,
                    target.syntactic_complexity,
                ));
            }
            optional_sections.push_str(
                "Assign scene registers and paragraph counts to approximate this pacing shape.\n",
            );
        }

        // Beat template constraint (when available)
        if let Some(ref template) = self.beat_template {
            optional_sections.push_str("\nNARRATIVE BEATS:\n");
            for beat in &template.beats {
                optional_sections.push_str(&format!(
                    "- {:?} at ~{:.0}%: {}\n",
                    beat.beat_type,
                    beat.normalized_position * 100.0,
                    beat.description,
                ));
            }
            optional_sections.push_str(
                "Plan scenes so each beat lands in a specific scene/paragraph.\n\
                 Include a \"beats\" array in your JSON: \
                 [{{\"beat_type\": \"...\", \"scene_index\": <0-idx>, \"description\": \"...\"}}]\n"
            );
        }

        let scaffold_section = scaffold
            .map(outlining::format_scaffold_section)
            .unwrap_or_default();

        let system_prompt = outlining::outline_system_prompt(
            target_length,
            total_paragraphs,
            max_scenes,
            &optional_sections,
            &registers.join(", "),
            &scaffold_section,
        );

        let user_content = if retry_context.trim().is_empty() {
            format!("Premise: {}", premise)
        } else {
            format!(
                "Premise: {}\n\n\
                 The previous outline failed plot-structure validation. Fix each \
                 of the following failures in the new outline. Do not preserve \
                 the failing structure.\n\n{}",
                premise, retry_context
            )
        };

        let request = CompletionRequest {
            model: self.author_model.clone(),
            system_prompt: Some(system_prompt),
            messages: vec![Message {
                role: Role::User,
                content: user_content,
            }],
            temperature: 0.5,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 8192,
            lora_adapter: None,
            effort: Some("high".into()),
        };

        let call_context = CallContext {
            stage: "Outlining".to_string(),
            module: "outline_development".to_string(),
        };

        let response = self.harness.complete(&request, &call_context).await?;
        Ok(response.text)
    }
}

/// Parse Opus's JSON outline into a StoryMap with proper IDs.
pub fn parse_story_map(
    json_text: &str,
    premise: &str,
    target_length: u32,
    registers: &[String],
) -> Result<StoryMap, HollerError> {
    let text = extract_json_object(json_text).unwrap_or(json_text);
    let value: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| HollerError::Pipeline(format!("could not parse story outline: {}", e)))?;

    let structural_authors = value
        .get("structural_authors")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    // Parse characters, building a name->id map
    let mut characters = Vec::new();
    let mut char_name_to_id: std::collections::HashMap<String, CharacterId> =
        std::collections::HashMap::new();

    if let Some(chars) = value.get("characters").and_then(|v| v.as_array()) {
        for c in chars {
            let name = c
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown")
                .to_string();
            let id = CharacterId::new();
            char_name_to_id.insert(name.clone(), id.clone());

            let role = parse_character_role(c.get("role").and_then(|v| v.as_str()));

            characters.push(Character {
                id,
                name,
                history: c
                    .get("history")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                personality: c
                    .get("personality")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                speech_patterns: c
                    .get("speech_patterns")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                mentions: c
                    .get("mentions")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default(),
                avoids: c
                    .get("avoids")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default(),
                relationships: c
                    .get("relationships")
                    .and_then(|v| v.as_object())
                    .map(|obj| {
                        obj.iter()
                            .filter_map(|(k, v)| {
                                let cid = char_name_to_id.get(k)?.clone();
                                let rel = v.as_str()?.to_string();
                                Some((cid, rel))
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
                role,
                desire_surface: c
                    .get("desire_surface")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                plan: c
                    .get("plan")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                misbelief: c
                    .get("misbelief")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                need_buried: c
                    .get("need_buried")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                ghost: c
                    .get("ghost")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                collision: c
                    .get("collision")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                incompatibility: c
                    .get("incompatibility")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                foil_of: c.get("foil_of").and_then(|v| v.as_str()).map(String::from),
                foil_pressure: c
                    .get("foil_pressure")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                foil_divergence: c
                    .get("foil_divergence")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
            });
        }
    }

    // Parse scenes
    let mut scenes = Vec::new();
    let mut scene_ids: Vec<SceneId> = Vec::new();

    if let Some(scene_arr) = value.get("scenes").and_then(|v| v.as_array()) {
        for s in scene_arr.iter() {
            let id = SceneId::new();
            scene_ids.push(id.clone());

            let char_names: Vec<String> = s
                .get("characters_present")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();

            let characters_present: Vec<CharacterId> = char_names
                .iter()
                .filter_map(|name| char_name_to_id.get(name).cloned())
                .collect();

            scenes.push(Scene {
                id,
                summary: s
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                purpose: s
                    .get("purpose")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                register: {
                    let raw = s.get("register").and_then(|v| v.as_str()).unwrap_or("");
                    // Clamp to a valid register name. If the model invented a name,
                    // find the closest match or fall back to the first register.
                    if !raw.is_empty() && registers.contains(&raw.to_string()) {
                        raw.to_string()
                    } else {
                        let fallback = registers.first().map(|s| s.as_str()).unwrap_or("default");
                        if !raw.is_empty() {
                            tracing::warn!(
                                scene_register = raw,
                                fallback = fallback,
                                "scene register not in trained set, clamping"
                            );
                        }
                        fallback.to_string()
                    }
                },
                characters_present,
                foreshadowing_plants: Vec::new(), // filled after threads parsed
                foreshadowing_payoffs: Vec::new(),
                motifs: Vec::new(), // filled after motifs parsed
                emotional_target: s
                    .get("emotional_target")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                precedes: None, // filled below
                estimated_paragraphs: s
                    .get("estimated_paragraphs")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(5) as u32,
                goal: s
                    .get("goal")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                conflict: s
                    .get("conflict")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                disaster: s
                    .get("disaster")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                causal_connector: parse_causal_connector(
                    s.get("causal_connector").and_then(|v| v.as_str()),
                ),
                scene_role: parse_scene_role(s.get("scene_role").and_then(|v| v.as_str())),
                reaction: s
                    .get("reaction")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                dilemma: s
                    .get("dilemma")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                decision: s
                    .get("decision")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                cross_cuts_to: None, // filled after all scenes parsed
                stakes_delta: s
                    .get("stakes_delta")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                required_outcomes: s
                    .get("required_outcomes")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default(),
            });
        }
    }

    // Set precedes chain
    for i in 0..scenes.len().saturating_sub(1) {
        scenes[i].precedes = Some(scene_ids[i + 1].clone());
    }

    // Parse threads
    let mut threads = Vec::new();
    if let Some(thread_arr) = value.get("threads").and_then(|v| v.as_array()) {
        for t in thread_arr {
            let tid = ThreadId::new();

            let planted_idx = t
                .get("planted_in_scene")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let planted_in = scene_ids
                .get(planted_idx)
                .cloned()
                .unwrap_or_else(SceneId::new);

            let echoed_in: Vec<SceneId> = t
                .get("echoed_in_scenes")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| {
                            let idx = v.as_u64()? as usize;
                            scene_ids.get(idx).cloned()
                        })
                        .collect()
                })
                .unwrap_or_default();

            let paid_off_in = t
                .get("paid_off_in_scene")
                .and_then(|v| v.as_u64())
                .and_then(|idx| scene_ids.get(idx as usize).cloned());

            // Update scene foreshadowing references
            if let Some(scene) = scenes.iter_mut().find(|s| s.id == planted_in) {
                scene.foreshadowing_plants.push(tid.clone());
            }
            if let Some(ref paid_scene_id) = paid_off_in
                && let Some(scene) = scenes.iter_mut().find(|s| &s.id == paid_scene_id)
            {
                scene.foreshadowing_payoffs.push(tid.clone());
            }

            threads.push(Thread {
                id: tid,
                description: t
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                planted_in,
                echoed_in,
                paid_off_in,
            });
        }
    }

    // Parse motifs
    let mut motifs = Vec::new();
    if let Some(motif_arr) = value.get("motifs").and_then(|v| v.as_array()) {
        for m in motif_arr {
            let mid = MotifId::new();

            let appearances: Vec<SceneId> = m
                .get("appears_in_scenes")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| {
                            let idx = v.as_u64()? as usize;
                            scene_ids.get(idx).cloned()
                        })
                        .collect()
                })
                .unwrap_or_default();

            // Update scene motif references
            for scene_id in &appearances {
                if let Some(scene) = scenes.iter_mut().find(|s| &s.id == scene_id) {
                    scene.motifs.push(mid.clone());
                }
            }

            motifs.push(Motif {
                id: mid,
                description: m
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                appearances,
            });
        }
    }

    // Parse narrative schema fields
    let desire = value
        .get("desire")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let obstacle = value
        .get("obstacle")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let stakes = value
        .get("stakes")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let desire_type = value
        .get("desire_type")
        .and_then(|v| v.as_str())
        .map(|s| match s {
            "Relief" => DesireType::Relief,
            "Knowledge" => DesireType::Knowledge,
            "Being" => DesireType::Being,
            _ => DesireType::Acquisition,
        })
        .unwrap_or_default();

    // Validate narrative schema: desire, obstacle, stakes must be non-empty
    if desire.is_empty() || obstacle.is_empty() || stakes.is_empty() {
        tracing::warn!(
            desire_empty = desire.is_empty(),
            obstacle_empty = obstacle.is_empty(),
            stakes_empty = stakes.is_empty(),
            "outline missing narrative schema fields; story may lack forward motion"
        );
    }

    // Parse beats (optional, present when beat template was provided)
    let mut beats = Vec::new();
    if let Some(beat_arr) = value.get("beats").and_then(|v| v.as_array()) {
        for b in beat_arr {
            let beat_type_str = b.get("beat_type").and_then(|v| v.as_str()).unwrap_or("");
            let beat_type = match beat_type_str {
                "CharacterIntroduced" => BeatType::CharacterIntroduced,
                "DesireEstablished" => BeatType::DesireEstablished,
                "ObstacleEncountered" => BeatType::ObstacleEncountered,
                "AttemptAndFailure" => BeatType::AttemptAndFailure,
                "Reversal" => BeatType::Reversal,
                "Escalation" => BeatType::Escalation,
                "Climax" => BeatType::Climax,
                "Aftermath" => BeatType::Aftermath,
                "Recognition" => BeatType::Recognition,
                "Deepening" => BeatType::Deepening,
                "Recursion" => BeatType::Recursion,
                "Intensification" => BeatType::Intensification,
                "Dissolution" => BeatType::Dissolution,
                _ => continue, // skip unrecognized beat types
            };

            let scene_idx = b.get("scene_index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let total_scenes = scenes.len().max(1) as f32;
            let normalized_position = scene_idx as f32 / total_scenes;

            beats.push(Beat {
                beat_type,
                normalized_position,
                description: b
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                layer: BeatLayer::default(),
            });
        }
    }

    // Derive title from premise (first sentence or first N words)
    let title = premise
        .split('.')
        .next()
        .unwrap_or(premise)
        .trim()
        .to_string();

    // Parse optional PlotScaffold (populated by PlotDesign stage; absent
    // from legacy story_map.ron files).
    let plot_scaffold = parse_plot_scaffold(&value);

    // Post-parse normalization: clamp Resolution scene paragraph allocation.
    // The LLM sometimes allocates 3-5 paragraphs to the Resolution, which gives
    // the drafter room to generate an explanatory coda after the climactic action.
    // Two paragraphs is the maximum useful allocation: the climactic aftermath
    // plus at most one paragraph of consequence. A third paragraph is always gloss.
    const RESOLUTION_MAX_PARAGRAPHS: u32 = 2;
    for scene in scenes.iter_mut() {
        if scene.scene_role == SceneRole::Resolution
            && scene.estimated_paragraphs > RESOLUTION_MAX_PARAGRAPHS
        {
            warn!(
                llm_value = scene.estimated_paragraphs,
                cap = RESOLUTION_MAX_PARAGRAPHS,
                summary = %scene.summary,
                "Resolution scene paragraph allocation exceeds cap; clamping to avoid coda budget"
            );
            scene.estimated_paragraphs = RESOLUTION_MAX_PARAGRAPHS;
        }
    }

    // Post-parse normalization: reserve disproportionate budget for the Climax.
    // The drafter consistently runs out of word budget before the Climax scene
    // gets its full dramatization, ending stories at "preparation + decision +
    // monologue" instead of at the irreversible physical act. Force the Climax
    // scene to receive at least 1.5x the average non-spine paragraph count.
    let avg_non_climax: f64 = {
        let counts: Vec<u32> = scenes
            .iter()
            .filter(|s| s.scene_role != SceneRole::Climax)
            .map(|s| s.estimated_paragraphs)
            .collect();
        if counts.is_empty() {
            4.0
        } else {
            counts.iter().map(|&c| c as f64).sum::<f64>() / counts.len() as f64
        }
    };
    let climax_floor = ((avg_non_climax * 1.5).ceil() as u32).max(4);
    for scene in scenes.iter_mut() {
        if scene.scene_role == SceneRole::Climax && scene.estimated_paragraphs < climax_floor {
            warn!(
                llm_value = scene.estimated_paragraphs,
                floor = climax_floor,
                summary = %scene.summary,
                "Climax scene allocation below floor; raising to ensure the action lands"
            );
            scene.estimated_paragraphs = climax_floor;
        }
    }

    // Post-parse validation: warn (do not fail) on structural gaps.
    let has_spine_scenes = scenes.iter().any(|s| {
        matches!(
            s.scene_role,
            SceneRole::Complication
                | SceneRole::Midpoint
                | SceneRole::Crisis
                | SceneRole::Climax
                | SceneRole::Resolution
        )
    });
    if has_spine_scenes {
        for scene in &scenes {
            if scene.scene_role == SceneRole::Unassigned {
                warn!(
                    summary = %scene.summary,
                    "scene has Unassigned scene_role while spine scenes are present; \
                     outliner may have failed to assign a structural role"
                );
            }
            let is_spine_critical = matches!(
                scene.scene_role,
                SceneRole::Complication
                    | SceneRole::Midpoint
                    | SceneRole::Crisis
                    | SceneRole::Climax
            );
            if is_spine_critical && scene.stakes_delta.is_empty() {
                warn!(
                    scene_role = ?scene.scene_role,
                    summary = %scene.summary,
                    "spine-critical scene has empty stakes_delta; stakes escalation will be unverifiable"
                );
            }
        }
    }
    if let Some(ref scaffold) = plot_scaffold
        && scaffold.irreversibility_test.is_empty()
    {
        warn!(
            "plot_scaffold present but irreversibility_test is empty; \
                 climax action has not been operationalized"
        );
    }

    // Post-parse validation: warn when a Foil character's introduction scene
    // has empty required_outcomes. First-appearance is determined by the first
    // scene whose characters_present contains the foil's CharacterId.
    {
        let foil_ids: Vec<(CharacterId, String)> = characters
            .iter()
            .filter(|c| c.role == CharacterRole::Foil)
            .map(|c| (c.id.clone(), c.name.clone()))
            .collect();

        for (foil_id, foil_name) in &foil_ids {
            // Find the first scene that introduces this foil character.
            let intro = scenes
                .iter()
                .enumerate()
                .find(|(_, s)| s.characters_present.contains(foil_id));

            if let Some((scene_idx, intro_scene)) = intro
                && intro_scene.required_outcomes.is_empty()
            {
                warn!(
                    scene_index = scene_idx,
                    foil_name = %foil_name,
                    "foil character introduction scene has empty required_outcomes; \
                     scene may introduce the foil without establishing what they will say or do"
                );
            }
        }
    }

    Ok(StoryMap {
        metadata: StoryMetadata {
            title,
            premise: premise.to_string(),
            target_length,
            registers: registers.to_vec(),
            structural_authors,
            disposable_ending_count: 2,
            desire,
            obstacle,
            stakes,
            desire_type,
        },
        characters,
        scenes,
        threads,
        motifs,
        beats,
        plot_scaffold,
    })
}

fn parse_character_role(s: Option<&str>) -> CharacterRole {
    match s.unwrap_or("").to_lowercase().as_str() {
        "protagonist" => CharacterRole::Protagonist,
        "antagonist" => CharacterRole::Antagonist,
        "impactcharacter" | "impact_character" | "impact character" => {
            CharacterRole::ImpactCharacter
        }
        "relational" => CharacterRole::Relational,
        "foil" => CharacterRole::Foil,
        _ => CharacterRole::Ambient,
    }
}

fn parse_causal_connector(s: Option<&str>) -> Option<CausalConnector> {
    match s?.to_lowercase().as_str() {
        "therefore" => Some(CausalConnector::Therefore),
        "but" => Some(CausalConnector::But),
        _ => None,
    }
}

fn parse_scene_role(s: Option<&str>) -> SceneRole {
    match s.unwrap_or("").to_lowercase().as_str() {
        "inciting" | "inciting_incident" => SceneRole::Inciting,
        "complication" | "progressive_complication" => SceneRole::Complication,
        "midpoint" => SceneRole::Midpoint,
        "crisis" => SceneRole::Crisis,
        "climax" => SceneRole::Climax,
        "resolution" => SceneRole::Resolution,
        _ => SceneRole::Unassigned,
    }
}

fn parse_plot_scaffold(value: &serde_json::Value) -> Option<crate::types::PlotScaffold> {
    use crate::types::{PlotScaffold, SpineNode};

    let obj = value.get("plot_scaffold")?.as_object()?;

    let controlling_idea = obj
        .get("controlling_idea")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let forced_choice = obj
        .get("forced_choice")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let antagonist_name = obj
        .get("antagonist_name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let antagonist_incompatibility = obj
        .get("antagonist_incompatibility")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let protagonist_name = obj
        .get("protagonist_name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let protagonist_misbelief = obj
        .get("protagonist_misbelief")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let causal_spine: Vec<SpineNode> = obj
        .get("causal_spine")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|n| {
                    let role = parse_scene_role(n.get("role").and_then(|v| v.as_str()));
                    let summary = n
                        .get("summary")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let causal_connector_to_next = parse_causal_connector(
                        n.get("causal_connector_to_next").and_then(|v| v.as_str()),
                    );
                    SpineNode {
                        role,
                        summary,
                        causal_connector_to_next,
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    if controlling_idea.is_empty() && forced_choice.is_empty() && causal_spine.is_empty() {
        // No usable content. Return None rather than an empty scaffold.
        return None;
    }

    let irreversibility_test = obj
        .get("irreversibility_test")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Some(PlotScaffold {
        controlling_idea,
        forced_choice,
        antagonist_name,
        antagonist_incompatibility,
        protagonist_name,
        protagonist_misbelief,
        causal_spine,
        irreversibility_test,
    })
}
