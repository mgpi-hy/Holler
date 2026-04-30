//! Pitch classifier. Reads a TZ-style single-sentence pitch and decides
//! which genre frame fits best. Single Sonnet call. Output JSON is
//! persisted to `runs/{project}/frame_decision.json` so resume runs reuse
//! the decision rather than re-classifying.
//!
//! # frame_decision.json schema
//!
//! ```json
//! {
//!   "primary_frame":       "action_procedural" | "sci_fi" | ...,
//!   "tonal_target":        "<short phrase: noir / contemplative / dread / etc.>",
//!   "plot_engine":         "<short phrase: red_harvest / mechanism_unfolds / chase / discovery>",
//!   "setting_specificity": "<describes what the pitch specifies vs what the system fills in>",
//!   "confidence":          <0.0–1.0>,
//!   "fallback_frame":      "action_procedural" | "sci_fi" | ...,
//!   "pitch":               "<the source pitch, persisted for audit>"
//! }
//! ```
//!
//! `confidence < 0.6` → `resolved()` returns `fallback_frame` instead of
//! `primary_frame`. The fallback is always `action_procedural` unless the LLM
//! explicitly suggests otherwise (which it rarely does).

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use tracing::{info, warn};

use super::FrameId;
use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::types::ModelId;

/// The classifier's output, persisted to `frame_decision.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrameDecision {
    pub primary_frame: FrameId,
    pub tonal_target: String,
    pub plot_engine: String,
    pub setting_specificity: String,
    pub confidence: f64,
    pub fallback_frame: FrameId,
    /// Source pitch the classifier was run on. Persisted for audit.
    pub pitch: String,
}

impl FrameDecision {
    /// Confidence threshold below which the resolver falls back to `fallback_frame`.
    pub const CONFIDENCE_THRESHOLD: f64 = 0.6;

    /// Returns the `FrameId` to actually use, applying the confidence threshold.
    ///
    /// When `confidence < CONFIDENCE_THRESHOLD` the pitch doesn't fit the
    /// primary frame clearly enough, so we fall back to the safer choice.
    pub fn resolved(&self) -> FrameId {
        if self.confidence < Self::CONFIDENCE_THRESHOLD {
            self.fallback_frame
        } else {
            self.primary_frame
        }
    }
}

// ---------------------------------------------------------------------------
// Classifier system prompt
// ---------------------------------------------------------------------------

const SYSTEM: &str = "\
You classify a single-sentence story pitch into one of FOURTEEN genre frames the \
HOLLER pipeline supports. Read the pitch literally. Decide which frame the \
pitch fits best — the frame the pipeline will use to generate the story.\n\n\
FRAMES:\n\n\
1. **action_procedural** — action-procedural noir-SF. Smart competent operator, \
corpo/criminal/institutional setting, chases/fights/infiltrations/extractions, \
climax=PHYSICAL ACT, multi-faction Red Harvest engine. Pick when pitch \
suggests action, pursuit, physical danger, competent operator.\n\n\
2. **sci_fi** — Hard-SF, mechanism-as-story. Mechanism IS the story. \
Researcher/observer/theorist encountering phenomenon. Climax = RECOGNITION \
of the mechanism resolving. Pick when pitch is conceptual, ideas-driven, \
focused on a single phenomenon to UNDERSTAND.\n\n\
3. **cosmic_horror_weird** — Weird-fiction / cosmic-horror / quiet-horror. \
Protagonist encounters UNKNOWABLE that cannot be solved or defeated. \
Climax = RECOGNITION of its scale/wrongness/indifference. Pick when pitch \
suggests an inexplicable place/entity and a competent investigator whose \
work reveals something inhuman, with no possibility of solving it.\n\n\
4. **detective_procedural** — Noir / tradecraft / literary-procedural \
grounded investigation. Protagonist's JOB is investigation, case is \
human-scale, climax = QUIETER CONFRONTATION (room, two people, naming \
the fact). Pick when pitch suggests investigation, investigator-by-trade, \
institutional setting, and a case-shaped mystery (NOT conspiracy thriller).\n\n\
5. **speculative_literary** — Literary-speculative / Omelas-shape \
moral-counterfactual. ONE speculative counterfactual creates a moral \
situation; climax = MORAL PIVOT (cost named, deliberate response). Pick \
when pitch suggests a single world-bending counterfactual setting up a \
moral tension.\n\n\
6. **heist_caper** — Ocean's Eleven / Inception / Italian Job / Leverage \
shape. Team or range-capable solo operator executes plan to acquire/extract \
specific target. Climax = GAMBIT LANDS (plan + twist + adaptive move). \
Pick when pitch suggests a plan against a specific operational obstacle \
to acquire something concrete.\n\n\
7. **time_loop_puzzle** — Groundhog Day / Edge of Tomorrow / Russian Doll \
shape. Protagonist relives a specific interval; climax = derives the \
loop's RULE and acts on it. Pick when pitch involves repetition, \
iteration, or a derivable temporal mechanism.\n\n\
8. **first_contact** — Encounter with genuinely-OTHER intelligence. \
Climax = PARTIAL COMMUNICATION (specific signal crosses, asymmetric \
comprehension). Pick when pitch involves alien/non-human/genuinely-other \
intelligence and the story is about contact, not combat.\n\n\
9. **folk_horror** — Wicker Man / Midsommar / The Witch shape. Outsider \
arrives at rural/communal setting with its own ritual/practice; climax = \
RECOGNITION of what the community has always been and the protagonist's \
specific role in it. Pick when pitch involves a remote / rural / \
communal / agricultural setting with old practices and an outsider \
protagonist.\n\n\
10. **espionage_thriller** — Tradecraft-procedural espionage. \
Intelligence-work protagonist; specific operation; climax = HANDLER \
REVEAL (operational-specific reveal of who has been running whom, met \
with quiet devastating response). Pick when pitch involves intelligence \
agencies, tradecraft, defectors, asset-handling, or operational \
discrepancies — and is NOT Bond-style action.\n\n\
11. **legal_thriller** — legal procedural thriller. Case, hearing, filing, \
witness, discovery, or record pressure. Climax = a specific fact becomes \
binding on the record. Pick when pitch involves lawyers, courts, agencies, \
depositions, evidence, regulatory procedure, or legal deadlines.\n\n\
12. **gothic_romance** — enclosed-house / inheritance / charged intimacy \
gothic. Climax = revelation of the secret that changes the emotional terms \
of the house or bond. Pick when pitch involves estates, households, locked \
histories, desire, inheritance, taboo, or atmospheric enclosure.\n\n\
13. **survival_adventure** — competence-under-environmental-pressure. \
Landscape/vessel, scarcity, weather, injury, failing equipment. Climax = \
physical survival act using established skill/tool/terrain knowledge.\n\n\
14. **social_satire** — institutional/social satire. Absurd rule, metric, \
committee, school, platform, market, status game. Climax = exploit, refusal, \
or exposure of the system's logic.\n\n\
OUTPUT a single JSON object:\n\
{\n\
  \"primary_frame\": one of the fourteen frame names,\n\
  \"tonal_target\": \"<short phrase>\",\n\
  \"plot_engine\": \"<short phrase>\",\n\
  \"setting_specificity\": \"<short phrase describing what pitch specifies vs system fills in>\",\n\
  \"confidence\": <0.0-1.0 float>,\n\
  \"fallback_frame\": one of the fourteen frame names\n\
}\n\n\
HEURISTICS:\n\
- chase/fight/extract/steal/pursuit/smuggle/corpo + ACTION climax → action_procedural (unless explicitly heist-shaped — see below)\n\
- discovers/realizes/proves/understands/phenomenon/mechanism/anomaly + scientist or specialist → sci_fi\n\
- ancient/abandoned/remote/weird/wrong/locals avoid + investigator + UNSOLVABLE thing → cosmic_horror_weird\n\
- detective/inspector/case/suspect/file + human-scale mystery → detective_procedural (NOT conspiracy thriller)\n\
- ONE alteration-of-world + moral consequence + protagonist responding to cost → speculative_literary\n\
- team/plan/target/heist/steal/acquire + execution-against-obstacle + cool tone → heist_caper\n\
- relives/repeats/loop/wakes-again/keeps-happening + iteration → time_loop_puzzle\n\
- alien/non-human/other-intelligence/non-conscious + contact-not-combat → first_contact\n\
- rural/island/commune/parish/festival + outsider arrives + ancient practice → folk_horror\n\
- spy/agent/case officer/asset/defector/intelligence + operational anomaly + tradecraft tone → espionage_thriller (NOT bond-style action)\n\n\
- lawyer/court/deposition/filing/evidence/regulatory deadline + record-changing climax → legal_thriller\n\
- mansion/estate/household/inheritance/locked room/charged intimacy + revelation → gothic_romance\n\
- wilderness/sea/arctic/desert/spacecraft + scarce resources + embodied competence → survival_adventure\n\
- committee/platform/school/company/status game/metric absurdity + institutional joke → social_satire\n\n\
DISAMBIGUATION RULES:\n\
- Cosmic-horror-trappings + SOLVABLE mechanism → sci_fi, not cosmic_horror_weird (cosmic horror requires the unknown to remain unknowable)\n\
- Investigation trappings + conspiracy-at-the-top → action_procedural or espionage_thriller, not detective_procedural\n\
- Heist with primary climax = chase escape → action_procedural, not heist_caper (heist climax IS the gambit)\n\
- Time-loop with primary climax = chase or fight → action_procedural, not time_loop_puzzle\n\
- Spy thriller with Bond-style action → action_procedural, not espionage_thriller (espionage is grounded and quiet)\n\
- Folk-horror with explicit demon to defeat → cosmic_horror_weird or action_procedural, not folk_horror (folk horror is recognition, not exorcism)\n\
- Speculative element used as window-dressing for literary family-drama → REJECT speculative_literary; pick whatever genre fits the underlying shape, low confidence\n\
- AI/ML systems as premise OBJECT → usually sci_fi or low-confidence action_procedural; explicitly NOT first_contact unless the AI is genuinely-OTHER intelligence (rare)\n\
- Pitch that doesn't fit ANY cleanly → confidence < 0.6, primary pick anyway, fallback = action_procedural (most battle-tested)\n\n\
Output ONLY the JSON object. No commentary.";

// ---------------------------------------------------------------------------
// Main classification function
// ---------------------------------------------------------------------------

/// Classify a TZ-style pitch into a `FrameDecision` via a single Sonnet call.
///
/// Low temperature (0.1) keeps results deterministic across runs. On success,
/// emits an `info!` log with the resolved frame and confidence. Unknown
/// `primary_frame` strings default to `BebopRatfic` with a `warn!`.
pub async fn classify_pitch(
    pitch: &str,
    harness: Arc<Harness>,
    model: &ModelId,
) -> Result<FrameDecision, HollerError> {
    let request = CompletionRequest {
        model: model.clone(),
        system_prompt: Some(SYSTEM.to_string()),
        messages: vec![Message {
            role: Role::User,
            content: format!("Pitch: {pitch}"),
        }],
        temperature: 0.1,
        top_k: None,
        top_p: None,
        repetition_penalty: None,
        max_tokens: 512,
        lora_adapter: None,
        effort: Some("medium".into()),
    };

    let call_context = CallContext {
        stage: "Outlining".to_string(),
        module: "frame_classifier".to_string(),
    };

    let response = harness.complete(&request, &call_context).await?;
    let text = response.text.trim();
    let json_text = extract_json_object(text).unwrap_or(text);

    // Intermediate struct to deserialise raw strings before converting to FrameId.
    #[derive(Deserialize)]
    struct Raw {
        primary_frame: String,
        #[serde(default)]
        tonal_target: String,
        #[serde(default)]
        plot_engine: String,
        #[serde(default)]
        setting_specificity: String,
        #[serde(default = "default_confidence")]
        confidence: f64,
        #[serde(default = "default_fallback")]
        fallback_frame: String,
    }
    fn default_confidence() -> f64 {
        0.5
    }
    fn default_fallback() -> String {
            "action_procedural".to_string()
    }

    let raw: Raw = serde_json::from_str(json_text).map_err(|e| {
        HollerError::Pipeline(format!("classifier JSON parse failed: {e}; text: {text}"))
    })?;

    let primary = FrameId::from_str(&raw.primary_frame).unwrap_or_else(|| {
        warn!(
            value = %raw.primary_frame,
            "unknown primary_frame value from classifier, defaulting to BebopRatfic"
        );
        FrameId::BebopRatfic
    });
    let fallback = FrameId::from_str(&raw.fallback_frame).unwrap_or(FrameId::BebopRatfic);

    let decision = FrameDecision {
        primary_frame: primary,
        tonal_target: raw.tonal_target,
        plot_engine: raw.plot_engine,
        setting_specificity: raw.setting_specificity,
        confidence: raw.confidence.clamp(0.0, 1.0),
        fallback_frame: fallback,
        pitch: pitch.to_string(),
    };

    info!(
        primary = ?decision.primary_frame,
        confidence = decision.confidence,
        resolved = ?decision.resolved(),
        "frame classified"
    );

    Ok(decision)
}

// ---------------------------------------------------------------------------
// Resume-aware wrapper for use from the pipeline runner
// ---------------------------------------------------------------------------

/// Resolve the `FrameId` for a run, with resume support and CLI-override bypass.
///
/// # Logic
///
/// 1. If `frame_override` is `Some`, return it immediately — the operator
///    explicitly chose a frame via `--frame`; skip classification.
/// 2. If `{project_dir}/frame_decision.json` already exists, load and return
///    `decision.resolved()` — resume run, don't re-classify.
/// 3. Otherwise classify `pitch` via a single Sonnet call, persist the result
///    to `{project_dir}/frame_decision.json`, and return `decision.resolved()`.
///
/// # Where to call this
///
/// Call this from `integration/runner.rs` inside `PipelineRunner::run_outlining`
/// BEFORE the `Outliner::generate_outline` call, using
/// `orchestrator.project_dir()` as `project_dir` and `run_config.premise_prompt`
/// as `pitch` until a dedicated `run_config.pitch` field is added:
///
/// ```ignore
/// let frame = resolve_frame_for_run(
///     &run_config.premise_prompt,
///     orchestrator.project_dir(),
///     None, // run_config.frame when that field exists
///     Arc::clone(&self.harness),
///     &config.models.author,
/// ).await?;
/// // pass `frame` down to outliner / downstream stages
/// ```
pub async fn resolve_frame_for_run(
    pitch: &str,
    project_dir: &Path,
    frame_override: Option<FrameId>,
    harness: Arc<Harness>,
    model: &ModelId,
) -> Result<FrameId, HollerError> {
    // 1. CLI override — skip classification entirely.
    if let Some(id) = frame_override {
        info!(frame = ?id, "frame override set; skipping classifier");
        return Ok(id);
    }

    // 2. Resume case — load existing decision from disk.
    let decision_path = project_dir.join("frame_decision.json");
    if decision_path.exists() {
        let raw = std::fs::read_to_string(&decision_path)
            .map_err(|e| HollerError::Pipeline(format!("reading frame_decision.json: {e}")))?;
        let decision: FrameDecision = serde_json::from_str(&raw)
            .map_err(|e| HollerError::Pipeline(format!("parsing frame_decision.json: {e}")))?;
        info!(
            frame = ?decision.resolved(),
            confidence = decision.confidence,
            "loaded existing frame_decision.json (resume run)"
        );
        return Ok(decision.resolved());
    }

    // 3. First run — classify and persist.
    let decision = classify_pitch(pitch, harness, model).await?;
    let json = serde_json::to_string_pretty(&decision)
        .map_err(|e| HollerError::Pipeline(format!("serialising frame_decision: {e}")))?;

    // Atomic write: write to .tmp, then rename, consistent with the ledger pattern.
    let tmp_path = decision_path.with_extension("json.tmp");
    std::fs::write(&tmp_path, &json)
        .map_err(|e| HollerError::Pipeline(format!("writing frame_decision.json.tmp: {e}")))?;
    std::fs::rename(&tmp_path, &decision_path)
        .map_err(|e| HollerError::Pipeline(format!("renaming frame_decision.json.tmp: {e}")))?;

    info!(
        path = %decision_path.display(),
        frame = ?decision.resolved(),
        "persisted frame_decision.json"
    );

    Ok(decision.resolved())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_str_canonical_names() {
        assert_eq!(
            FrameId::from_str("bebop_ratfic"),
            Some(FrameId::BebopRatfic)
        );
        assert_eq!(FrameId::from_str("sci_fi"), Some(FrameId::SciFi));
        assert_eq!(FrameId::from_str("nonsense"), None);
    }

    #[test]
    fn frame_decision_resolved_uses_fallback_below_threshold() {
        let d = FrameDecision {
            primary_frame: FrameId::SciFi,
            tonal_target: String::new(),
            plot_engine: String::new(),
            setting_specificity: String::new(),
            confidence: 0.4,
            fallback_frame: FrameId::BebopRatfic,
            pitch: String::new(),
        };
        assert_eq!(d.resolved(), FrameId::BebopRatfic);
    }

    #[test]
    fn frame_decision_resolved_uses_primary_above_threshold() {
        let d = FrameDecision {
            primary_frame: FrameId::SciFi,
            tonal_target: String::new(),
            plot_engine: String::new(),
            setting_specificity: String::new(),
            confidence: 0.85,
            fallback_frame: FrameId::BebopRatfic,
            pitch: String::new(),
        };
        assert_eq!(d.resolved(), FrameId::SciFi);
    }

    #[test]
    fn frame_decision_resolved_at_exact_threshold_uses_primary() {
        // confidence == 0.6 is NOT below the threshold, so primary wins
        let d = FrameDecision {
            primary_frame: FrameId::SciFi,
            tonal_target: String::new(),
            plot_engine: String::new(),
            setting_specificity: String::new(),
            confidence: FrameDecision::CONFIDENCE_THRESHOLD,
            fallback_frame: FrameId::BebopRatfic,
            pitch: String::new(),
        };
        assert_eq!(d.resolved(), FrameId::SciFi);
    }

    #[test]
    fn frame_decision_resolved_fallback_also_works_for_bebop_primary() {
        // When primary IS bebop and confidence is low, fallback (also bebop) is returned
        let d = FrameDecision {
            primary_frame: FrameId::BebopRatfic,
            tonal_target: String::new(),
            plot_engine: String::new(),
            setting_specificity: String::new(),
            confidence: 0.3,
            fallback_frame: FrameId::BebopRatfic,
            pitch: String::new(),
        };
        assert_eq!(d.resolved(), FrameId::BebopRatfic);
    }

    #[test]
    fn resolve_frame_for_run_returns_override_without_io() {
        // When frame_override is set the function must return it immediately.
        // We test the sync-observable behaviour: the return value matches the override.
        // We use a synchronous wrapper to avoid spinning up a tokio runtime here.
        // The actual async path is exercised in integration tests.
        let override_id = FrameId::SciFi;
        let tmp = tempfile::tempdir().unwrap();
        // No frame_decision.json, no harness — if the function reads disk or
        // calls the harness, it would panic (None unwrap or file-not-found).
        // The fact that this compiles + runs tests the override short-circuit.

        // We run via tokio's one-shot block_on.
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        // Provide a dummy harness — it must not be called.
        use crate::harness::{CompletionResponse, Logger, ModelClient};
        use async_trait::async_trait;

        struct PanicClient;
        #[async_trait]
        impl ModelClient for PanicClient {
            async fn complete(
                &self,
                _req: &CompletionRequest,
            ) -> Result<CompletionResponse, HollerError> {
                panic!("ModelClient called despite override being set");
            }
        }

        let logger = Logger::new(tmp.path().join("noop.jsonl"));
        let harness = Arc::new(Harness::new(Arc::new(PanicClient), logger, 1));
        let model = ModelId("mock".into());

        let result = rt.block_on(resolve_frame_for_run(
            "A smuggler flees three corpo factions",
            tmp.path(),
            Some(override_id),
            harness,
            &model,
        ));

        assert_eq!(result.unwrap(), FrameId::SciFi);
    }

    #[test]
    fn resolve_frame_for_run_loads_existing_decision_from_disk() {
        let tmp = tempfile::tempdir().unwrap();
        let decision = FrameDecision {
            primary_frame: FrameId::SciFi,
            tonal_target: "contemplative".into(),
            plot_engine: "mechanism_unfolds".into(),
            setting_specificity: "near-future lab".into(),
            confidence: 0.9,
            fallback_frame: FrameId::BebopRatfic,
            pitch: "a physicist discovers that causality is optional".into(),
        };
        let json = serde_json::to_string_pretty(&decision).unwrap();
        std::fs::write(tmp.path().join("frame_decision.json"), &json).unwrap();

        use crate::harness::{CompletionResponse, Logger, ModelClient};
        use async_trait::async_trait;

        struct PanicClient;
        #[async_trait]
        impl ModelClient for PanicClient {
            async fn complete(
                &self,
                _req: &CompletionRequest,
            ) -> Result<CompletionResponse, HollerError> {
                panic!("ModelClient should not be called when decision file exists");
            }
        }

        let logger = Logger::new(tmp.path().join("noop.jsonl"));
        let harness = Arc::new(Harness::new(Arc::new(PanicClient), logger, 1));
        let model = ModelId("mock".into());

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let result = rt.block_on(resolve_frame_for_run(
            "a physicist discovers that causality is optional",
            tmp.path(),
            None,
            harness,
            &model,
        ));

        // decision.confidence=0.9 ≥ 0.6, so primary (SciFi) is returned
        assert_eq!(result.unwrap(), FrameId::SciFi);
    }
}
