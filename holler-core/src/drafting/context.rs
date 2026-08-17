use crate::harness::HollerError;
use crate::ledger::Ledger;
use crate::types::{
    Character, Motif, PlotScaffold, Scene, SceneId, StoryFacts, StoryMap, StoryMetadata, Thread,
};

use super::types::ParagraphPlan;

/// All context needed to draft a scene. Assembled once per scene,
/// then passed to planning and paragraph drafting.
pub struct SceneContext {
    pub scene: Scene,
    pub scene_index: usize,
    pub total_scenes: usize,
    pub characters: Vec<Character>,
    pub threads: Vec<Thread>,
    pub motifs: Vec<Motif>,
    pub continuity_bridge: Option<String>,
    pub metadata: StoryMetadata,
    /// Frozen plot scaffold, if present. Cloned from StoryMap at context
    /// assembly time so all downstream prompt builders can access it without
    /// needing the full StoryMap.
    pub plot_scaffold: Option<PlotScaffold>,
}

/// Per-paragraph context layered on top of SceneContext.
pub struct ParagraphContext {
    pub plan: ParagraphPlan,
    pub paragraphs_so_far: Vec<String>,
    pub paragraph_index: usize,
    pub total_planned: usize,
    /// Established story facts at the time this paragraph is drafted.
    /// Injected into the drafting prompt so the model cannot contradict
    /// previously established numeric values, dates, or names.
    pub story_facts: StoryFacts,
}

/// Build scene-level context from the StoryMap and Ledger.
///
/// Collects characters present, threads active (planted/echoed/paid off),
/// motifs appearing, and the continuity bridge from the previous scene.
pub async fn assemble_scene_context(
    story_map: &StoryMap,
    scene_id: &SceneId,
    scene_index: usize,
    ledger: &Ledger,
    bridge_paragraph_count: usize,
) -> Result<SceneContext, HollerError> {
    let scene = story_map
        .scenes
        .iter()
        .find(|s| &s.id == scene_id)
        .ok_or_else(|| HollerError::Pipeline(format!("scene not found: {}", scene_id)))?
        .clone();

    // Collect characters present in this scene
    let characters: Vec<Character> = scene
        .characters_present
        .iter()
        .filter_map(|cid| story_map.characters.iter().find(|c| &c.id == cid))
        .cloned()
        .collect();

    // Collect threads active in this scene (planted, echoed, or paid off here)
    let threads: Vec<Thread> = story_map
        .threads
        .iter()
        .filter(|t| {
            t.planted_in == scene.id
                || t.echoed_in.contains(&scene.id)
                || t.paid_off_in.as_ref() == Some(&scene.id)
        })
        .cloned()
        .collect();

    // Collect motifs appearing in this scene
    let motifs: Vec<Motif> = story_map
        .motifs
        .iter()
        .filter(|m| m.appearances.contains(&scene.id))
        .cloned()
        .collect();

    // Build continuity bridge from previous scene's final paragraphs.
    // Scenes are stored in narrative order in the Vec.
    let continuity_bridge = if scene_index > 0 {
        let prev_scene = &story_map.scenes[scene_index - 1];
        let prev_paragraphs = ledger.get_scene_paragraphs(&prev_scene.id).await?;
        if prev_paragraphs.is_empty() {
            None
        } else {
            let start = prev_paragraphs.len().saturating_sub(bridge_paragraph_count);
            let bridge_texts: Vec<&str> = prev_paragraphs[start..]
                .iter()
                .map(|p| p.text.as_str())
                .collect();
            Some(bridge_texts.join("\n\n"))
        }
    } else {
        None
    };

    Ok(SceneContext {
        scene,
        scene_index,
        total_scenes: story_map.scenes.len(),
        characters,
        threads,
        motifs,
        continuity_bridge,
        metadata: story_map.metadata.clone(),
        plot_scaffold: story_map.plot_scaffold.clone(),
    })
}

/// Build paragraph-level context for a specific paragraph within a scene.
pub fn assemble_paragraph_context(
    plan: &ParagraphPlan,
    drafted_so_far: &[String],
    total_planned: usize,
    story_facts: StoryFacts,
) -> ParagraphContext {
    ParagraphContext {
        plan: plan.clone(),
        paragraphs_so_far: drafted_so_far.to_vec(),
        paragraph_index: plan.index,
        total_planned,
        story_facts,
    }
}
