//! Deterministic structural validation of a StoryMap before LLM review.
//!
//! Catches scaffold violations that don't need an LLM to notice: missing
//! stakes_delta on spine scenes, Foil declared without foil_pressure,
//! Unassigned scene_role, Ambient scenes adjacent to spine without
//! causal_connector, etc. These fire deterministically and cost zero
//! tokens; they should catch the obvious bugs so the LLM judges can
//! focus on the subtle ones.

use crate::types::{CharacterRole, SceneRole, StoryMap};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum StructuralIssue {
    UnassignedSceneRole {
        scene_index: usize,
        summary: String,
    },
    MissingStakesDelta {
        scene_index: usize,
        role: SceneRole,
        summary: String,
    },
    StakesNotEscalating {
        from_idx: usize,
        to_idx: usize,
        reason: String,
    },
    FoilMissingFields {
        character_name: String,
        missing: Vec<String>,
    },
    FoilTargetNotFound {
        character_name: String,
        target: String,
    },
    FoilWithoutProtagonist,
    AmbientAdjacentToSpineMissingConnector {
        scene_index: usize,
    },
    SpineGap {
        missing_role: SceneRole,
    },
    EmptyIrreversibilityTest,
    NonFirstSceneMissingConnector {
        scene_index: usize,
        role: SceneRole,
    },
    /// A named character is mentioned in only one scene's characters_present
    /// list — likely a dropped plant. Editor flagged this in the mars-corpo-3
    /// run for "Vapor Collective", "Tharsis Lift", "Your Form" — entities
    /// introduced and then never returned to.
    SingleUseCharacterPresence {
        character_name: String,
    },
    /// Two adjacent scenes have substantially overlapping summaries — the
    /// outliner has produced two unreconciled versions of the same beat.
    /// Pattern observed in sparse-1: the "Effie lays the shawl on Form 4B"
    /// scene appeared in two consecutive paragraph slots with different
    /// blocking (basket-in-porch vs basket-on-desk) AND differently-staged
    /// dialogue. Both got drafted; the editor caught it as CRITICAL
    /// coherence; the story was rejected by blind review.
    AdjacentScenesOverlap {
        from_idx: usize,
        to_idx: usize,
        /// Jaccard similarity × 100, rounded. 0–100. (f64 would break the
        /// enum's derive(Eq); u8 percentage is fine for diagnostics.)
        jaccard_pct: u8,
    },
}

/// Spine roles that must all be present when any one is declared.
const SPINE_ROLES: [SceneRole; 6] = [
    SceneRole::Inciting,
    SceneRole::Complication,
    SceneRole::Midpoint,
    SceneRole::Crisis,
    SceneRole::Climax,
    SceneRole::Resolution,
];

/// Spine roles that require a non-empty stakes_delta.
const CRITICAL_ROLES: [SceneRole; 4] = [
    SceneRole::Complication,
    SceneRole::Midpoint,
    SceneRole::Crisis,
    SceneRole::Climax,
];

pub fn validate_story_map(map: &StoryMap) -> Vec<StructuralIssue> {
    let mut issues = Vec::new();

    // Rule 1: spine completeness — if any spine scene is declared, all six
    // required roles must appear.
    let has_any_spine = map
        .scenes
        .iter()
        .any(|s| SPINE_ROLES.contains(&s.scene_role));
    if has_any_spine {
        for required in &SPINE_ROLES {
            if !map.scenes.iter().any(|s| s.scene_role == *required) {
                issues.push(StructuralIssue::SpineGap {
                    missing_role: *required,
                });
            }
        }
    }

    // Rule 2: Unassigned scene_role in a story that has plot_scaffold present.
    if map.plot_scaffold.is_some() {
        for (i, scene) in map.scenes.iter().enumerate() {
            if scene.scene_role == SceneRole::Unassigned {
                issues.push(StructuralIssue::UnassignedSceneRole {
                    scene_index: i,
                    summary: scene.summary.chars().take(80).collect(),
                });
            }
        }
    }

    // Rule 3: spine-critical scenes must have non-empty stakes_delta.
    for (i, scene) in map.scenes.iter().enumerate() {
        if CRITICAL_ROLES.contains(&scene.scene_role) && scene.stakes_delta.trim().is_empty() {
            issues.push(StructuralIssue::MissingStakesDelta {
                scene_index: i,
                role: scene.scene_role,
                summary: scene.summary.chars().take(80).collect(),
            });
        }
    }

    // Rule 4: stakes escalation. If consecutive critical spine scenes both have
    // stakes_delta populated, they must differ (weak proxy; LLM judge does the
    // real semantic check).
    let spine_deltas: Vec<(usize, &str)> = map
        .scenes
        .iter()
        .enumerate()
        .filter(|(_, s)| CRITICAL_ROLES.contains(&s.scene_role))
        .map(|(i, s)| (i, s.stakes_delta.trim()))
        .filter(|(_, d): &(usize, &str)| !d.is_empty())
        .collect();
    for w in spine_deltas.windows(2) {
        if w[0].1 == w[1].1 {
            issues.push(StructuralIssue::StakesNotEscalating {
                from_idx: w[0].0,
                to_idx: w[1].0,
                reason: format!(
                    "stakes_delta is identical to previous spine scene's: {:?}",
                    w[0].1
                ),
            });
        }
    }

    // Rule 5: Foil characters must have foil_of AND (foil_pressure OR
    // foil_divergence) populated.
    let has_protagonist = map
        .characters
        .iter()
        .any(|c| c.role == CharacterRole::Protagonist);
    let mut foil_without_protagonist_emitted = false;
    for character in &map.characters {
        if character.role == CharacterRole::Foil {
            if !has_protagonist && !foil_without_protagonist_emitted {
                issues.push(StructuralIssue::FoilWithoutProtagonist);
                foil_without_protagonist_emitted = true;
            }
            let mut missing: Vec<String> = Vec::new();
            if character
                .foil_of
                .as_ref()
                .map_or(true, |s: &String| s.trim().is_empty())
            {
                missing.push("foil_of".to_string());
            }
            if character.foil_pressure.trim().is_empty() {
                missing.push("foil_pressure".to_string());
            }
            if character.foil_divergence.trim().is_empty() {
                missing.push("foil_divergence".to_string());
            }
            if !missing.is_empty() {
                issues.push(StructuralIssue::FoilMissingFields {
                    character_name: character.name.clone(),
                    missing,
                });
            }
            if let Some(target_name) = &character.foil_of {
                let target = target_name.trim();
                if !target.is_empty()
                    && !map.characters.iter().any(|c| c.name == target)
                {
                    issues.push(StructuralIssue::FoilTargetNotFound {
                        character_name: character.name.clone(),
                        target: target.to_string(),
                    });
                }
            }
        }
    }

    // Rule 6: non-first scenes must have a causal_connector unless they are
    // Unassigned (already flagged by Rule 2).
    // Exception: index 0.
    for (i, scene) in map.scenes.iter().enumerate() {
        if i == 0 {
            continue;
        }
        if scene.scene_role == SceneRole::Unassigned {
            continue;
        }
        if scene.causal_connector.is_none() {
            issues.push(StructuralIssue::NonFirstSceneMissingConnector {
                scene_index: i,
                role: scene.scene_role,
            });
        }
    }

    // Rule 7: plot_scaffold present but irreversibility_test empty.
    if let Some(scaffold) = &map.plot_scaffold {
        if scaffold.irreversibility_test.trim().is_empty() {
            issues.push(StructuralIssue::EmptyIrreversibilityTest);
        }
    }

    // Rule 8: any supporting character whose id appears in characters_present
    // in exactly one scene is likely a dropped plant. Skips
    // Foil/Protagonist/Antagonist (those have other validators); only flags
    // supporting roles.
    use std::collections::HashMap;
    let mut presence_count: HashMap<&crate::types::CharacterId, usize> = HashMap::new();
    for scene in &map.scenes {
        for cid in &scene.characters_present {
            *presence_count.entry(cid).or_insert(0) += 1;
        }
    }
    for character in &map.characters {
        let is_supporting = !matches!(
            character.role,
            CharacterRole::Protagonist | CharacterRole::Antagonist | CharacterRole::Foil
        );
        if !is_supporting { continue; }
        if presence_count.get(&character.id).copied().unwrap_or(0) == 1 {
            issues.push(StructuralIssue::SingleUseCharacterPresence {
                character_name: character.name.clone(),
            });
        }
    }

    // Rule 9: adjacent scenes with substantially overlapping summaries.
    // Pattern: outliner emits two consecutive scenes that depict the same
    // beat in different blocking — both get drafted, the editor flags
    // contradiction, blind review rejects on coherence. We compare 4+
    // letter content tokens with a small stopword filter; threshold 0.30
    // catches near-duplicate beats without false-firing on legitimate
    // same-location sequels (which share setting but not the rare nouns).
    const STOP: &[&str] = &[
        "with", "from", "into", "that", "this", "they", "their", "them", "then",
        "when", "while", "where", "what", "have", "been", "were", "will", "would",
        "could", "should", "more", "most", "much", "some", "such", "these", "those",
        "your", "yours", "down", "over", "under", "after", "before", "still", "just",
        "very", "only", "even", "also", "than", "back", "here", "there", "about",
    ];
    fn content_tokens(s: &str, stop: &[&str]) -> std::collections::HashSet<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 4)
            .map(|w| w.to_lowercase())
            .filter(|w| !stop.contains(&w.as_str()))
            .collect()
    }
    fn jaccard(a: &std::collections::HashSet<String>, b: &std::collections::HashSet<String>) -> f64 {
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }
        let inter = a.intersection(b).count() as f64;
        let union = a.union(b).count() as f64;
        inter / union
    }
    for (i, pair) in map.scenes.windows(2).enumerate() {
        let a_tokens = content_tokens(&pair[0].summary, STOP);
        let b_tokens = content_tokens(&pair[1].summary, STOP);
        if a_tokens.len() < 5 || b_tokens.len() < 5 {
            continue; // summaries too short to compare meaningfully
        }
        let j = jaccard(&a_tokens, &b_tokens);
        if j > 0.30 {
            issues.push(StructuralIssue::AdjacentScenesOverlap {
                from_idx: i,
                to_idx: i + 1,
                jaccard_pct: (j * 100.0).round() as u8,
            });
        }
    }

    issues
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Character, CausalConnector, PlotScaffold, Scene, StoryMap};

    fn minimal_map() -> StoryMap {
        StoryMap::default()
    }

    fn full_spine_scenes() -> Vec<Scene> {
        let roles = [
            SceneRole::Inciting,
            SceneRole::Complication,
            SceneRole::Midpoint,
            SceneRole::Crisis,
            SceneRole::Climax,
            SceneRole::Resolution,
        ];
        roles
            .iter()
            .enumerate()
            .map(|(i, &r)| Scene {
                scene_role: r,
                summary: format!("{:?} scene", r),
                causal_connector: if i == 0 {
                    None
                } else {
                    Some(CausalConnector::Therefore)
                },
                stakes_delta: if matches!(
                    r,
                    SceneRole::Complication
                        | SceneRole::Midpoint
                        | SceneRole::Crisis
                        | SceneRole::Climax
                ) {
                    format!("unique delta for {:?}", r)
                } else {
                    String::new()
                },
                ..Default::default()
            })
            .collect()
    }

    fn minimal_scaffold() -> PlotScaffold {
        PlotScaffold {
            controlling_idea: "test".into(),
            forced_choice: "test".into(),
            antagonist_name: "test".into(),
            antagonist_incompatibility: "test".into(),
            protagonist_name: "test".into(),
            protagonist_misbelief: "test".into(),
            causal_spine: vec![],
            irreversibility_test: "they burned the bridge".into(),
        }
    }

    // --- valid map produces no issues ---

    #[test]
    fn valid_map_no_issues() {
        let map = StoryMap {
            scenes: full_spine_scenes(),
            plot_scaffold: Some(minimal_scaffold()),
            ..Default::default()
        };
        assert!(validate_story_map(&map).is_empty());
    }

    // --- Rule 1: SpineGap ---

    #[test]
    fn spine_gap_fires_when_role_missing() {
        let mut scenes = full_spine_scenes();
        // Remove the Climax scene
        scenes.retain(|s| s.scene_role != SceneRole::Climax);

        let map = StoryMap {
            scenes,
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::SpineGap { missing_role: SceneRole::Climax })),
            "expected SpineGap for Climax, got {:?}",
            issues
        );
    }

    #[test]
    fn spine_gap_silent_when_no_spine_at_all() {
        let map = minimal_map();
        let issues = validate_story_map(&map);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::SpineGap { .. })),
            "should not fire SpineGap when no spine roles declared"
        );
    }

    // --- Rule 2: UnassignedSceneRole ---

    #[test]
    fn unassigned_scene_role_fires_with_scaffold() {
        let map = StoryMap {
            scenes: vec![Scene {
                scene_role: SceneRole::Unassigned,
                summary: "mystery scene".into(),
                ..Default::default()
            }],
            plot_scaffold: Some(minimal_scaffold()),
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::UnassignedSceneRole { scene_index: 0, .. })),
            "expected UnassignedSceneRole, got {:?}",
            issues
        );
    }

    #[test]
    fn unassigned_scene_role_silent_without_scaffold() {
        let map = StoryMap {
            scenes: vec![Scene {
                scene_role: SceneRole::Unassigned,
                summary: "mystery scene".into(),
                ..Default::default()
            }],
            plot_scaffold: None,
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::UnassignedSceneRole { .. })),
            "should not fire UnassignedSceneRole when no scaffold"
        );
    }

    // --- Rule 3: MissingStakesDelta ---

    #[test]
    fn missing_stakes_delta_fires_on_critical_role() {
        let mut scenes = full_spine_scenes();
        // Clear the Crisis stakes_delta
        for s in scenes.iter_mut() {
            if s.scene_role == SceneRole::Crisis {
                s.stakes_delta = String::new();
            }
        }
        let map = StoryMap {
            scenes,
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues.iter().any(|i| matches!(
                i,
                StructuralIssue::MissingStakesDelta {
                    role: SceneRole::Crisis,
                    ..
                }
            )),
            "expected MissingStakesDelta for Crisis, got {:?}",
            issues
        );
    }

    #[test]
    fn missing_stakes_delta_silent_on_ambient() {
        let map = StoryMap {
            scenes: vec![Scene {
                scene_role: SceneRole::Ambient,
                stakes_delta: String::new(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::MissingStakesDelta { .. })),
            "should not fire MissingStakesDelta for Ambient"
        );
    }

    // --- Rule 4: StakesNotEscalating ---

    #[test]
    fn stakes_not_escalating_fires_on_duplicate_deltas() {
        let mut scenes = full_spine_scenes();
        // Make Complication and Midpoint have identical stakes_delta
        let dupe = "the same bad thing happened".to_string();
        for s in scenes.iter_mut() {
            if matches!(s.scene_role, SceneRole::Complication | SceneRole::Midpoint) {
                s.stakes_delta = dupe.clone();
            }
        }
        let map = StoryMap {
            scenes,
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::StakesNotEscalating { .. })),
            "expected StakesNotEscalating, got {:?}",
            issues
        );
    }

    // --- Rule 5: FoilMissingFields / FoilWithoutProtagonist ---

    #[test]
    fn foil_missing_fields_fires_when_fields_empty() {
        let foil = Character {
            name: "Shadow".into(),
            role: CharacterRole::Foil,
            foil_of: None,
            foil_pressure: String::new(),
            foil_divergence: String::new(),
            ..Default::default()
        };
        let protagonist = Character {
            name: "Hero".into(),
            role: CharacterRole::Protagonist,
            ..Default::default()
        };
        let map = StoryMap {
            characters: vec![protagonist, foil],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues.iter().any(|i| matches!(
                i,
                StructuralIssue::FoilMissingFields {
                    character_name,
                    missing,
                } if character_name == "Shadow" && missing.iter().any(|m| m == "foil_of")
            )),
            "expected FoilMissingFields for Shadow, got {:?}",
            issues
        );
    }

    #[test]
    fn foil_without_protagonist_fires() {
        let foil = Character {
            name: "Shadow".into(),
            role: CharacterRole::Foil,
            foil_of: Some("Hero".into()),
            foil_pressure: "pressure".into(),
            foil_divergence: "divergence".into(),
            ..Default::default()
        };
        let map = StoryMap {
            characters: vec![foil],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::FoilWithoutProtagonist)),
            "expected FoilWithoutProtagonist, got {:?}",
            issues
        );
    }

    #[test]
    fn foil_without_protagonist_silent_when_well_formed() {
        let protagonist = Character {
            name: "Hero".into(),
            role: CharacterRole::Protagonist,
            ..Default::default()
        };
        let foil = Character {
            name: "Shadow".into(),
            role: CharacterRole::Foil,
            foil_of: Some("Hero".into()),
            foil_pressure: "same external threat, different response".into(),
            foil_divergence: "accepts help instead of refusing it".into(),
            ..Default::default()
        };
        let map = StoryMap {
            characters: vec![protagonist, foil],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::FoilWithoutProtagonist)),
            "should not fire FoilWithoutProtagonist when protagonist exists"
        );
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::FoilMissingFields { .. })),
            "should not fire FoilMissingFields when all fields populated"
        );
    }

    // --- Rule 6: NonFirstSceneMissingConnector ---

    #[test]
    fn non_first_scene_missing_connector_fires() {
        let map = StoryMap {
            scenes: vec![
                Scene {
                    scene_role: SceneRole::Inciting,
                    causal_connector: None, // idx 0, exempt
                    ..Default::default()
                },
                Scene {
                    scene_role: SceneRole::Complication,
                    causal_connector: None, // idx 1, should fire
                    stakes_delta: "things got worse".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues.iter().any(|i| matches!(
                i,
                StructuralIssue::NonFirstSceneMissingConnector {
                    scene_index: 1,
                    ..
                }
            )),
            "expected NonFirstSceneMissingConnector at index 1, got {:?}",
            issues
        );
    }

    #[test]
    fn first_scene_missing_connector_is_silent() {
        let map = StoryMap {
            scenes: vec![Scene {
                scene_role: SceneRole::Inciting,
                causal_connector: None,
                ..Default::default()
            }],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::NonFirstSceneMissingConnector { .. })),
            "should not fire NonFirstSceneMissingConnector for scene index 0"
        );
    }

    // --- Rule 7: EmptyIrreversibilityTest ---

    #[test]
    fn empty_irreversibility_test_fires() {
        let mut scaffold = minimal_scaffold();
        scaffold.irreversibility_test = String::new();
        let map = StoryMap {
            plot_scaffold: Some(scaffold),
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::EmptyIrreversibilityTest)),
            "expected EmptyIrreversibilityTest, got {:?}",
            issues
        );
    }

    #[test]
    fn empty_irreversibility_test_silent_without_scaffold() {
        let map = minimal_map();
        let issues = validate_story_map(&map);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::EmptyIrreversibilityTest)),
            "should not fire EmptyIrreversibilityTest when no scaffold"
        );
    }

    // --- Rule 5 (extended): FoilTargetNotFound ---

    #[test]
    fn foil_target_not_found_fires_on_typo() {
        let protagonist = Character {
            name: "Nora".into(),
            role: CharacterRole::Protagonist,
            ..Default::default()
        };
        let foil = Character {
            name: "Reed".into(),
            role: CharacterRole::Foil,
            foil_of: Some("Nora Cavanaugh".into()), // typo — no such character
            foil_pressure: "same threat, opposite response".into(),
            foil_divergence: "refuses help instead of accepting".into(),
            ..Default::default()
        };
        let map = StoryMap {
            characters: vec![protagonist, foil],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues.iter().any(|i| matches!(
                i,
                StructuralIssue::FoilTargetNotFound { character_name, target }
                if character_name == "Reed" && target == "Nora Cavanaugh"
            )),
            "expected FoilTargetNotFound with target='Nora Cavanaugh', got {:?}",
            issues
        );
    }

    #[test]
    fn foil_target_match_passes() {
        let protagonist = Character {
            name: "Nora".into(),
            role: CharacterRole::Protagonist,
            ..Default::default()
        };
        let foil = Character {
            name: "Reed".into(),
            role: CharacterRole::Foil,
            foil_of: Some("Nora".into()), // exact match
            foil_pressure: "same threat, opposite response".into(),
            foil_divergence: "refuses help instead of accepting".into(),
            ..Default::default()
        };
        let map = StoryMap {
            characters: vec![protagonist, foil],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::FoilTargetNotFound { .. })),
            "should not fire FoilTargetNotFound when name matches, got {:?}",
            issues
        );
    }

    #[test]
    fn adjacent_scenes_overlap_fires_on_duplicate_beat() {
        // The sparse-1 pattern: outliner emits two consecutive scenes
        // depicting the same beat with slightly different blocking.
        let scene_a = Scene {
            summary: "Effie arrives at the schoolhouse with a covered basket and lays the embroidered shawl across Form 4B on Hannah's desk while reciting children's names under the wool.".into(),
            ..Default::default()
        };
        let scene_b = Scene {
            summary: "Effie places her basket on the desk corner and lays the embroidered shawl over Form 4B more briefly while introducing the Miss Urquhart revelation.".into(),
            ..Default::default()
        };
        let map = StoryMap {
            scenes: vec![scene_a, scene_b],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::AdjacentScenesOverlap { .. })),
            "should fire AdjacentScenesOverlap on near-duplicate scene summaries, got {:?}",
            issues
        );
    }

    #[test]
    fn adjacent_scenes_overlap_does_not_fire_on_legitimate_sequels() {
        // Two scenes in the same location with different beats — they
        // share characters and setting tokens but the actions are
        // distinct. Should NOT fire.
        let scene_a = Scene {
            summary: "Hannah unpacks her trunk in the schoolhouse loft and inventories the supplies the inspector will check on Tuesday.".into(),
            ..Default::default()
        };
        let scene_b = Scene {
            summary: "Hannah teaches her first morning lesson to seven children on multiplication tables while the bell-rope's frayed splice catches her eye.".into(),
            ..Default::default()
        };
        let map = StoryMap {
            scenes: vec![scene_a, scene_b],
            ..Default::default()
        };
        let issues = validate_story_map(&map);
        assert!(
            !issues
                .iter()
                .any(|i| matches!(i, StructuralIssue::AdjacentScenesOverlap { .. })),
            "should NOT fire on legitimate same-location sequel scenes, got {:?}",
            issues
        );
    }
}
