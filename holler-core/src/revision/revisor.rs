use std::sync::Arc;

use tracing::info;

use crate::harness::{CallContext, HollerError};
use crate::ledger::Ledger;
use crate::loom::Loom;
use crate::types::{ParagraphId, PlotScaffold, RegisterMap, Scene, StoryMap, VersionSource};

use super::routing::{build_revision_request, build_selection_context, lookup_register};

/// Revises a single paragraph by generating LoRA candidates and selecting the best.
pub struct Revisor {
    loom: Arc<Loom>,
    register_map: RegisterMap,
}

impl Revisor {
    pub fn new(loom: Arc<Loom>, register_map: RegisterMap) -> Self {
        Self { loom, register_map }
    }

    /// Load the story map from the ledger and locate the Scene corresponding
    /// to `paragraph_id`. Returns (scene_clone, metadata_clone, scaffold_option).
    /// On any failure (no story map, scene not found) returns sensible defaults
    /// so the revision path degrades gracefully rather than erroring.
    async fn scaffold_context_for(
        &self,
        paragraph_id: &ParagraphId,
        ledger: &Ledger,
    ) -> (Scene, crate::types::StoryMetadata, Option<PlotScaffold>) {
        // Load paragraph record to get scene_id
        let record = match ledger.get_paragraph(paragraph_id).await {
            Ok(Some(r)) => r,
            _ => {
                return (
                    Scene::default(),
                    crate::types::StoryMetadata::default(),
                    None,
                );
            }
        };

        // Load story map
        let story_map: StoryMap = match ledger.load_story_map().await {
            Ok(Some(sm)) => sm,
            _ => {
                return (
                    Scene::default(),
                    crate::types::StoryMetadata::default(),
                    None,
                );
            }
        };

        // Find matching scene
        let scene = story_map
            .scenes
            .iter()
            .find(|s| s.id == record.scene_id)
            .cloned()
            .unwrap_or_default();

        let scaffold = story_map.plot_scaffold.clone();
        let metadata = story_map.metadata.clone();

        (scene, metadata, scaffold)
    }

    /// Phase 1: Generate LoRA candidates for a paragraph without running selection.
    /// Returns None if no LoRA is configured for this register.
    pub async fn generate_candidates(
        &self,
        paragraph_id: &ParagraphId,
        ledger: &Ledger,
        paragraph_position: usize,
        total_paragraphs: usize,
    ) -> Result<Option<CandidateSet>, HollerError> {
        let (text, register) = ledger
            .get_revisor_view(paragraph_id)
            .await?
            .ok_or_else(|| {
                HollerError::Pipeline(format!("paragraph not found: {}", paragraph_id))
            })?;

        let config = match lookup_register(&self.register_map, &register) {
            Some(c) => c,
            None => {
                info!(paragraph = %paragraph_id, register = %register,
                    "no LoRA configured for register, skipping candidate generation");
                return Ok(None);
            }
        };

        let (scene, metadata, scaffold) = self.scaffold_context_for(paragraph_id, ledger).await;

        let n_candidates = config.candidates as usize;
        let request = build_revision_request(
            &text,
            &register,
            config,
            &scene,
            &metadata,
            scaffold.as_ref(),
        );
        let selection_context =
            build_selection_context(&text, &register, paragraph_position, total_paragraphs);
        let call_context = CallContext {
            stage: "Revision".to_string(),
            module: format!("revise[{}]", paragraph_id),
        };

        let responses = self
            .loom
            .harness()
            .complete_n(&request, n_candidates, &call_context)
            .await?;
        let mut candidates = vec![text.clone()]; // original is candidate 0
        candidates.extend(responses.iter().map(|r| r.text.clone()));

        Ok(Some(CandidateSet {
            paragraph_id: paragraph_id.clone(),
            original_text: text,
            register,
            candidates,
            selection_context,
            position: paragraph_position,
            total: total_paragraphs,
        }))
    }

    /// Phase 2: Run Opus selection on pre-generated candidates.
    /// Applies the result to the ledger if a revision is chosen.
    pub async fn select_candidate(
        &self,
        candidate_set: &CandidateSet,
        ledger: &Ledger,
    ) -> Result<RevisionOutcome, HollerError> {
        let config = match lookup_register(&self.register_map, &candidate_set.register) {
            Some(c) => c,
            None => return Ok(RevisionOutcome::KeptOriginal),
        };

        let selection = self
            .loom
            .selector()
            .select(&candidate_set.candidates, &candidate_set.selection_context)
            .await?;

        if selection.index == 0 {
            info!(
                paragraph = %candidate_set.paragraph_id,
                rationale = %selection.rationale,
                "kept original (no improvement)"
            );
            Ok(RevisionOutcome::KeptOriginal)
        } else {
            let revised_text = candidate_set.candidates[selection.index].clone();
            let version_source = VersionSource::Revised {
                lora: config.lora.clone(),
                model: config.model.clone(),
            };

            ledger
                .update_paragraph(&candidate_set.paragraph_id, revised_text, version_source)
                .await?;

            let record = ledger
                .get_paragraph(&candidate_set.paragraph_id)
                .await?
                .ok_or_else(|| {
                    HollerError::Pipeline(format!(
                        "paragraph disappeared after update: {}",
                        candidate_set.paragraph_id
                    ))
                })?;

            info!(
                paragraph = %candidate_set.paragraph_id,
                version = record.current_version,
                rationale = %selection.rationale,
                "revised paragraph"
            );

            Ok(RevisionOutcome::Revised {
                version: record.current_version,
            })
        }
    }

    /// Revise a single paragraph. Returns the new version number, or None
    /// if the original was kept (Opus selected candidate 0).
    ///
    /// Candidate 0 is always the original text; candidates 1..N are LoRA revisions.
    /// This lets Opus keep the original if the LoRA didn't improve it.
    pub async fn revise_paragraph(
        &self,
        paragraph_id: &ParagraphId,
        ledger: &Ledger,
        paragraph_position: usize,
        total_paragraphs: usize,
    ) -> Result<RevisionOutcome, HollerError> {
        // Get the paragraph's current text and register
        let (text, register) = ledger
            .get_revisor_view(paragraph_id)
            .await?
            .ok_or_else(|| {
                HollerError::Pipeline(format!("paragraph not found: {}", paragraph_id))
            })?;

        // Look up the register config for LoRA routing
        let config = match lookup_register(&self.register_map, &register) {
            Some(c) => c,
            None => {
                // No LoRA configured for this register (testing mode or unknown register).
                // Skip revision; mark as revised with original text.
                info!(
                    paragraph = %paragraph_id,
                    register = %register,
                    "no LoRA configured for register, keeping original"
                );
                return Ok(RevisionOutcome::KeptOriginal);
            }
        };

        let n_candidates = config.candidates as usize;

        let (scene, metadata, scaffold) = self.scaffold_context_for(paragraph_id, ledger).await;

        // Build the revision request targeting the LoRA adapter
        let request = build_revision_request(
            &text,
            &register,
            config,
            &scene,
            &metadata,
            scaffold.as_ref(),
        );

        let selection_context =
            build_selection_context(&text, &register, paragraph_position, total_paragraphs);

        let call_context = CallContext {
            stage: "Revision".to_string(),
            module: format!("revise[{}]", paragraph_id),
        };

        // Generate N candidates via LoRA, then select via Opus.
        // We prepend the original as candidate 0 by generating N via Loom
        // and inserting the original at the front before selection.
        let loom_result = self
            .loom
            .weave(&request, n_candidates, &selection_context, &call_context)
            .await?;

        // Prepend original text as candidate 0, shift Loom's selection index
        let mut all_candidates = vec![text.clone()];
        all_candidates.extend(loom_result.candidates.clone());

        // If Loom already did selection among LoRA candidates, we need Opus
        // to re-evaluate with the original included. Use the selector directly.
        let selection = self
            .loom
            .selector()
            .select(&all_candidates, &selection_context)
            .await?;

        if selection.index == 0 {
            // Opus chose the original
            info!(
                paragraph = %paragraph_id,
                rationale = %selection.rationale,
                "kept original (no improvement)"
            );
            Ok(RevisionOutcome::KeptOriginal)
        } else {
            // Opus chose a revision
            let revised_text = all_candidates[selection.index].clone();
            let version_source = VersionSource::Revised {
                lora: config.lora.clone(),
                model: config.model.clone(),
            };

            ledger
                .update_paragraph(paragraph_id, revised_text, version_source)
                .await?;

            // Get the new version number
            let record = ledger.get_paragraph(paragraph_id).await?.ok_or_else(|| {
                HollerError::Pipeline(format!(
                    "paragraph disappeared after update: {}",
                    paragraph_id
                ))
            })?;

            info!(
                paragraph = %paragraph_id,
                version = record.current_version,
                rationale = %selection.rationale,
                "revised paragraph"
            );

            Ok(RevisionOutcome::Revised {
                version: record.current_version,
            })
        }
    }
}

/// The result of revising a single paragraph.
#[derive(Debug, Clone)]
pub enum RevisionOutcome {
    /// Opus kept the original text (no LoRA revision was better).
    KeptOriginal,
    /// A LoRA revision was selected. Contains the new version number.
    Revised { version: u32 },
}

/// Pre-generated LoRA candidates for a paragraph, awaiting Opus selection.
#[derive(Debug, Clone)]
pub struct CandidateSet {
    pub paragraph_id: ParagraphId,
    pub original_text: String,
    pub register: String,
    pub candidates: Vec<String>,
    pub selection_context: String,
    pub position: usize,
    pub total: usize,
}
