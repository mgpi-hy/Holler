use crate::harness::HollerError;
use crate::types::{Paragraph, ParagraphId, SceneId};

use super::Ledger;

impl Ledger {
    /// Restricted view for LoRA revisors: just the current text and register.
    /// Returns None if paragraph not found or has no current text.
    pub async fn get_revisor_view(
        &self,
        id: &ParagraphId,
    ) -> Result<Option<(String, String)>, HollerError> {
        Ok(self.get_paragraph(id).await?.and_then(|record| {
            record
                .current_text()
                .map(|text| (text.to_string(), record.register.clone()))
        }))
    }

    /// Get all paragraphs for a scene as lightweight Paragraph views.
    /// Ordered by the paragraph index.
    pub async fn get_scene_paragraphs(
        &self,
        scene_id: &SceneId,
    ) -> Result<Vec<Paragraph>, HollerError> {
        let ids = self.paragraph_ids_for_scene(scene_id).await?;
        let mut paragraphs = Vec::new();
        for id in &ids {
            if let Some(record) = self.get_paragraph(id).await? {
                if let Some(para) = record.to_paragraph() {
                    paragraphs.push(para);
                }
            }
        }
        Ok(paragraphs)
    }
}
