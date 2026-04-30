use crate::harness::HollerError;
use crate::types::Paragraph;

use super::Ledger;

impl Ledger {
    /// Export the full story as plain text, excluding disposable paragraphs.
    /// Paragraphs are joined with double newlines in story order.
    pub async fn export_plain_text(&self) -> Result<String, HollerError> {
        let ids = self.paragraph_ids_in_order().await?;
        let mut texts = Vec::new();

        for id in &ids {
            if let Some(record) = self.get_paragraph(id).await? {
                if record.is_disposable {
                    continue;
                }
                if let Some(text) = record.current_text() {
                    texts.push(text.to_string());
                }
            }
        }

        Ok(texts.join("\n\n"))
    }

    /// Export the full story including disposable paragraphs (internal use).
    pub async fn export_plain_text_with_disposable(&self) -> Result<String, HollerError> {
        let ids = self.paragraph_ids_in_order().await?;
        let mut texts = Vec::new();

        for id in &ids {
            if let Some(record) = self.get_paragraph(id).await? {
                if let Some(text) = record.current_text() {
                    texts.push(text.to_string());
                }
            }
        }

        Ok(texts.join("\n\n"))
    }

    /// Get lightweight Paragraph views for a range of the story order.
    /// `start` is inclusive, `end` is exclusive (like a slice).
    pub async fn get_paragraphs_in_range(
        &self,
        start: usize,
        end: usize,
    ) -> Result<Vec<Paragraph>, HollerError> {
        let ids = self.paragraph_ids_in_order().await?;
        let slice = &ids[start.min(ids.len())..end.min(ids.len())];

        let mut paragraphs = Vec::new();
        for id in slice {
            if let Some(record) = self.get_paragraph(id).await? {
                if let Some(para) = record.to_paragraph() {
                    paragraphs.push(para);
                }
            }
        }
        Ok(paragraphs)
    }
}
