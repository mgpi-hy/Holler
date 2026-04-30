use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::harness::HollerError;
use crate::types::{ParagraphId, ParagraphRecord, SceneId, Version, VersionSource};

use super::{Ledger, atomic_write};
use holler_common::ron_config::holler_pretty_config;

// ---------------------------------------------------------------------------
// Paragraph Index: tracks ordering of paragraphs across scenes
// ---------------------------------------------------------------------------

/// Ordered index of all paragraphs across scenes.
/// Scene order in the Vec = narrative order (matches Orchestrator's
/// sequential drafting in Phase 5). Paragraph order within each
/// SceneEntry = writing order within that scene.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ParagraphIndex {
    pub scenes: Vec<SceneEntry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneEntry {
    pub scene_id: SceneId,
    pub paragraphs: Vec<ParagraphId>,
}

impl Ledger {
    // ------- Index persistence -------

    pub async fn load_paragraph_index(&self) -> Result<ParagraphIndex, HollerError> {
        let path = self.paragraph_index_path();
        if !path.exists() {
            return Ok(ParagraphIndex::default());
        }
        let raw = {
            let p = path.clone();
            tokio::task::spawn_blocking(move || std::fs::read_to_string(p))
                .await
                .expect("spawn_blocking panicked")?
        };
        let index: ParagraphIndex = ron::from_str(&raw)?;
        Ok(index)
    }

    pub async fn save_paragraph_index(&self, index: &ParagraphIndex) -> Result<(), HollerError> {
        let serialized = ron::ser::to_string_pretty(index, holler_pretty_config())?;
        atomic_write(&self.paragraph_index_path(), &serialized).await?;
        Ok(())
    }

    /// Get all paragraph IDs in story order (flattened across scenes).
    pub async fn paragraph_ids_in_order(&self) -> Result<Vec<ParagraphId>, HollerError> {
        let index = self.load_paragraph_index().await?;
        let ids: Vec<ParagraphId> = index
            .scenes
            .iter()
            .flat_map(|s| s.paragraphs.iter().cloned())
            .collect();
        Ok(ids)
    }

    /// Get paragraph IDs for a specific scene, in order.
    pub async fn paragraph_ids_for_scene(
        &self,
        scene_id: &SceneId,
    ) -> Result<Vec<ParagraphId>, HollerError> {
        let index = self.load_paragraph_index().await?;
        let ids = index
            .scenes
            .iter()
            .find(|s| &s.scene_id == scene_id)
            .map(|s| s.paragraphs.clone())
            .unwrap_or_default();
        Ok(ids)
    }

    /// Append a paragraph ID to a scene's ordered list.
    /// Creates the scene entry if it doesn't exist.
    pub async fn append_paragraph_to_scene(
        &self,
        scene_id: &SceneId,
        paragraph_id: &ParagraphId,
    ) -> Result<(), HollerError> {
        let mut index = self.load_paragraph_index().await?;
        if let Some(entry) = index.scenes.iter_mut().find(|s| &s.scene_id == scene_id) {
            if !entry.paragraphs.contains(paragraph_id) {
                entry.paragraphs.push(paragraph_id.clone());
            }
        } else {
            index.scenes.push(SceneEntry {
                scene_id: scene_id.clone(),
                paragraphs: vec![paragraph_id.clone()],
            });
        }
        self.save_paragraph_index(&index).await
    }

    // ------- Paragraph record CRUD -------

    /// Save a paragraph record to disk and register it in the index.
    /// Acquires the write lock to prevent concurrent read-modify-write races.
    pub async fn save_paragraph(&self, record: &ParagraphRecord) -> Result<(), HollerError> {
        let _guard = self.write_lock.lock().await;
        self.init().await?;
        let serialized = ron::ser::to_string_pretty(record, holler_pretty_config())?;
        atomic_write(&self.paragraph_path(&record.id), &serialized).await?;
        self.append_paragraph_to_scene(&record.scene_id, &record.id)
            .await?;
        Ok(())
    }

    /// Load a paragraph record by ID. Returns None if not found.
    pub async fn get_paragraph(
        &self,
        id: &ParagraphId,
    ) -> Result<Option<ParagraphRecord>, HollerError> {
        let path = self.paragraph_path(id);
        if !path.exists() {
            return Ok(None);
        }
        let raw = {
            let p = path.clone();
            tokio::task::spawn_blocking(move || std::fs::read_to_string(p))
                .await
                .expect("spawn_blocking panicked")?
        };
        let record: ParagraphRecord = ron::from_str(&raw)?;
        Ok(Some(record))
    }

    /// Get just the current text of a paragraph. Returns None if not found.
    pub async fn get_paragraph_text(
        &self,
        id: &ParagraphId,
    ) -> Result<Option<String>, HollerError> {
        Ok(self
            .get_paragraph(id)
            .await?
            .and_then(|r| r.current_text().map(String::from)))
    }

    /// Append a new version to a paragraph and set it as current.
    /// Acquires the write lock to prevent concurrent read-modify-write races.
    pub async fn update_paragraph(
        &self,
        id: &ParagraphId,
        text: String,
        source: VersionSource,
    ) -> Result<(), HollerError> {
        let _guard = self.write_lock.lock().await;
        let mut record = self
            .get_paragraph(id)
            .await?
            .ok_or_else(|| HollerError::Pipeline(format!("paragraph not found: {}", id)))?;

        let next_version = record.versions.iter().map(|v| v.number).max().unwrap_or(0) + 1;

        record.versions.push(Version {
            number: next_version,
            text,
            source,
            timestamp: Utc::now(),
        });
        record.current_version = next_version;

        let serialized = ron::ser::to_string_pretty(&record, holler_pretty_config())?;
        atomic_write(&self.paragraph_path(id), &serialized).await?;
        Ok(())
    }

    /// Roll back a paragraph to a previous version. Appends a Rollback
    /// version entry so the history is never lost.
    /// Acquires the write lock to prevent concurrent read-modify-write races.
    pub async fn rollback_paragraph(
        &self,
        id: &ParagraphId,
        to_version: u32,
    ) -> Result<(), HollerError> {
        let _guard = self.write_lock.lock().await;
        let mut record = self
            .get_paragraph(id)
            .await?
            .ok_or_else(|| HollerError::Pipeline(format!("paragraph not found: {}", id)))?;

        // Verify the target version exists.
        let target_text = record
            .versions
            .iter()
            .find(|v| v.number == to_version)
            .map(|v| v.text.clone())
            .ok_or_else(|| {
                HollerError::Pipeline(format!(
                    "version {} not found for paragraph {}",
                    to_version, id
                ))
            })?;

        let next_number = record.versions.iter().map(|v| v.number).max().unwrap_or(0) + 1;

        record.versions.push(Version {
            number: next_number,
            text: target_text,
            source: VersionSource::Rollback {
                from_version: to_version,
            },
            timestamp: Utc::now(),
        });
        record.current_version = next_number;

        let serialized = ron::ser::to_string_pretty(&record, holler_pretty_config())?;
        atomic_write(&self.paragraph_path(id), &serialized).await?;
        Ok(())
    }
}
