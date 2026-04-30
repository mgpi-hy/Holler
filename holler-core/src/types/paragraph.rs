use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::{LoraId, ModelId, MotifId, ParagraphId, SceneId, ThreadId};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParagraphRecord {
    pub id: ParagraphId,
    pub scene_id: SceneId,
    pub register: String,
    pub is_dialogue: bool,
    pub is_disposable: bool,
    pub annotations: Annotations,
    pub versions: Vec<Version>,
    pub current_version: u32,
}

impl ParagraphRecord {
    pub fn current_text(&self) -> Option<&str> {
        self.versions
            .iter()
            .find(|v| v.number == self.current_version)
            .map(|v| v.text.as_str())
    }

    /// Lightweight view for prompt context: just id, register, and current text.
    pub fn to_paragraph(&self) -> Option<Paragraph> {
        self.current_text().map(|text| Paragraph {
            id: self.id.clone(),
            scene_id: self.scene_id.clone(),
            register: self.register.clone(),
            text: text.to_string(),
            is_dialogue: self.is_dialogue,
            is_disposable: self.is_disposable,
        })
    }
}

/// Lightweight read-side view of a paragraph. Used for passing into prompt
/// context without dragging version history and annotations along.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Paragraph {
    pub id: ParagraphId,
    pub scene_id: SceneId,
    pub register: String,
    pub text: String,
    pub is_dialogue: bool,
    pub is_disposable: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Annotations {
    pub foreshadowing: Vec<ThreadId>,
    pub motifs: Vec<MotifId>,
    pub purpose: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Version {
    pub number: u32,
    pub text: String,
    pub source: VersionSource,
    pub timestamp: DateTime<Utc>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VersionSource {
    Drafted,
    Revised { lora: LoraId, model: ModelId },
    EditorRewrite,
    Rollback { from_version: u32 },
}
