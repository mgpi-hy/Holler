use crate::harness::HollerError;
use crate::types::StoryMap;

use super::{Ledger, atomic_write};
use holler_common::ron_config::holler_pretty_config;

impl Ledger {
    /// Load the story map from disk. Returns None if no story map exists yet.
    pub async fn load_story_map(&self) -> Result<Option<StoryMap>, HollerError> {
        let path = self.story_map_path();
        if !path.exists() {
            return Ok(None);
        }
        let raw = {
            let p = path.clone();
            tokio::task::spawn_blocking(move || std::fs::read_to_string(p))
                .await
                .expect("spawn_blocking panicked")?
        };
        let story_map: StoryMap = ron::from_str(&raw)?;
        Ok(Some(story_map))
    }

    /// Save (or overwrite) the story map to disk.
    /// Acquires the write lock to prevent concurrent write races.
    pub async fn save_story_map(&self, story_map: &StoryMap) -> Result<(), HollerError> {
        let _guard = self.write_lock.lock().await;
        self.init().await?;
        let serialized = ron::ser::to_string_pretty(story_map, holler_pretty_config())?;
        atomic_write(&self.story_map_path(), &serialized).await?;
        Ok(())
    }
}
