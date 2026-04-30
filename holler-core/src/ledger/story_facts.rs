use crate::harness::HollerError;
use crate::types::StoryFacts;

use super::{Ledger, atomic_write};
use holler_common::ron_config::holler_pretty_config;

impl Ledger {
    /// Load the story facts from disk. Returns StoryFacts::default() if the
    /// file does not exist yet (first run, or no facts recorded yet).
    pub async fn load_story_facts(&self) -> Result<StoryFacts, HollerError> {
        let path = self.story_facts_path();
        if !path.exists() {
            return Ok(StoryFacts::default());
        }
        let raw = {
            let p = path.clone();
            tokio::task::spawn_blocking(move || std::fs::read_to_string(p))
                .await
                .expect("spawn_blocking panicked")?
        };
        let facts: StoryFacts = ron::from_str(&raw)?;
        Ok(facts)
    }

    /// Save (or overwrite) the story facts to disk.
    /// Acquires the write lock to prevent concurrent write races.
    pub async fn save_story_facts(&self, facts: &StoryFacts) -> Result<(), HollerError> {
        let _guard = self.write_lock.lock().await;
        self.init().await?;
        let serialized = ron::ser::to_string_pretty(facts, holler_pretty_config())?;
        atomic_write(&self.story_facts_path(), &serialized).await?;
        Ok(())
    }
}
