mod access;
mod export;
mod paragraphs;
mod story_facts;
mod story_map;

#[cfg(test)]
mod atomic_tests;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use tokio::sync::Mutex as AsyncMutex;

use crate::harness::HollerError;
pub use paragraphs::{ParagraphIndex, SceneEntry};

/// Write data to a temp file then rename to the target path.
/// Prevents corrupt files from partial writes on crash.
pub(crate) async fn atomic_write(path: &Path, data: &str) -> std::io::Result<()> {
    let path = path.to_owned();
    let data = data.to_owned();
    tokio::task::spawn_blocking(move || {
        use std::io::Write;

        let parent = path.parent().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("atomic-write target has no parent: {}", path.display()),
            )
        })?;
        std::fs::create_dir_all(parent)?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        tmp.write_all(data.as_bytes())?;
        tmp.as_file().sync_all()?;
        tmp.persist(&path).map_err(|error| error.error)?;
        Ok(())
    })
    .await
    .expect("spawn_blocking panicked")
}

/// File-based state management for a HOLLER story project.
///
/// The Ledger is the single source of truth for all story state:
/// StoryMap, ParagraphRecords (with version history), and paragraph ordering.
/// Everything persists as RON files on disk.
pub struct Ledger {
    root: PathBuf,
    /// Guards all write operations to prevent concurrent read-modify-write races.
    write_lock: AsyncMutex<()>,
}

impl Ledger {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            write_lock: AsyncMutex::new(()),
        }
    }

    /// Create the project directory structure.
    pub async fn init(&self) -> Result<(), HollerError> {
        let paragraphs = self.paragraphs_dir();
        let characters = self.characters_dir();
        let skills = self.skills_dir();
        tokio::task::spawn_blocking(move || {
            std::fs::create_dir_all(paragraphs)?;
            std::fs::create_dir_all(characters)?;
            std::fs::create_dir_all(skills)?;
            Ok::<_, std::io::Error>(())
        })
        .await
        .expect("spawn_blocking panicked")?;
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn paragraphs_dir(&self) -> PathBuf {
        self.root.join("paragraphs")
    }

    pub fn characters_dir(&self) -> PathBuf {
        self.root.join("characters")
    }

    pub fn skills_dir(&self) -> PathBuf {
        self.root.join("skills")
    }

    pub fn story_map_path(&self) -> PathBuf {
        self.root.join("story_map.ron")
    }

    pub fn story_facts_path(&self) -> PathBuf {
        self.root.join("story_facts.ron")
    }

    pub fn paragraph_index_path(&self) -> PathBuf {
        self.root.join("paragraph_index.ron")
    }

    fn paragraph_path(&self, id: &crate::types::ParagraphId) -> PathBuf {
        self.paragraphs_dir().join(format!("{}.ron", id))
    }
}
