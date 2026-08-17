//! Progress tracking for synthesis jobs. Enables resumption.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use holler_common::ron_config::holler_pretty_config;

/// Tracks which paragraphs have been processed for a register.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SynthProgress {
    pub register: String,
    pub total_paragraphs: usize,
    pub completed_ids: HashSet<String>,
    pub skipped_ids: HashSet<String>, // filtered out (too similar)
    pub failed_ids: HashSet<String>,
}

impl SynthProgress {
    pub fn new(register: &str, total: usize) -> Self {
        Self {
            register: register.to_string(),
            total_paragraphs: total,
            completed_ids: HashSet::new(),
            skipped_ids: HashSet::new(),
            failed_ids: HashSet::new(),
        }
    }

    pub fn is_done(&self, id: &str) -> bool {
        self.completed_ids.contains(id)
            || self.skipped_ids.contains(id)
            || self.failed_ids.contains(id)
    }

    pub fn mark_completed(&mut self, id: &str) {
        self.failed_ids.remove(id);
        self.skipped_ids.remove(id);
        self.completed_ids.insert(id.to_string());
    }

    pub fn mark_skipped(&mut self, id: &str) {
        self.failed_ids.remove(id);
        self.completed_ids.remove(id);
        self.skipped_ids.insert(id.to_string());
    }

    pub fn mark_failed(&mut self, id: &str) {
        self.completed_ids.remove(id);
        self.skipped_ids.remove(id);
        self.failed_ids.insert(id.to_string());
    }

    pub fn usable_count(&self) -> usize {
        self.completed_ids.len()
    }

    pub fn remaining(&self) -> usize {
        self.total_paragraphs
            .saturating_sub(self.completed_ids.len())
            .saturating_sub(self.skipped_ids.len())
            .saturating_sub(self.failed_ids.len())
    }

    /// Progress file path for a register within an output directory.
    pub fn file_path(
        output_dir: &Path,
        register: &str,
    ) -> Result<PathBuf, crate::claude::SynthError> {
        validate_register_filename(register)?;
        Ok(output_dir.join(format!("{}_progress.ron", register)))
    }

    pub fn load(path: &Path) -> Result<Self, crate::claude::SynthError> {
        if !path.exists() {
            return Err(crate::claude::SynthError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Progress file not found: {}", path.display()),
            )));
        }
        let raw = std::fs::read_to_string(path)?;
        ron::from_str(&raw).map_err(|e| crate::claude::SynthError::Ron(e.to_string()))
    }

    /// Save progress atomically (write-to-tmp-then-rename) to prevent corruption on crash.
    pub fn save(&self, path: &Path) -> Result<(), crate::claude::SynthError> {
        let serialized = ron::ser::to_string_pretty(self, holler_pretty_config())
            .map_err(|e| crate::claude::SynthError::Ron(e.to_string()))?;
        let tmp = path.with_extension("ron.tmp");
        std::fs::write(&tmp, &serialized)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

pub(crate) fn validate_register_filename(register: &str) -> Result<(), crate::claude::SynthError> {
    if register.is_empty()
        || register.len() > 128
        || !register
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
        || register == "."
        || register == ".."
    {
        return Err(crate::claude::SynthError::Config(format!(
            "invalid register name for output filename: {register:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_tracking() {
        let mut progress = SynthProgress::new("sparse", 100);
        assert_eq!(progress.remaining(), 100);
        assert!(!progress.is_done("p_001"));

        progress.mark_completed("p_001");
        assert!(progress.is_done("p_001"));
        assert_eq!(progress.usable_count(), 1);
        assert_eq!(progress.remaining(), 99);

        progress.mark_skipped("p_002");
        assert!(progress.is_done("p_002"));
        assert_eq!(progress.usable_count(), 1); // skipped doesn't count as usable
        assert_eq!(progress.remaining(), 98);

        progress.mark_failed("p_003");
        assert_eq!(progress.remaining(), 97);
    }

    #[test]
    fn progress_round_trip() {
        let mut progress = SynthProgress::new("dense", 50);
        progress.mark_completed("p_001");
        progress.mark_skipped("p_002");

        let dir = std::env::temp_dir().join("holler_synth_progress_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test_progress.ron");

        progress.save(&path).unwrap();
        let loaded = SynthProgress::load(&path).unwrap();

        assert_eq!(loaded.register, "dense");
        assert_eq!(loaded.total_paragraphs, 50);
        assert!(loaded.completed_ids.contains("p_001"));
        assert!(loaded.skipped_ids.contains("p_002"));

        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn register_filename_cannot_escape_output_directory() {
        let output = Path::new("training_data");
        assert_eq!(
            SynthProgress::file_path(output, "sparse-v1").unwrap(),
            output.join("sparse-v1_progress.ron")
        );
        for unsafe_name in [
            "",
            ".",
            "..",
            "../escape",
            "nested/escape",
            "nested\\escape",
        ] {
            assert!(SynthProgress::file_path(output, unsafe_name).is_err());
        }
    }
}
