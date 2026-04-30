use std::fs;
use std::path::{Path, PathBuf};

use holler_common::ron_config::holler_pretty_config;
use holler_common::types::*;
use serde::{Deserialize, Serialize};

/// Simple error type for store operations.
#[derive(Debug)]
pub enum StoreError {
    Io(std::io::Error),
    Ron(String),
    Json(serde_json::Error),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {}", e),
            Self::Ron(msg) => write!(f, "RON error: {}", msg),
            Self::Json(e) => write!(f, "JSON error: {}", e),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<std::io::Error> for StoreError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for StoreError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

pub type Result<T> = std::result::Result<T, StoreError>;

// ------- Index -------

/// Flat list of all known entry IDs, persisted at corpus/index.ron.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CorpusIndex {
    pub entries: Vec<String>,
}

// ------- Store -------

pub struct CorpusStore {
    pub root: PathBuf,
}

impl CorpusStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn entries_dir(&self) -> PathBuf {
        self.root.join("entries")
    }

    fn paragraphs_dir(&self) -> PathBuf {
        self.root.join("paragraphs")
    }

    fn index_path(&self) -> PathBuf {
        self.root.join("index.ron")
    }

    /// Create directory structure.
    pub fn init(&self) -> Result<()> {
        fs::create_dir_all(self.entries_dir())?;
        fs::create_dir_all(self.paragraphs_dir())?;
        Ok(())
    }

    // ------- Index helpers -------

    fn load_index(&self) -> Result<CorpusIndex> {
        let path = self.index_path();
        if !path.exists() {
            return Ok(CorpusIndex::default());
        }
        let raw = fs::read_to_string(&path)?;
        ron::from_str::<CorpusIndex>(&raw).map_err(|e| StoreError::Ron(e.to_string()))
    }

    fn save_index(&self, index: &CorpusIndex) -> Result<()> {
        let serialized = ron::ser::to_string_pretty(index, holler_pretty_config())
            .map_err(|e| StoreError::Ron(e.to_string()))?;
        fs::write(self.index_path(), serialized)?;
        Ok(())
    }

    // ------- Public API -------

    /// Save an entry and all its paragraphs; update the index.
    pub fn save_entry(&self, entry: &CorpusEntry, paragraphs: &[CorpusParagraph]) -> Result<()> {
        self.init()?;

        // Serialize entry.
        let entry_ron = ron::ser::to_string_pretty(entry, holler_pretty_config())
            .map_err(|e| StoreError::Ron(e.to_string()))?;
        let entry_path = self.entries_dir().join(format!("{}.ron", entry.id));
        fs::write(entry_path, entry_ron)?;

        // Serialize each paragraph.
        for para in paragraphs {
            let para_ron = ron::ser::to_string_pretty(para, holler_pretty_config())
                .map_err(|e| StoreError::Ron(e.to_string()))?;
            let para_path = self.paragraphs_dir().join(format!("{}.ron", para.id));
            fs::write(para_path, para_ron)?;
        }

        // Update index.
        let mut index = self.load_index()?;
        let id_str = entry.id.to_string();
        if !index.entries.contains(&id_str) {
            index.entries.push(id_str);
        }
        self.save_index(&index)?;

        Ok(())
    }

    /// Load all entries from disk.
    pub fn list_entries(&self) -> Result<Vec<CorpusEntry>> {
        let dir = self.entries_dir();
        if !dir.exists() {
            return Ok(vec![]);
        }
        let mut entries = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("ron") {
                continue;
            }
            let raw = fs::read_to_string(&path)?;
            let corpus_entry = ron::from_str::<CorpusEntry>(&raw)
                .map_err(|e| StoreError::Ron(format!("{}: {}", path.display(), e)))?;
            entries.push(corpus_entry);
        }
        Ok(entries)
    }

    /// Load all paragraphs for a given entry.
    pub fn load_paragraphs(&self, entry: &CorpusEntry) -> Result<Vec<CorpusParagraph>> {
        let dir = self.paragraphs_dir();
        let mut paras = Vec::new();
        for id in &entry.paragraphs {
            let path = dir.join(format!("{}.ron", id));
            if !path.exists() {
                continue;
            }
            let raw = fs::read_to_string(&path)?;
            let para = ron::from_str::<CorpusParagraph>(&raw)
                .map_err(|e| StoreError::Ron(format!("{}: {}", path.display(), e)))?;
            paras.push(para);
        }
        Ok(paras)
    }

    /// Export all paragraphs as a JSON array: `[{"id": "...", "text": "..."}, ...]`.
    /// Returns count of exported paragraphs.
    pub fn export_json(&self, output_path: &Path) -> Result<usize> {
        let dir = self.paragraphs_dir();
        if !dir.exists() {
            fs::write(output_path, "[]")?;
            return Ok(0);
        }

        let mut rows: Vec<serde_json::Value> = Vec::new();

        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("ron") {
                continue;
            }
            let raw = fs::read_to_string(&path)?;
            let para = ron::from_str::<CorpusParagraph>(&raw)
                .map_err(|e| StoreError::Ron(format!("{}: {}", path.display(), e)))?;
            rows.push(serde_json::json!({
                "id": para.id.to_string(),
                "text": para.text,
            }));
        }

        // Sort by id for deterministic output.
        rows.sort_by(|a, b| {
            a["id"]
                .as_str()
                .unwrap_or("")
                .cmp(b["id"].as_str().unwrap_or(""))
        });

        let count = rows.len();
        let json = serde_json::to_string_pretty(&rows)?;
        fs::write(output_path, json)?;
        Ok(count)
    }

    /// Check if a paragraph with the given SHA-256 hash already exists.
    pub fn has_hash(&self, hash: &str) -> Result<bool> {
        let dir = self.paragraphs_dir();
        if !dir.exists() {
            return Ok(false);
        }
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("ron") {
                continue;
            }
            let raw = fs::read_to_string(&path)?;
            let para = ron::from_str::<CorpusParagraph>(&raw)
                .map_err(|e| StoreError::Ron(format!("{}: {}", path.display(), e)))?;
            if para.text_hash == hash {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use holler_common::types::*;

    fn make_test_entry_and_paragraphs() -> (CorpusEntry, Vec<CorpusParagraph>) {
        let corpus_id = CorpusId("test-entry-001".to_string());
        let para_id = CorpusParagraphId("test_work_0000".to_string());

        let para = CorpusParagraph {
            id: para_id.clone(),
            text: "This is a test paragraph with some content.".to_string(),
            author: "Test Author".to_string(),
            work: "Test Work".to_string(),
            index: 0,
            text_hash: "abc123".to_string(),
            metadata: ParagraphMetadata {
                char_count: 43,
                word_count: 8,
                sentence_count: 1,
            },
        };

        let entry = CorpusEntry {
            id: corpus_id,
            author: "Test Author".to_string(),
            work: "Test Work".to_string(),
            source: CorpusSource {
                path: "/tmp/test.txt".to_string(),
                url: None,
                license: "PD".to_string(),
                date_ingested: Utc::now(),
                format: IngestFormat::PlainText,
            },
            paragraphs: vec![para_id],
        };

        (entry, vec![para])
    }

    fn unique_test_dir(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join("holler_store_tests").join(name);
        // Clean up any previous run so tests are isolated.
        let _ = fs::remove_dir_all(&base);
        base
    }

    #[test]
    fn test_save_load_roundtrip() {
        let dir = unique_test_dir("roundtrip");
        let store = CorpusStore::new(dir.join("corpus"));

        let (entry, paragraphs) = make_test_entry_and_paragraphs();
        store.save_entry(&entry, &paragraphs).unwrap();

        let loaded = store.list_entries().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, entry.id);
        assert_eq!(loaded[0].author, "Test Author");
        assert_eq!(loaded[0].work, "Test Work");
    }

    #[test]
    fn test_export_json_format() {
        let dir = unique_test_dir("export_json");
        let store = CorpusStore::new(dir.join("corpus"));

        let (entry, paragraphs) = make_test_entry_and_paragraphs();
        store.save_entry(&entry, &paragraphs).unwrap();

        let output = dir.join("export.json");
        let count = store.export_json(&output).unwrap();
        assert_eq!(count, 1);

        let json_raw = fs::read_to_string(&output).unwrap();
        let parsed: Vec<serde_json::Value> = serde_json::from_str(&json_raw).unwrap();
        assert_eq!(parsed.len(), 1);
        assert!(parsed[0]["id"].is_string());
        assert!(parsed[0]["text"].is_string());
        assert_eq!(parsed[0]["id"].as_str().unwrap(), "test_work_0000");
    }

    #[test]
    fn test_duplicate_detection_by_hash() {
        let dir = unique_test_dir("hash_dedup");
        let store = CorpusStore::new(dir.join("corpus"));

        let (entry, paragraphs) = make_test_entry_and_paragraphs();
        store.save_entry(&entry, &paragraphs).unwrap();

        assert!(store.has_hash("abc123").unwrap());
        assert!(!store.has_hash("nonexistent_hash").unwrap());
    }
}
