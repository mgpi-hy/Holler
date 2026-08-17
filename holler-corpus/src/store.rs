use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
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
    Collision(String),
    InvalidData(String),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {}", e),
            Self::Ron(msg) => write!(f, "RON error: {}", msg),
            Self::Json(e) => write!(f, "JSON error: {}", e),
            Self::Collision(msg) => write!(f, "collision: {}", msg),
            Self::InvalidData(msg) => write!(f, "invalid corpus data: {}", msg),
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

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().ok_or_else(|| {
        StoreError::InvalidData(format!("output has no parent: {}", path.display()))
    })?;
    fs::create_dir_all(parent)?;
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or_else(|| StoreError::InvalidData(format!("invalid path: {}", path.display())))?;
    let temp_path = parent.join(format!(".{name}.tmp-{}", std::process::id()));
    let mut temp = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&temp_path)?;
    if let Err(error) = (|| -> std::io::Result<()> {
        temp.write_all(bytes)?;
        temp.sync_all()?;
        fs::rename(&temp_path, path)?;
        Ok(())
    })() {
        let _ = fs::remove_file(&temp_path);
        return Err(StoreError::Io(error));
    }
    Ok(())
}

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
        atomic_write(&self.index_path(), serialized.as_bytes())?;
        Ok(())
    }

    // ------- Public API -------

    /// Save an entry and all its paragraphs; update the index.
    pub fn save_entry(&self, entry: &CorpusEntry, paragraphs: &[CorpusParagraph]) -> Result<()> {
        self.init()?;

        let expected: Vec<&CorpusParagraphId> = entry.paragraphs.iter().collect();
        let actual: Vec<&CorpusParagraphId> = paragraphs.iter().map(|para| &para.id).collect();
        if expected != actual {
            return Err(StoreError::InvalidData(
                "entry paragraph IDs do not match supplied paragraph order".to_string(),
            ));
        }
        let unique: HashSet<&CorpusParagraphId> = actual.iter().copied().collect();
        if unique.len() != actual.len() {
            return Err(StoreError::InvalidData(
                "entry contains duplicate paragraph IDs".to_string(),
            ));
        }

        // Refuse an ID collision before writing any file.
        for para in paragraphs {
            let para_path = self.paragraphs_dir().join(format!("{}.ron", para.id));
            if para_path.exists() {
                let raw = fs::read_to_string(&para_path)?;
                let existing = ron::from_str::<CorpusParagraph>(&raw)
                    .map_err(|e| StoreError::Ron(format!("{}: {}", para_path.display(), e)))?;
                if existing != *para {
                    return Err(StoreError::Collision(format!(
                        "paragraph ID {} already belongs to different content",
                        para.id
                    )));
                }
            }
        }

        // Serialize entry.
        let entry_ron = ron::ser::to_string_pretty(entry, holler_pretty_config())
            .map_err(|e| StoreError::Ron(e.to_string()))?;
        let entry_path = self.entries_dir().join(format!("{}.ron", entry.id));
        atomic_write(&entry_path, entry_ron.as_bytes())?;

        // Serialize each paragraph.
        for para in paragraphs {
            let para_ron = ron::ser::to_string_pretty(para, holler_pretty_config())
                .map_err(|e| StoreError::Ron(e.to_string()))?;
            let para_path = self.paragraphs_dir().join(format!("{}.ron", para.id));
            atomic_write(&para_path, para_ron.as_bytes())?;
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
        entries.sort_by(|a, b| a.id.0.cmp(&b.id.0));
        Ok(entries)
    }

    /// Load all paragraphs for a given entry.
    pub fn load_paragraphs(&self, entry: &CorpusEntry) -> Result<Vec<CorpusParagraph>> {
        let dir = self.paragraphs_dir();
        let mut paras = Vec::new();
        for id in &entry.paragraphs {
            let path = dir.join(format!("{}.ron", id));
            if !path.exists() {
                return Err(StoreError::InvalidData(format!(
                    "entry {} references missing paragraph {}",
                    entry.id, id
                )));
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
            atomic_write(output_path, b"[]")?;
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
        atomic_write(output_path, json.as_bytes())?;
        Ok(count)
    }

    /// Export provenance-complete, versioned JSONL for HOOT.
    pub fn export_manifest_jsonl(&self, output_path: &Path) -> Result<usize> {
        let mut rows = Vec::new();
        for entry in self.list_entries()? {
            let paragraphs = self.load_paragraphs(&entry)?;
            let work_id = format!(
                "work_{}",
                &crate::ingest::sha256_hex(&format!("{}\0{}", entry.author, entry.work))[..16]
            );
            for (position, paragraph) in paragraphs.iter().enumerate() {
                rows.push(CorpusExportRow {
                    schema_version: 1,
                    corpus_id: entry.id.clone(),
                    paragraph_id: paragraph.id.clone(),
                    text: paragraph.text.clone(),
                    text_sha256: paragraph.text_hash.clone(),
                    author: paragraph.author.clone(),
                    work: paragraph.work.clone(),
                    work_id: work_id.clone(),
                    index: paragraph.index,
                    preceding_id: position
                        .checked_sub(1)
                        .and_then(|index| paragraphs.get(index))
                        .map(|value| value.id.clone()),
                    following_id: paragraphs.get(position + 1).map(|value| value.id.clone()),
                    source: entry.source.clone(),
                });
            }
        }
        rows.sort_by(|a, b| {
            a.work_id
                .cmp(&b.work_id)
                .then(a.index.cmp(&b.index))
                .then(a.paragraph_id.0.cmp(&b.paragraph_id.0))
        });

        let mut output = Vec::new();
        for row in &rows {
            serde_json::to_writer(&mut output, row)?;
            output.push(b'\n');
        }
        atomic_write(output_path, &output)?;
        Ok(rows.len())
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
                rights: RightsMetadata {
                    basis: RightsBasis::PublicDomain,
                    redistribution_allowed: Some(true),
                    commercial_use_allowed: Some(true),
                    ..RightsMetadata::default()
                },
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

    #[test]
    fn manifest_export_preserves_provenance_and_true_neighbors() {
        let dir = unique_test_dir("manifest_export");
        let store = CorpusStore::new(dir.join("corpus"));
        let (mut entry, first) = make_test_entry_and_paragraphs();
        let mut paragraphs = Vec::new();
        for index in 0..3_u32 {
            let mut paragraph = first[0].clone();
            paragraph.id = CorpusParagraphId(format!("test_work_{index:04}"));
            paragraph.index = index;
            paragraph.text = format!("Paragraph {index}");
            paragraph.text_hash = format!("hash-{index}");
            paragraphs.push(paragraph);
        }
        entry.paragraphs = paragraphs.iter().map(|value| value.id.clone()).collect();
        store.save_entry(&entry, &paragraphs).unwrap();

        let output = dir.join("manifest.jsonl");
        assert_eq!(store.export_manifest_jsonl(&output).unwrap(), 3);
        let rows: Vec<CorpusExportRow> = fs::read_to_string(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows[0].preceding_id, None);
        assert_eq!(rows[0].following_id, Some(paragraphs[1].id.clone()));
        assert_eq!(rows[1].preceding_id, Some(paragraphs[0].id.clone()));
        assert_eq!(rows[1].following_id, Some(paragraphs[2].id.clone()));
        assert_eq!(rows[2].following_id, None);
        assert_eq!(rows[1].source.rights.basis, RightsBasis::PublicDomain);
        assert_eq!(rows[1].author, "Test Author");
        assert_eq!(rows[1].work, "Test Work");
        assert_eq!(rows[1].text_sha256, "hash-1");
    }

    #[test]
    fn paragraph_id_collision_is_rejected_before_overwrite() {
        let dir = unique_test_dir("collision");
        let store = CorpusStore::new(dir.join("corpus"));
        let (entry, paragraphs) = make_test_entry_and_paragraphs();
        store.save_entry(&entry, &paragraphs).unwrap();

        let mut changed = paragraphs.clone();
        changed[0].text = "Different content under the same ID".to_string();
        changed[0].text_hash = "different-hash".to_string();
        let error = store.save_entry(&entry, &changed).unwrap_err();
        assert!(matches!(error, StoreError::Collision(_)));

        let loaded = store.load_paragraphs(&entry).unwrap();
        assert_eq!(loaded[0], paragraphs[0]);
    }
}
