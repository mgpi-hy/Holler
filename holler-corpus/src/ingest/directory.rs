use std::path::Path;

use holler_common::types::*;
use walkdir::WalkDir;

use crate::chunker::ChunkerConfig;

use super::{IngestError, Ingestor, make_paragraph_id, plain_text::PlainTextIngestor};

pub struct DirectoryIngestor;

impl Ingestor for DirectoryIngestor {
    fn ingest(
        &self,
        path: &Path,
        author: &str,
        work: &str,
        config: &ChunkerConfig,
    ) -> Result<Vec<CorpusParagraph>, IngestError> {
        let plain = PlainTextIngestor;
        let mut all: Vec<CorpusParagraph> = Vec::new();

        for entry in WalkDir::new(path)
            .follow_links(false)
            .sort_by_file_name()
            .into_iter()
        {
            let entry = entry.map_err(|error| IngestError::ParseError(error.to_string()))?;
            let file_path = entry.path();
            if !file_path.is_file() {
                continue;
            }
            let ext = file_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_lowercase();
            if ext != "txt" {
                continue;
            }

            // Use filename (minus extension) as work title if not overridden.
            let file_work = if work.is_empty() {
                file_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            } else {
                work.to_string()
            };

            match plain.ingest(file_path, author, &file_work, config) {
                Ok(mut paras) => {
                    // Re-index so paragraph IDs remain unique across files.
                    let base = all.len();
                    for (i, para) in paras.iter_mut().enumerate() {
                        para.index = (base + i) as u32;
                        para.id = make_paragraph_id(&para.author, &para.work, base + i);
                    }
                    all.extend(paras);
                }
                Err(IngestError::EmptySource) => {
                    // Skip empty files silently.
                }
                Err(e) => return Err(e),
            }
        }

        if all.is_empty() {
            return Err(IngestError::EmptySource);
        }
        Ok(all)
    }
}
