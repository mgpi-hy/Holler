use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

use super::error::HollerError;
use super::types::{CallContext, CompletionRequest, CompletionResponse};

/// A single entry in the JSONL log. This is the contest submission artifact.
#[derive(Debug, Serialize, Deserialize)]
pub struct LogEntry {
    pub timestamp: DateTime<Utc>,
    pub context: CallContext,
    pub request: CompletionRequest,
    pub response: Option<CompletionResponse>,
    pub error: Option<String>,
    pub duration_ms: u64,
}

/// Append-only JSONL logger. Uses tokio async IO to avoid blocking
/// the runtime. Mutex-protected so concurrent complete_n calls
/// don't interleave writes and corrupt the log.
pub struct Logger {
    path: PathBuf,
    lock: Mutex<()>,
}

impl Logger {
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            lock: Mutex::new(()),
        }
    }

    pub async fn log(&self, entry: &LogEntry) -> Result<(), HollerError> {
        let mut line = serde_json::to_string(entry)?;
        line.push('\n');
        let _guard = self.lock.lock().await;
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .await?;
        file.write_all(line.as_bytes()).await?;
        // Tokio file writes may still be buffered when `write_all` returns. Flush before
        // releasing the mutex so a following append or reader observes this complete entry.
        file.flush().await?;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}
