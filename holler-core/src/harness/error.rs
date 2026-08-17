use std::time::Duration;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HollerError {
    #[error("rate limited (retry after {retry_after:?})")]
    RateLimited { retry_after: Option<Duration> },

    #[error("server error {status}: {body}")]
    ServerError { status: u16, body: String },

    #[error("client error {status}: {body}")]
    ClientError { status: u16, body: String },

    #[error("network error: {0}")]
    Network(#[from] reqwest::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("RON error: {0}")]
    Ron(#[from] ron::Error),

    #[error("RON parse error: {0}")]
    RonSpanned(#[from] ron::de::SpannedError),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("pipeline error: {0}")]
    Pipeline(String),
}

impl HollerError {
    /// Whether the retry logic should attempt this call again.
    pub fn is_retriable(&self) -> bool {
        matches!(
            self,
            HollerError::RateLimited { .. }
                | HollerError::ServerError {
                    status: 500 | 502 | 503 | 504,
                    ..
                }
                | HollerError::ClientError { status: 503, .. }
                | HollerError::Network(_)
        )
    }
}
