use async_trait::async_trait;

use super::error::HollerError;
use super::types::{CompletionRequest, CompletionResponse};

/// The core abstraction: any model backend that can produce completions.
/// Both ClaudeClient and TogetherClient implement this.
#[async_trait]
pub trait ModelClient: Send + Sync {
    async fn complete(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError>;

    /// Generate N completions in parallel. Default fans out via complete().
    ///
    /// **WARNING:** This default implementation is sequential, not parallel.
    /// In production, use [`Harness::complete_n`] instead, which provides
    /// true parallel execution via `tokio::JoinSet` with per-call logging.
    /// This default exists only as a fallback for testing and simple cases.
    async fn complete_n(
        &self,
        request: &CompletionRequest,
        n: usize,
    ) -> Result<Vec<CompletionResponse>, HollerError> {
        let mut handles = Vec::with_capacity(n);
        for _ in 0..n {
            let req = request.clone();
            handles.push(req);
        }

        let mut results = Vec::with_capacity(n);
        for req in &handles {
            results.push(self.complete(req).await?);
        }
        Ok(results)
    }
}
