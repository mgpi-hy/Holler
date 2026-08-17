use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tracing::{info, warn};

use super::client::ModelClient;
use super::error::HollerError;
use super::logger::{LogEntry, Logger};
use super::types::{CallContext, CompletionRequest, CompletionResponse};

/// Spread applied around `request.temperature` to produce per-candidate
/// temperatures in `complete_n`. SPEC canon: base 0.9 yields [0.7, 0.9, 1.1].
pub const LOOM_TEMPERATURE_SPREAD: f32 = 0.2;

/// Generate `n` temperatures centered on `base`, spanning `base ± LOOM_TEMPERATURE_SPREAD`.
/// Clamped to [0.0, 2.0]. For n=1 returns [base]. For n=3 returns
/// [base-spread, base, base+spread] — SPEC's [0.7, 0.9, 1.1] when base=0.9.
pub fn loom_temperature_sweep(base: f32, n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![base.clamp(0.0, 2.0)];
    }
    let spread = LOOM_TEMPERATURE_SPREAD;
    let low = base - spread;
    let high = base + spread;
    let step = (high - low) / (n - 1) as f32;
    (0..n)
        .map(|i| (low + step * i as f32).clamp(0.0, 2.0))
        .collect()
}

/// The top-level API layer. Every model call in HOLLER flows through here.
/// Wraps a ModelClient (already retry-wrapped) with logging.
pub struct Harness {
    client: Arc<dyn ModelClient>,
    logger: Logger,
    concurrency_limit: Arc<Semaphore>,
}

impl Harness {
    pub fn new(client: Arc<dyn ModelClient>, logger: Logger, max_concurrent: usize) -> Self {
        Self {
            client,
            logger,
            concurrency_limit: Arc::new(Semaphore::new(max_concurrent)),
        }
    }

    /// Make a single completion call. Logs request + response.
    pub async fn complete(
        &self,
        request: &CompletionRequest,
        context: &CallContext,
    ) -> Result<CompletionResponse, HollerError> {
        let _permit = self
            .concurrency_limit
            .acquire()
            .await
            .map_err(|_| HollerError::Pipeline("semaphore closed".to_string()))?;
        let start = Instant::now();

        let result = self.client.complete(request).await;
        let duration_ms = start.elapsed().as_millis() as u64;

        let entry = LogEntry {
            timestamp: chrono::Utc::now(),
            context: context.clone(),
            request: request.clone(),
            response: result.as_ref().ok().cloned(),
            error: result.as_ref().err().map(|e| e.to_string()),
            duration_ms,
        };

        self.logger.log(&entry).await?;

        info!(
            stage = %context.stage,
            module = %context.module,
            model = %request.model,
            duration_ms,
            ok = result.is_ok(),
            "API call"
        );

        result
    }

    /// Generate N completions in parallel. Each call is independently logged.
    /// Collects all successes; only fails if ALL calls fail (returns last error).
    ///
    /// Applies Loom temperature variance: the N candidates are dispatched at
    /// temperatures centered on `request.temperature` with spread
    /// `LOOM_TEMPERATURE_SPREAD` (0.2). For a base of 0.9 this yields
    /// [0.7, 0.9, 1.1] — the SPEC canonical sweep. For register-specific
    /// bases the variance preserves the register's character while still
    /// guaranteeing at least one wild candidate.
    pub async fn complete_n(
        &self,
        request: &CompletionRequest,
        n: usize,
        context: &CallContext,
    ) -> Result<Vec<CompletionResponse>, HollerError> {
        let temperatures = loom_temperature_sweep(request.temperature, n);
        let mut join_set = JoinSet::new();

        for (i, temperature) in temperatures.into_iter().enumerate() {
            let client = Arc::clone(&self.client);
            let semaphore = Arc::clone(&self.concurrency_limit);
            let mut req = request.clone();
            req.temperature = temperature;
            let ctx = CallContext {
                stage: context.stage.clone(),
                module: format!("{}[{}]", context.module, i),
            };

            join_set.spawn(async move {
                let _permit = semaphore.acquire().await.expect("semaphore closed");
                let start = Instant::now();
                let result = client.complete(&req).await;
                let duration_ms = start.elapsed().as_millis() as u64;
                (result, req, ctx, duration_ms)
            });
        }

        let mut responses = Vec::with_capacity(n);
        let mut last_error = None;

        while let Some(join_result) = join_set.join_next().await {
            let (result, req, ctx, duration_ms) =
                join_result.map_err(|e| HollerError::Pipeline(format!("join error: {e}")))?;

            let entry = LogEntry {
                timestamp: chrono::Utc::now(),
                context: ctx,
                request: req,
                response: result.as_ref().ok().cloned(),
                error: result.as_ref().err().map(|e| e.to_string()),
                duration_ms,
            };

            self.logger.log(&entry).await?;

            match result {
                Ok(resp) => responses.push(resp),
                Err(e) => {
                    warn!(error = %e, "one of {n} parallel calls failed");
                    last_error = Some(e);
                }
            }
        }

        if responses.is_empty() {
            Err(last_error.unwrap_or_else(|| {
                HollerError::Pipeline("all parallel calls failed with no error".to_string())
            }))
        } else {
            Ok(responses)
        }
    }
}
