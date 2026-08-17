use rand::Rng;
use std::time::Duration;
use tracing::warn;

use super::client::ModelClient;
use super::error::HollerError;
use super::types::{CompletionRequest, CompletionResponse};

const BASE_DELAY: Duration = Duration::from_secs(1);
const MAX_DELAY: Duration = Duration::from_secs(30);
const MAX_RETRIES: u32 = 3;
const JITTER_FRACTION: f64 = 0.3;

/// Wraps any ModelClient with retry logic.
/// Exponential backoff with 30% jitter. Retries on retriable errors only.
pub struct RetryClient<C: ModelClient> {
    inner: C,
}

impl<C: ModelClient> RetryClient<C> {
    pub fn new(inner: C) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &C {
        &self.inner
    }
}

#[async_trait::async_trait]
impl<C: ModelClient> ModelClient for RetryClient<C> {
    async fn complete(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError> {
        let mut last_error = None;

        for attempt in 0..=MAX_RETRIES {
            match self.inner.complete(request).await {
                Ok(response) => return Ok(response),
                Err(e) => {
                    if !e.is_retriable() || attempt == MAX_RETRIES {
                        return Err(e);
                    }

                    let delay = backoff_delay(attempt);
                    warn!(
                        attempt = attempt + 1,
                        max = MAX_RETRIES,
                        delay_ms = delay.as_millis() as u64,
                        error = %e,
                        "retriable error, backing off"
                    );

                    // If rate limited with a retry-after hint, use that instead
                    let actual_delay = if let HollerError::RateLimited {
                        retry_after: Some(ra),
                    } = &e
                    {
                        *ra
                    } else {
                        delay
                    };

                    tokio::time::sleep(actual_delay).await;
                    last_error = Some(e);
                }
            }
        }

        Err(last_error
            .unwrap_or_else(|| HollerError::Pipeline("retry exhausted with no error".to_string())))
    }
}

fn backoff_delay(attempt: u32) -> Duration {
    let base_ms = BASE_DELAY.as_millis() as f64 * 2.0_f64.powi(attempt as i32);
    let capped_ms = base_ms.min(MAX_DELAY.as_millis() as f64);

    let mut rng = rand::thread_rng();
    let jitter = rng.gen_range(-JITTER_FRACTION..JITTER_FRACTION);
    let jittered_ms = capped_ms * (1.0 + jitter);

    Duration::from_millis(jittered_ms.max(0.0) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_increases_exponentially() {
        let d0 = backoff_delay(0).as_millis();
        let d1 = backoff_delay(1).as_millis();
        let d2 = backoff_delay(2).as_millis();

        // With 30% jitter, delay(0) is ~1000ms, delay(1) is ~2000ms, delay(2) is ~4000ms
        // Allow wide range for jitter
        assert!((700..=1300).contains(&d0), "d0={d0}");
        assert!((1400..=2600).contains(&d1), "d1={d1}");
        assert!((2800..=5200).contains(&d2), "d2={d2}");
    }

    #[test]
    fn backoff_caps_at_max() {
        let d10 = backoff_delay(10).as_millis();
        // 2^10 * 1000 = 1024000, but capped at 30000 +/- 30% jitter
        assert!(d10 <= 39000, "d10={d10}");
    }
}
