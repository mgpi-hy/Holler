mod dialoom;
mod selector;
#[cfg(test)]
mod tests;

pub use dialoom::{DialogueCharacter, DialogueResult, DialogueTurn, Dialoom};
pub use selector::{OpusSelector, Selection, Selector};

use std::sync::Arc;

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError};

/// The result of a Loom weave: the selected candidate, all candidates,
/// and the selector's rationale for its choice.
#[derive(Clone, Debug)]
pub struct LoomResult {
    pub selected: String,
    pub selected_index: usize,
    pub candidates: Vec<String>,
    pub rationale: String,
}

/// The fan-out/select creative mechanism.
///
/// Spawns N parallel completion requests via the Harness, collects all
/// candidates, then passes them to a Selector (Claude Opus in production)
/// which picks the best one. Ported from Rector's ThreadPoolExecutor
/// fan-out pattern, using tokio::JoinSet under the hood (via Harness::complete_n).
pub struct Loom {
    harness: Arc<Harness>,
    selector: Arc<dyn Selector>,
}

impl Loom {
    pub fn new(harness: Arc<Harness>, selector: Arc<dyn Selector>) -> Self {
        Self { harness, selector }
    }

    /// Fan out N completions in parallel, then select the best one.
    ///
    /// - `request`: the completion request template (sent N times)
    /// - `n`: how many candidates to generate
    /// - `selection_context`: narrative context passed to the selector
    /// - `call_context`: logging context (stage + module)
    pub async fn weave(
        &self,
        request: &CompletionRequest,
        n: usize,
        selection_context: &str,
        call_context: &CallContext,
    ) -> Result<LoomResult, HollerError> {
        let responses = self.harness.complete_n(request, n, call_context).await?;
        let candidates: Vec<String> = responses.iter().map(|r| r.text.clone()).collect();

        // Single candidate: skip the selector entirely
        if candidates.len() == 1 {
            return Ok(LoomResult {
                selected: candidates[0].clone(),
                selected_index: 0,
                candidates,
                rationale: "single candidate, no selection needed".to_string(),
            });
        }

        let selection = self.selector.select(&candidates, selection_context).await?;

        Ok(LoomResult {
            selected: candidates[selection.index].clone(),
            selected_index: selection.index,
            candidates,
            rationale: selection.rationale,
        })
    }

    pub fn harness(&self) -> &Arc<Harness> {
        &self.harness
    }

    pub fn selector(&self) -> &Arc<dyn Selector> {
        &self.selector
    }
}
