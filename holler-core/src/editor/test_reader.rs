use std::sync::Arc;

use tracing::info;

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::json_utils::extract_json_object;
use crate::ledger::Ledger;
use crate::prompts::editing as prompts;
use crate::types::{Issue, IssueId, ModelId, ReaderFeedback, Severity};

/// Spawns multiple clean model instances to read the full story as fiction
/// and collect structured feedback. Each reader is independent (no shared state).
pub struct TestReaderPass {
    harness: Arc<Harness>,
    reader_models: Vec<ModelId>,
}

impl TestReaderPass {
    pub fn new(harness: Arc<Harness>, reader_models: Vec<ModelId>) -> Self {
        Self {
            harness,
            reader_models,
        }
    }

    /// Run the test reader pass: each model reads the full story and returns
    /// structured ReaderFeedback. Runs all readers in parallel.
    pub async fn run(&self, ledger: &Ledger) -> Result<Vec<ReaderFeedback>, HollerError> {
        let story_text = ledger.export_plain_text().await?;

        if story_text.is_empty() {
            return Err(HollerError::Pipeline("no story text to review".to_string()));
        }

        // Collect paragraph IDs for issue referencing
        let paragraph_ids = ledger.paragraph_ids_in_order().await?;

        // Load story map for narrative context (desire/obstacle/stakes)
        let narrative_section = match ledger.load_story_map().await? {
            Some(map) if !map.metadata.desire.is_empty() => {
                format!(
                    "\nNARRATIVE EVALUATION:\n\
                     The story was planned with these narrative elements:\n\
                     - Desire: {}\n\
                     - Obstacle: {}\n\
                     - Stakes: {}\n\
                     Evaluate whether these are present and effective in the actual story:\n\
                     - Does a character clearly WANT something? \
                       If not, flag as structural/critical: \"no clear desire.\"\n\
                     - Is something clearly PREVENTING them? \
                       If not, flag as structural/critical: \"no active obstacle.\"\n\
                     - Are there clear CONSEQUENCES for failure? \
                       If not, flag as structural/critical: \"no stakes.\"\n\
                     - Does each scene advance the central conflict? \
                       If not, flag specific scenes as structural/major: \"scene lacks forward motion.\"\n",
                    map.metadata.desire, map.metadata.obstacle, map.metadata.stakes,
                )
            }
            _ => String::new(),
        };

        let system_prompt = prompts::test_reader_system(&narrative_section);

        let mut feedbacks = Vec::with_capacity(self.reader_models.len());

        // Generate all reader requests
        let mut join_set = tokio::task::JoinSet::new();

        for (i, model) in self.reader_models.iter().enumerate() {
            let harness = Arc::clone(&self.harness);
            let model = model.clone();
            let system = system_prompt.clone();
            let story = story_text.clone();
            let para_ids = paragraph_ids.clone();
            let reader_idx = i;

            join_set.spawn(async move {
                let request = CompletionRequest {
                    model: model.clone(),
                    system_prompt: Some(system),
                    messages: vec![Message {
                        role: Role::User,
                        content: story,
                    }],
                    temperature: 0.3,
                    top_k: None,
                    top_p: None,
                    repetition_penalty: None,
                    max_tokens: 4096,
                    lora_adapter: None,
                    effort: Some("high".into()),
                };

                let call_context = CallContext {
                    stage: "TestReader".to_string(),
                    module: format!("reader[{}]", reader_idx),
                };

                let response = harness.complete(&request, &call_context).await?;
                parse_reader_feedback(&response.text, &format!("reader_{}", reader_idx), &para_ids)
            });
        }

        while let Some(result) = join_set.join_next().await {
            match result {
                Ok(Ok(feedback)) => feedbacks.push(feedback),
                Ok(Err(e)) => {
                    tracing::warn!(error = %e, "test reader failed");
                }
                Err(e) => {
                    tracing::warn!(error = %e, "test reader task panicked");
                }
            }
        }

        info!(readers = feedbacks.len(), "test reader pass complete");
        Ok(feedbacks)
    }
}

/// Parse a reader's JSON response into ReaderFeedback.
fn parse_reader_feedback(
    text: &str,
    reader_id: &str,
    paragraph_ids: &[crate::types::ParagraphId],
) -> Result<ReaderFeedback, HollerError> {
    let json_text = extract_json_object(text).unwrap_or(text);

    let value: serde_json::Value = serde_json::from_str(json_text)
        .map_err(|e| HollerError::Pipeline(format!("could not parse reader feedback: {}", e)))?;

    let overall_rating = value
        .get("overall_rating")
        .and_then(|v| v.as_u64())
        .unwrap_or(5) as u8;

    let structural_issues = parse_issues(
        value.get("structural_issues").and_then(|v| v.as_array()),
        paragraph_ids,
    );

    let prose_issues = parse_issues(
        value.get("prose_issues").and_then(|v| v.as_array()),
        paragraph_ids,
    );

    let strengths = value
        .get("strengths")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    // Prompt asks for "diagnostics" key; fall back to "emotional_response" for compat
    let emotional_response = value
        .get("diagnostics")
        .or_else(|| value.get("emotional_response"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Ok(ReaderFeedback {
        reader_id: reader_id.to_string(),
        overall_rating,
        structural_issues,
        prose_issues,
        strengths,
        emotional_response,
    })
}

fn parse_issues(
    arr: Option<&Vec<serde_json::Value>>,
    paragraph_ids: &[crate::types::ParagraphId],
) -> Vec<Issue> {
    let Some(arr) = arr else {
        return Vec::new();
    };

    arr.iter()
        .filter_map(|item| {
            let description = item
                .get("description")
                .and_then(|v| v.as_str())?
                .to_string();

            let severity = match item
                .get("severity")
                .and_then(|v| v.as_str())
                .unwrap_or("minor")
            {
                "critical" => Severity::Critical,
                "major" => Severity::Major,
                _ => Severity::Minor,
            };

            let paragraphs = item
                .get("paragraph_indices")
                .and_then(|v| v.as_array())
                .map(|indices| {
                    indices
                        .iter()
                        .filter_map(|idx| {
                            let i = idx.as_u64()? as usize;
                            paragraph_ids.get(i).cloned()
                        })
                        .collect()
                })
                .unwrap_or_default();

            Some(Issue {
                id: IssueId::new(),
                paragraphs,
                severity,
                description,
            })
        })
        .collect()
}
