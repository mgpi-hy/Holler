#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use chrono::Utc;
    use tempfile::TempDir;

    use crate::harness::{
        CompletionRequest, CompletionResponse, Harness, HollerError, Logger, ModelClient,
        TokenCount,
    };
    use crate::ledger::Ledger;
    use crate::types::*;

    use crate::editor::aggregator::aggregate_feedback;
    use crate::editor::test_reader::TestReaderPass;

    // ------- Mocks -------

    struct MockModelClient {
        responses: Vec<String>,
        call_count: AtomicUsize,
    }

    impl MockModelClient {
        fn new(responses: Vec<String>) -> Self {
            Self {
                responses,
                call_count: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl ModelClient for MockModelClient {
        async fn complete(
            &self,
            _request: &CompletionRequest,
        ) -> Result<CompletionResponse, HollerError> {
            let idx = self.call_count.fetch_add(1, Ordering::SeqCst);
            let text = self
                .responses
                .get(idx % self.responses.len())
                .cloned()
                .unwrap_or_else(|| format!("mock response {}", idx));

            Ok(CompletionResponse {
                text,
                token_count: TokenCount {
                    input: 100,
                    output: 50,
                },
                model: ModelId::from("mock-model"),
                request_id: format!("mock-{}", idx),
                timestamp: Utc::now(),
            })
        }
    }

    fn test_harness(responses: Vec<String>) -> Arc<Harness> {
        let log_path = std::env::temp_dir()
            .join("holler_editor_tests")
            .join(format!("test_{}.jsonl", uuid::Uuid::new_v4()));
        let _ = std::fs::create_dir_all(log_path.parent().unwrap());

        let client = Arc::new(MockModelClient::new(responses));
        let logger = Logger::new(log_path);
        Arc::new(Harness::new(client, logger, 10))
    }

    async fn save_drafted_paragraph(ledger: &Ledger, scene_id: &str, text: &str) -> ParagraphId {
        let id = ParagraphId::new();
        let record = ParagraphRecord {
            id: id.clone(),
            scene_id: SceneId::from(scene_id),
            register: "sparse".to_string(),
            is_dialogue: false,
            is_disposable: false,
            annotations: Annotations {
                foreshadowing: vec![],
                motifs: vec![],
                purpose: "test".to_string(),
            },
            versions: vec![Version {
                number: 1,
                text: text.to_string(),
                source: VersionSource::Drafted,
                timestamp: Utc::now(),
            }],
            current_version: 1,
        };
        ledger.save_paragraph(&record).await.unwrap();
        id
    }

    // ===================================================================
    // UNIT TESTS: Aggregator
    // ===================================================================

    #[tokio::test]
    async fn aggregator_filters_flattening_feedback() {
        let p1 = ParagraphId::from("p1");

        let feedbacks = vec![
            ReaderFeedback {
                reader_id: "r1".to_string(),
                overall_rating: 7,
                structural_issues: vec![],
                prose_issues: vec![Issue {
                    id: IssueId::new(),
                    paragraphs: vec![p1.clone()],
                    severity: Severity::Minor,
                    description: "Style is too unusual, make it more conventional".to_string(),
                }],
                strengths: vec![],
                emotional_response: "ok".to_string(),
            },
            ReaderFeedback {
                reader_id: "r2".to_string(),
                overall_rating: 8,
                structural_issues: vec![Issue {
                    id: IssueId::new(),
                    paragraphs: vec![p1.clone()],
                    severity: Severity::Major,
                    description: "Thread dropped after paragraph 3".to_string(),
                }],
                prose_issues: vec![],
                strengths: vec![],
                emotional_response: "good".to_string(),
            },
        ];

        let aggregated = aggregate_feedback(&feedbacks);

        // Flattening feedback should be filtered out
        assert_eq!(aggregated.len(), 1);
        assert!(aggregated[0].description.contains("Thread dropped"));
        assert!(aggregated[0].is_structural);
    }

    #[tokio::test]
    async fn aggregator_ranks_structural_over_prose() {
        let p1 = ParagraphId::from("p1");
        let p2 = ParagraphId::from("p2");

        let feedbacks = vec![ReaderFeedback {
            reader_id: "r1".to_string(),
            overall_rating: 6,
            structural_issues: vec![Issue {
                id: IssueId::new(),
                paragraphs: vec![p1.clone()],
                severity: Severity::Major,
                description: "Plot contradiction".to_string(),
            }],
            prose_issues: vec![Issue {
                id: IssueId::new(),
                paragraphs: vec![p2.clone()],
                severity: Severity::Critical,
                description: "Confusing pronoun referent".to_string(),
            }],
            strengths: vec![],
            emotional_response: "mixed".to_string(),
        }];

        let aggregated = aggregate_feedback(&feedbacks);
        assert_eq!(aggregated.len(), 2);
        // Structural should come first regardless of severity
        assert!(aggregated[0].is_structural);
        assert!(!aggregated[1].is_structural);
    }

    #[tokio::test]
    async fn aggregator_merges_overlapping_issues() {
        let p1 = ParagraphId::from("p1");

        let feedbacks = vec![
            ReaderFeedback {
                reader_id: "r1".to_string(),
                overall_rating: 6,
                structural_issues: vec![Issue {
                    id: IssueId::new(),
                    paragraphs: vec![p1.clone()],
                    severity: Severity::Minor,
                    description: "Short description".to_string(),
                }],
                prose_issues: vec![],
                strengths: vec![],
                emotional_response: "".to_string(),
            },
            ReaderFeedback {
                reader_id: "r2".to_string(),
                overall_rating: 7,
                structural_issues: vec![Issue {
                    id: IssueId::new(),
                    paragraphs: vec![p1.clone()],
                    severity: Severity::Major,
                    description: "Much longer description of the same problem in paragraph 1"
                        .to_string(),
                }],
                prose_issues: vec![],
                strengths: vec![],
                emotional_response: "".to_string(),
            },
        ];

        let aggregated = aggregate_feedback(&feedbacks);
        assert_eq!(aggregated.len(), 1);
        assert_eq!(aggregated[0].agreement_count, 2);
        // Should keep the longer description
        assert!(aggregated[0].description.contains("Much longer"));
        // Should escalate severity to Major
        assert_eq!(aggregated[0].severity, Severity::Major);
    }

    #[tokio::test]
    async fn aggregator_empty_feedbacks() {
        let aggregated = aggregate_feedback(&[]);
        assert!(aggregated.is_empty());
    }

    // ===================================================================
    // INTEGRATION TESTS: Test Reader
    // ===================================================================

    #[tokio::test]
    async fn test_reader_collects_structured_feedback() {
        let harness = test_harness(vec![
            r#"{
                "overall_rating": 7,
                "structural_issues": [
                    {"severity": "major", "paragraph_indices": [0], "description": "weak opening"}
                ],
                "prose_issues": [],
                "strengths": ["strong dialogue"],
                "emotional_response": "engaged"
            }"#
            .to_string(),
        ]);

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        save_drafted_paragraph(&ledger, "s1", "The door opened.").await;
        save_drafted_paragraph(&ledger, "s1", "She walked in.").await;

        let reader = TestReaderPass::new(harness, vec![ModelId::from("mock-reader")]);

        let feedbacks = reader.run(&ledger).await.unwrap();
        assert_eq!(feedbacks.len(), 1);
        assert_eq!(feedbacks[0].overall_rating, 7);
        assert_eq!(feedbacks[0].structural_issues.len(), 1);
        assert_eq!(feedbacks[0].strengths, vec!["strong dialogue".to_string()]);
    }

    #[tokio::test]
    async fn test_reader_empty_story_errors() {
        let harness = test_harness(vec![]);

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        let reader = TestReaderPass::new(harness, vec![ModelId::from("mock-reader")]);

        let result = reader.run(&ledger).await;
        assert!(result.is_err());
    }
}
