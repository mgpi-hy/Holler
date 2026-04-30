#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use chrono::Utc;

    use crate::harness::{
        CallContext, CompletionRequest, CompletionResponse, Harness, HollerError, Logger, Message,
        ModelClient, Role, TokenCount,
    };
    use crate::loom::Loom;
    use crate::loom::dialoom::{
        DialogueCharacter, parse_speaker_decision, truncate_for_interruption,
    };
    use crate::loom::selector::{Selection, Selector, parse_selection};
    use crate::types::*;

    // ------- Mocks -------

    /// A mock model client that returns predetermined responses in order.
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

    /// A mock selector that always picks the configured index.
    struct MockSelector {
        pick_index: usize,
    }

    impl MockSelector {
        fn new(pick_index: usize) -> Self {
            Self { pick_index }
        }
    }

    #[async_trait]
    impl Selector for MockSelector {
        async fn select(
            &self,
            candidates: &[String],
            _context: &str,
        ) -> Result<Selection, HollerError> {
            let index = self.pick_index.min(candidates.len() - 1);
            Ok(Selection {
                index,
                rationale: format!("mock selected index {}", index),
            })
        }
    }

    fn test_harness(responses: Vec<String>) -> Arc<Harness> {
        let log_path = std::env::temp_dir()
            .join("holler_loom_tests")
            .join(format!("test_{}.jsonl", uuid::Uuid::new_v4()));
        let _ = std::fs::create_dir_all(log_path.parent().unwrap());

        let client = Arc::new(MockModelClient::new(responses));
        let logger = Logger::new(log_path);
        Arc::new(Harness::new(client, logger, 10))
    }

    fn test_request() -> CompletionRequest {
        CompletionRequest {
            model: ModelId::from("test-model"),
            system_prompt: None,
            messages: vec![Message {
                role: Role::User,
                content: "test".to_string(),
            }],
            temperature: 0.7,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 100,
            lora_adapter: None,
            effort: None,
        }
    }

    fn test_call_context() -> CallContext {
        CallContext {
            stage: "test".to_string(),
            module: "loom_test".to_string(),
        }
    }

    // ------- parse_selection tests -------

    #[test]
    fn parse_selection_valid_json() {
        let result = parse_selection(r#"{"index": 1, "rationale": "better imagery"}"#, 3).unwrap();
        assert_eq!(result.index, 1);
        assert_eq!(result.rationale, "better imagery");
    }

    #[test]
    fn parse_selection_embedded_json() {
        let result = parse_selection(
            r#"Here is my selection: {"index": 2, "rationale": "strongest voice"} done"#,
            3,
        )
        .unwrap();
        assert_eq!(result.index, 2);
    }

    #[test]
    fn parse_selection_out_of_bounds() {
        let result = parse_selection(r#"{"index": 5, "rationale": "oops"}"#, 3);
        assert!(result.is_err());
    }

    #[test]
    fn parse_selection_no_json() {
        let result = parse_selection("I think candidate 1 is best", 3);
        assert!(result.is_err());
    }

    #[test]
    fn parse_selection_error_handles_utf8_boundary() {
        let response = "a".to_string() + &"\u{00e9}".repeat(100);

        let result = parse_selection(&response, 3);
        assert!(result.is_err());
    }

    #[test]
    fn parse_selection_missing_rationale_gets_default() {
        let result = parse_selection(r#"{"index": 0}"#, 3).unwrap();
        assert_eq!(result.index, 0);
        assert_eq!(result.rationale, "no rationale given");
    }

    // ------- truncate_for_interruption tests -------

    #[test]
    fn truncate_long_sentence() {
        let result = truncate_for_interruption("I was going to tell you about the fire");
        // 8 words, cut at 5 (2/3 of 8)
        assert!(result.ends_with('—'));
        assert!(!result.contains("fire"));
    }

    #[test]
    fn truncate_short_sentence() {
        let result = truncate_for_interruption("Wait no");
        assert!(result.ends_with('—'));
        assert!(result.contains("Wait"));
    }

    #[test]
    fn truncate_strips_trailing_punctuation() {
        let result = truncate_for_interruption("I was going to tell you about the fire, actually.");
        assert!(result.ends_with('—'));
        // Should not end with punctuation before the dash
        assert!(!result.contains(".—"));
    }

    // ------- parse_speaker_decision tests -------

    #[test]
    fn parse_speaker_exact_match() {
        let chars = vec![
            make_dialogue_char("char_001", "Maren"),
            make_dialogue_char("char_002", "Elias"),
        ];

        let result = parse_speaker_decision(
            r#"{"speaker": "Elias", "interrupts": false, "end_dialogue": false}"#,
            &chars,
        )
        .unwrap();

        assert_eq!(result.character_id, CharacterId::from("char_002"));
        assert!(!result.interrupts);
        assert!(!result.end_dialogue);
    }

    #[test]
    fn parse_speaker_case_insensitive() {
        let chars = vec![make_dialogue_char("char_001", "Maren")];

        let result = parse_speaker_decision(
            r#"{"speaker": "maren", "interrupts": true, "end_dialogue": false}"#,
            &chars,
        )
        .unwrap();

        assert_eq!(result.character_id, CharacterId::from("char_001"));
        assert!(result.interrupts);
    }

    #[test]
    fn parse_speaker_fallback_to_first() {
        let chars = vec![
            make_dialogue_char("char_001", "Maren"),
            make_dialogue_char("char_002", "Elias"),
        ];

        let result = parse_speaker_decision("garbage response", &chars).unwrap();
        assert_eq!(result.character_id, CharacterId::from("char_001"));
    }

    #[test]
    fn parse_speaker_fallback_handles_utf8_boundary() {
        let chars = vec![make_dialogue_char("char_001", "Maren")];
        let response = "a".to_string() + &"\u{00e9}".repeat(50);

        let result = parse_speaker_decision(&response, &chars).unwrap();

        assert_eq!(result.character_id, CharacterId::from("char_001"));
    }

    #[test]
    fn parse_speaker_no_characters_errors() {
        let result = parse_speaker_decision(
            r#"{"speaker": "Nobody", "interrupts": false, "end_dialogue": false}"#,
            &[],
        );
        assert!(result.is_err());
    }

    fn make_dialogue_char(id: &str, name: &str) -> DialogueCharacter {
        DialogueCharacter {
            character: Character {
                id: CharacterId::from(id),
                name: name.to_string(),
                history: String::new(),
                personality: "test".to_string(),
                speech_patterns: "test".to_string(),
                mentions: vec![],
                avoids: vec![],
                relationships: HashMap::new(),
                ..Default::default()
            },
            model: ModelId::from("mock-model"),
            lora_adapter: None,
        }
    }

    // ------- Loom::weave tests -------

    #[tokio::test]
    async fn weave_single_candidate_skips_selection() {
        let harness = test_harness(vec!["The archive smelled of smoke.".to_string()]);
        let selector = Arc::new(MockSelector::new(0));
        let loom = Loom::new(harness, selector);

        let result = loom
            .weave(&test_request(), 1, "test context", &test_call_context())
            .await
            .unwrap();

        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.selected, "The archive smelled of smoke.");
        assert_eq!(result.selected_index, 0);
        assert!(result.rationale.contains("single candidate"));
    }

    #[tokio::test]
    async fn weave_multiple_candidates_uses_selector() {
        let harness = test_harness(vec![
            "Candidate zero.".to_string(),
            "Candidate one.".to_string(),
            "Candidate two.".to_string(),
        ]);
        let selector = Arc::new(MockSelector::new(2));
        let loom = Loom::new(harness, selector);

        let result = loom
            .weave(&test_request(), 3, "test context", &test_call_context())
            .await
            .unwrap();

        assert_eq!(result.candidates.len(), 3);
        assert_eq!(result.selected_index, 2);
        assert_eq!(result.selected, "Candidate two.");
    }

    #[tokio::test]
    async fn weave_selector_index_clamped() {
        // Selector wants index 5 but only 2 candidates exist
        let harness = test_harness(vec!["First.".to_string(), "Second.".to_string()]);
        let selector = Arc::new(MockSelector::new(5));
        let loom = Loom::new(harness, selector);

        let result = loom
            .weave(&test_request(), 2, "test context", &test_call_context())
            .await
            .unwrap();

        // MockSelector clamps to len-1
        assert_eq!(result.selected_index, 1);
    }

    // ------- Dialoom tests -------

    #[tokio::test]
    async fn dialoom_generates_turns() {
        // Mock responses cycle: speaker decision, then candidate lines
        // Turn 0: speaker = Maren, line candidates
        // Turn 1: speaker = Elias, end_dialogue = true, line candidates
        let harness = test_harness(vec![
            // determine_speaker for turn 0
            r#"{"speaker": "Maren", "interrupts": false, "end_dialogue": false}"#.to_string(),
            // candidate line for Maren (only 1 candidate for simplicity)
            "I found the letter.".to_string(),
            // determine_speaker for turn 1
            r#"{"speaker": "Elias", "interrupts": false, "end_dialogue": true}"#.to_string(),
            // candidate line for Elias
            "Which letter?".to_string(),
        ]);

        let selector = Arc::new(MockSelector::new(0));
        let dialoom = crate::loom::Dialoom::new(harness, selector, 1);

        let chars = vec![
            make_dialogue_char("char_001", "Maren"),
            make_dialogue_char("char_002", "Elias"),
        ];

        let result = dialoom
            .generate(
                &chars,
                "two people in an archive",
                10,
                &ModelId::from("opus"),
            )
            .await
            .unwrap();

        assert_eq!(result.turns.len(), 2);
        assert_eq!(result.turns[0].character_name, "Maren");
        assert_eq!(result.turns[0].text, "I found the letter.");
        assert_eq!(result.turns[1].character_name, "Elias");
        assert_eq!(result.turns[1].text, "Which letter?");
        assert!(result.full_text.contains("Maren: I found the letter."));
        assert!(result.full_text.contains("Elias: Which letter?"));
    }

    #[tokio::test]
    async fn dialoom_interruption_truncates() {
        let harness = test_harness(vec![
            // determine_speaker: Maren interrupts
            r#"{"speaker": "Maren", "interrupts": true, "end_dialogue": true}"#.to_string(),
            // candidate line (will be truncated)
            "I was going to tell you about the fire in the archive last night".to_string(),
        ]);

        let selector = Arc::new(MockSelector::new(0));
        let dialoom = crate::loom::Dialoom::new(harness, selector, 1);

        let chars = vec![make_dialogue_char("char_001", "Maren")];

        let result = dialoom
            .generate(&chars, "scene context", 5, &ModelId::from("opus"))
            .await
            .unwrap();

        assert_eq!(result.turns.len(), 1);
        assert!(result.turns[0].was_interrupted);
        assert!(result.turns[0].text.ends_with('—'));
        // Should be shorter than the full line
        assert!(!result.turns[0].text.contains("last night"));
    }

    #[tokio::test]
    async fn dialoom_empty_characters_errors() {
        let harness = test_harness(vec!["whatever".to_string()]);
        let selector = Arc::new(MockSelector::new(0));
        let dialoom = crate::loom::Dialoom::new(harness, selector, 1);

        let result = dialoom
            .generate(&[], "context", 5, &ModelId::from("opus"))
            .await;

        assert!(result.is_err());
    }
}
