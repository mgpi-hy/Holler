#[cfg(test)]
mod tests {
    use std::collections::HashMap;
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
    use crate::loom::{Loom, Selection, Selector};
    use crate::orchestrator::Orchestrator;
    use crate::types::*;

    use crate::revision::coherency::CoherencyChecker;
    use crate::revision::pipeline::{RevisionPipeline, RevisionPipelineConfig};
    use crate::revision::revisor::Revisor;
    use crate::revision::routing;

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

    struct MockSelector {
        pick_index: usize,
    }

    #[async_trait]
    impl Selector for MockSelector {
        async fn select(
            &self,
            candidates: &[String],
            _context: &str,
        ) -> Result<Selection, HollerError> {
            let index = self.pick_index.min(candidates.len().saturating_sub(1));
            Ok(Selection {
                index,
                rationale: "mock selection".to_string(),
            })
        }
    }

    fn test_harness(responses: Vec<String>) -> Arc<Harness> {
        let log_path = std::env::temp_dir()
            .join("holler_revision_tests")
            .join(format!("test_{}.jsonl", uuid::Uuid::new_v4()));
        let _ = std::fs::create_dir_all(log_path.parent().unwrap());

        let client = Arc::new(MockModelClient::new(responses));
        let logger = Logger::new(log_path);
        Arc::new(Harness::new(client, logger, 10))
    }

    fn test_register_map() -> RegisterMap {
        let mut registers = HashMap::new();
        registers.insert(
            "spare".to_string(),
            RegisterConfig {
                description: None,
                model: ModelId::from("qwen-2b"),
                lora: LoraId::from("spare-lora"),
                candidates: 3,
                temperature: 0.6,
                repetition_penalty: 1.1,
            },
        );
        registers.insert(
            "dense".to_string(),
            RegisterConfig {
                description: None,
                model: ModelId::from("qwen-4b"),
                lora: LoraId::from("dense-lora"),
                candidates: 2,
                temperature: 0.7,
                repetition_penalty: 1.2,
            },
        );
        RegisterMap { registers }
    }

    fn test_pipeline_config() -> PipelineConfig {
        PipelineConfig {
            models: ModelAssignments {
                author: ModelId::from("mock-opus"),
                agent_team: vec![],
                dialogue: ModelId::from("mock-dialogue"),
                revision_simple: ModelId::from("qwen-2b"),
                revision_complex: ModelId::from("qwen-9b"),
                readers: vec![],
                blind_reviewers: vec![],
            },
            loom: LoomConfig {
                dialogue_candidates: 3,
                revision_2b_candidates: 3,
                revision_4b_candidates: 2,
                revision_9b_candidates: 1,
                outline_candidates: 3,
            },
            revision: RevisionConfig {
                coherency_check_interval: 5,
                max_targeted_loops: 2,
            },
            ending: EndingConfig {
                disposable_paragraphs: 2,
            },
        }
    }

    async fn save_drafted_paragraph(
        ledger: &Ledger,
        scene_id: &str,
        register: &str,
        text: &str,
    ) -> ParagraphId {
        let id = ParagraphId::new();
        let record = ParagraphRecord {
            id: id.clone(),
            scene_id: SceneId::from(scene_id),
            register: register.to_string(),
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
    // UNIT TESTS: Routing
    // ===================================================================

    #[tokio::test]
    async fn routing_lookup_existing_register() {
        let map = test_register_map();
        let config = routing::lookup_register(&map, "spare");
        assert!(config.is_some());
        assert_eq!(config.unwrap().lora, LoraId::from("spare-lora"));
    }

    #[tokio::test]
    async fn routing_lookup_missing_register() {
        let map = test_register_map();
        assert!(routing::lookup_register(&map, "nonexistent").is_none());
    }

    #[tokio::test]
    async fn routing_build_request_has_lora_adapter() {
        let map = test_register_map();
        let config = routing::lookup_register(&map, "spare").unwrap();
        let request = routing::build_revision_request(
            "The fire burned.",
            "spare",
            config,
            &Scene::default(),
            &StoryMetadata::default(),
            None,
        );

        assert_eq!(request.lora_adapter, Some(LoraId::from("spare-lora")));
        assert_eq!(request.model, ModelId::from("qwen-2b"));
        assert_eq!(request.temperature, 0.6);
        let prompt = request.system_prompt.unwrap();
        assert!(
            prompt.contains("Spare register"),
            "prompt should include the spare register description, got: {prompt}"
        );
    }

    #[tokio::test]
    async fn routing_uses_discovered_register_description() {
        let mut config = test_register_map().registers["dense"].clone();
        config.description = Some("High clause depth with restrained punctuation.".to_string());
        let request = routing::build_revision_request(
            "The fire burned.",
            "dynamic-register",
            &config,
            &Scene::default(),
            &StoryMetadata::default(),
            None,
        );
        assert!(
            request
                .system_prompt
                .as_deref()
                .unwrap()
                .starts_with("High clause depth with restrained punctuation.")
        );
    }

    #[tokio::test]
    async fn routing_selection_context_includes_original() {
        let ctx = routing::build_selection_context("The fire burned.", "spare", 0, 10);
        assert!(ctx.contains("The fire burned."));
        assert!(ctx.contains("spare"));
        assert!(
            ctx.contains("no inherent advantage"),
            "selection context should frame the original as having no inherent advantage, got: {ctx}"
        );
    }

    // ===================================================================
    // UNIT TESTS: Revisor
    // ===================================================================

    #[tokio::test]
    async fn revisor_keeps_original_when_selector_picks_zero() {
        // Mock: LoRA generates 3 candidates, then selector picks candidate 0 (original)
        let harness = test_harness(vec![
            "LoRA revision A.".to_string(),
            "LoRA revision B.".to_string(),
            "LoRA revision C.".to_string(),
        ]);

        // Selector picks index 0 = original
        let selector: Arc<dyn Selector> = Arc::new(MockSelector { pick_index: 0 });
        let loom = Arc::new(Loom::new(harness, selector));
        let revisor = Revisor::new(loom, test_register_map());

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        let pid = save_drafted_paragraph(&ledger, "s1", "spare", "Original text.").await;

        let outcome = revisor.revise_paragraph(&pid, &ledger, 0, 1).await.unwrap();

        // Should keep original
        assert!(matches!(
            outcome,
            crate::revision::revisor::RevisionOutcome::KeptOriginal
        ));

        // Text should be unchanged
        let text = ledger.get_paragraph_text(&pid).await.unwrap().unwrap();
        assert_eq!(text, "Original text.");
    }

    #[tokio::test]
    async fn revisor_applies_revision_when_selector_picks_nonzero() {
        // Mock: LoRA generates 3 candidates, then selector picks candidate 1
        // (which is index 2 in the all_candidates array since original is at 0)
        let harness = test_harness(vec![
            "LoRA revision A.".to_string(),
            "LoRA revision B.".to_string(),
            "LoRA revision C.".to_string(),
        ]);

        // Selector picks index 1 = first LoRA candidate
        let selector: Arc<dyn Selector> = Arc::new(MockSelector { pick_index: 1 });
        let loom = Arc::new(Loom::new(harness, selector));
        let revisor = Revisor::new(loom, test_register_map());

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        let pid = save_drafted_paragraph(&ledger, "s1", "spare", "Original text.").await;

        let outcome = revisor.revise_paragraph(&pid, &ledger, 0, 1).await.unwrap();

        assert!(matches!(
            outcome,
            crate::revision::revisor::RevisionOutcome::Revised { .. }
        ));

        // Text should be updated
        let record = ledger.get_paragraph(&pid).await.unwrap().unwrap();
        assert_eq!(record.current_version, 2);
        assert_ne!(record.current_text().unwrap(), "Original text.");
    }

    #[tokio::test]
    async fn revisor_skips_unknown_register() {
        let harness = test_harness(vec![]);
        let selector: Arc<dyn Selector> = Arc::new(MockSelector { pick_index: 0 });
        let loom = Arc::new(Loom::new(harness, selector));
        let revisor = Revisor::new(loom, test_register_map());

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        let pid = save_drafted_paragraph(&ledger, "s1", "unknown_register", "Some text.").await;

        let outcome = revisor.revise_paragraph(&pid, &ledger, 0, 1).await.unwrap();

        assert!(matches!(
            outcome,
            crate::revision::revisor::RevisionOutcome::KeptOriginal
        ));
    }

    // ===================================================================
    // UNIT TESTS: Coherency
    // ===================================================================

    #[tokio::test]
    async fn coherency_passes_on_good_block() {
        let harness = test_harness(vec![r#"{"passed": true}"#.to_string()]);

        let checker = CoherencyChecker::new(harness, ModelId::from("opus"));

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        let p1 = save_drafted_paragraph(&ledger, "s1", "spare", "The door opened.").await;
        let p2 = save_drafted_paragraph(&ledger, "s1", "spare", "She stepped inside.").await;

        let result = checker.check_block(&[p1, p2], &ledger, 0).await.unwrap();

        assert!(result.passed);
        assert!(result.issues.is_empty());
    }

    #[tokio::test]
    async fn coherency_detects_issues() {
        let harness = test_harness(vec![
            r#"{"passed": false, "issues": [{"paragraph": "[P2]", "description": "register shift"}]}"#.to_string(),
        ]);

        let checker = CoherencyChecker::new(harness, ModelId::from("opus"));

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        let p1 = save_drafted_paragraph(&ledger, "s1", "spare", "The door opened.").await;
        let p2 = save_drafted_paragraph(&ledger, "s1", "spare", "She stepped inside.").await;

        let result = checker
            .check_block(&[p1, p2.clone()], &ledger, 0)
            .await
            .unwrap();

        assert!(!result.passed);
        assert_eq!(result.issues.len(), 1);
        assert_eq!(result.issues[0].paragraph_id, p2);
        assert!(result.issues[0].description.contains("register shift"));
    }

    #[tokio::test]
    async fn coherency_empty_block_passes() {
        let harness = test_harness(vec![]);
        let checker = CoherencyChecker::new(harness, ModelId::from("opus"));

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        let result = checker.check_block(&[], &ledger, 0).await.unwrap();
        assert!(result.passed);
    }

    #[tokio::test]
    async fn coherency_rollback_reverts_version() {
        let harness = test_harness(vec![]);
        let checker = CoherencyChecker::new(harness, ModelId::from("opus"));

        let tmp = TempDir::new().unwrap();
        let ledger = Ledger::new(tmp.path());
        ledger.init().await.unwrap();

        let pid = save_drafted_paragraph(&ledger, "s1", "spare", "Original.").await;

        // Add a revision (version 2)
        ledger
            .update_paragraph(
                &pid,
                "Bad revision.".to_string(),
                VersionSource::Revised {
                    lora: LoraId::from("test"),
                    model: ModelId::from("test"),
                },
            )
            .await
            .unwrap();

        let record = ledger.get_paragraph(&pid).await.unwrap().unwrap();
        assert_eq!(record.current_version, 2);
        assert_eq!(record.current_text().unwrap(), "Bad revision.");

        // Roll back
        let issues = vec![crate::revision::coherency::CoherencyIssue {
            paragraph_id: pid.clone(),
            description: "register shift".to_string(),
        }];

        let rolled = checker.rollback_failed(&issues, &ledger).await.unwrap();
        assert_eq!(rolled.len(), 1);

        // Verify rollback: should be back to "Original." content
        let record = ledger.get_paragraph(&pid).await.unwrap().unwrap();
        assert_eq!(record.current_text().unwrap(), "Original.");
    }

    // ===================================================================
    // INTEGRATION TESTS
    // ===================================================================

    #[tokio::test]
    async fn integration_full_revision_pipeline() {
        // 3 paragraphs. Mock responses:
        // For each paragraph: 3 LoRA candidates (from weave), then selector call
        // Selector picks index 1 (first LoRA revision)
        // Then coherency check at the end
        let harness = test_harness(vec![
            // Para 1: 3 LoRA candidates
            "Revised para 1 A.".to_string(),
            "Revised para 1 B.".to_string(),
            "Revised para 1 C.".to_string(),
            // Para 1: selector (picks from [original, A, B, C])
            r#"{"index": 1, "rationale": "better register"}"#.to_string(),
            // Para 2: 3 LoRA candidates
            "Revised para 2 A.".to_string(),
            "Revised para 2 B.".to_string(),
            "Revised para 2 C.".to_string(),
            // Para 2: selector
            r#"{"index": 1, "rationale": "better register"}"#.to_string(),
            // Para 3: 3 LoRA candidates
            "Revised para 3 A.".to_string(),
            "Revised para 3 B.".to_string(),
            "Revised para 3 C.".to_string(),
            // Para 3: selector
            r#"{"index": 1, "rationale": "better register"}"#.to_string(),
            // Coherency check (passes)
            r#"{"passed": true}"#.to_string(),
        ]);

        let selector: Arc<dyn Selector> = Arc::new(MockSelector { pick_index: 1 });

        let tmp = TempDir::new().unwrap();
        let config = test_pipeline_config();
        let mut orch = Orchestrator::new(tmp.path(), config.clone());
        orch.init_project().await.unwrap();

        // Save a story map (needed for ledger structure)
        let story_map = StoryMap {
            metadata: StoryMetadata {
                title: "Test".to_string(),
                premise: "Testing.".to_string(),
                target_length: 1000,
                registers: vec!["spare".to_string()],
                structural_authors: vec![],
                disposable_ending_count: 0,
                desire: String::new(),
                obstacle: String::new(),
                stakes: String::new(),
                desire_type: DesireType::default(),
            },
            characters: vec![],
            scenes: vec![Scene {
                id: SceneId::from("s1"),
                summary: "test scene".to_string(),
                purpose: "test".to_string(),
                register: "spare".to_string(),
                characters_present: vec![],
                foreshadowing_plants: vec![],
                foreshadowing_payoffs: vec![],
                motifs: vec![],
                emotional_target: "neutral".to_string(),
                precedes: None,
                estimated_paragraphs: 3,
                ..Default::default()
            }],
            threads: vec![],
            motifs: vec![],
            beats: vec![],
            ..Default::default()
        };
        orch.ledger().save_story_map(&story_map).await.unwrap();

        // Create 3 drafted paragraphs
        let p1 = save_drafted_paragraph(orch.ledger(), "s1", "spare", "Original one.").await;
        let p2 = save_drafted_paragraph(orch.ledger(), "s1", "spare", "Original two.").await;
        let p3 = save_drafted_paragraph(orch.ledger(), "s1", "spare", "Original three.").await;

        // Register them as Drafted
        orch.register_chunk(p1.clone(), ChunkState::Drafted);
        orch.register_chunk(p2.clone(), ChunkState::Drafted);
        orch.register_chunk(p3.clone(), ChunkState::Drafted);

        // Run revision pipeline
        let revision_config = RevisionPipelineConfig {
            coherency_check_interval: 5,
            max_retries: 3,
            author_model: ModelId::from("mock-opus"),
            python_command: "python".to_string(),
            stylometric_max_iterations: 3,
            stylometric_convergence: 0.8,
        };

        let pipeline =
            RevisionPipeline::new(harness, selector, test_register_map(), revision_config);

        pipeline.execute(&mut orch).await.unwrap();

        // All chunks should be Revised
        assert!(matches!(
            orch.chunk_state(&p1),
            Some(ChunkState::Revised { .. })
        ));
        assert!(matches!(
            orch.chunk_state(&p2),
            Some(ChunkState::Revised { .. })
        ));
        assert!(matches!(
            orch.chunk_state(&p3),
            Some(ChunkState::Revised { .. })
        ));
    }

    #[tokio::test]
    async fn integration_resume_skips_already_revised() {
        let harness = test_harness(vec![
            // Only para 3 needs revision (2 LoRA candidates since "dense" has candidates=2)
            "Revised para 3 A.".to_string(),
            "Revised para 3 B.".to_string(),
            // Selector for para 3
            r#"{"index": 1, "rationale": "better"}"#.to_string(),
            // Coherency check
            r#"{"passed": true}"#.to_string(),
        ]);

        let selector: Arc<dyn Selector> = Arc::new(MockSelector { pick_index: 1 });

        let tmp = TempDir::new().unwrap();
        let config = test_pipeline_config();
        let mut orch = Orchestrator::new(tmp.path(), config);
        orch.init_project().await.unwrap();

        // Create 3 paragraphs, first 2 already revised
        let p1 = save_drafted_paragraph(orch.ledger(), "s1", "spare", "Already revised 1.").await;
        let p2 = save_drafted_paragraph(orch.ledger(), "s1", "spare", "Already revised 2.").await;
        let p3 = save_drafted_paragraph(orch.ledger(), "s1", "dense", "Needs revision.").await;

        orch.register_chunk(p1.clone(), ChunkState::Revised { version: 2 });
        orch.register_chunk(p2.clone(), ChunkState::Revised { version: 2 });
        orch.register_chunk(p3.clone(), ChunkState::Drafted);

        let revision_config = RevisionPipelineConfig {
            coherency_check_interval: 10,
            max_retries: 3,
            author_model: ModelId::from("mock-opus"),
            python_command: "python".to_string(),
            stylometric_max_iterations: 3,
            stylometric_convergence: 0.8,
        };

        let pipeline =
            RevisionPipeline::new(harness, selector, test_register_map(), revision_config);

        pipeline.execute(&mut orch).await.unwrap();

        // p1 and p2 should still be Revised (untouched)
        assert!(matches!(
            orch.chunk_state(&p1),
            Some(ChunkState::Revised { version: 2 })
        ));
        assert!(matches!(
            orch.chunk_state(&p2),
            Some(ChunkState::Revised { version: 2 })
        ));
        // p3 should now be Revised
        assert!(matches!(
            orch.chunk_state(&p3),
            Some(ChunkState::Revised { .. })
        ));
    }
}
