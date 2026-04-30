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
    use crate::loom::{Selection, Selector};
    use crate::orchestrator::Orchestrator;
    use crate::types::*;

    use crate::integration::blind_review::BlindReview;
    use crate::integration::outliner;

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

    // MockSelector available for future end-to-end tests
    #[allow(dead_code)]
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
            .join("holler_integration_tests")
            .join(format!("test_{}.jsonl", uuid::Uuid::new_v4()));
        let _ = std::fs::create_dir_all(log_path.parent().unwrap());

        let client = Arc::new(MockModelClient::new(responses));
        let logger = Logger::new(log_path);
        Arc::new(Harness::new(client, logger, 10))
    }

    fn test_pipeline_config() -> PipelineConfig {
        PipelineConfig {
            models: ModelAssignments {
                author: ModelId::from("mock-opus"),
                agent_team: vec![],
                dialogue: ModelId::from("mock-dialogue"),
                revision_simple: ModelId::from("qwen-2b"),
                revision_complex: ModelId::from("qwen-9b"),
                readers: vec![ModelId::from("mock-reader")],
                blind_reviewers: vec![ModelId::from("mock-reviewer")],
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
                disposable_paragraphs: 1,
            },
        }
    }

    async fn save_paragraph(
        ledger: &crate::ledger::Ledger,
        scene_id: &str,
        text: &str,
    ) -> ParagraphId {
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
    // UNIT TESTS: Outliner (Story Map Parsing)
    // ===================================================================

    #[tokio::test]
    async fn parse_story_map_valid_json() {
        let json = r#"{
            "structural_authors": ["labyrinthine", "gothic"],
            "characters": [
                {
                    "name": "Maren",
                    "history": "An archivist.",
                    "personality": "determined",
                    "speech_patterns": "terse",
                    "mentions": ["fire"],
                    "avoids": ["old house"],
                    "relationships": {}
                }
            ],
            "scenes": [
                {
                    "summary": "Opening in the archive",
                    "purpose": "establish setting",
                    "register": "sparse",
                    "characters_present": ["Maren"],
                    "emotional_target": "tension",
                    "estimated_paragraphs": 5
                },
                {
                    "summary": "Discovery",
                    "purpose": "inciting incident",
                    "register": "dense",
                    "characters_present": ["Maren"],
                    "emotional_target": "shock",
                    "estimated_paragraphs": 7
                }
            ],
            "threads": [
                {
                    "description": "The missing ledger",
                    "planted_in_scene": 0,
                    "echoed_in_scenes": [1],
                    "paid_off_in_scene": 1
                }
            ],
            "motifs": [
                {
                    "description": "Dust and decay",
                    "appears_in_scenes": [0, 1]
                }
            ]
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "An archivist discovers something.",
            5000,
            &["sparse".to_string(), "dense".to_string()],
        )
        .unwrap();

        assert_eq!(story_map.characters.len(), 1);
        assert_eq!(story_map.characters[0].name, "Maren");
        assert_eq!(story_map.scenes.len(), 2);
        assert_eq!(story_map.scenes[0].register, "sparse");
        assert_eq!(story_map.scenes[1].register, "dense");
        assert!(story_map.scenes[0].precedes.is_some());
        assert!(story_map.scenes[1].precedes.is_none());
        assert_eq!(story_map.threads.len(), 1);
        assert_eq!(story_map.motifs.len(), 1);

        // Thread should be linked to scenes
        assert!(!story_map.scenes[0].foreshadowing_plants.is_empty());
        assert!(!story_map.scenes[1].foreshadowing_payoffs.is_empty());

        // Motif should appear in both scenes
        assert!(!story_map.scenes[0].motifs.is_empty());
        assert!(!story_map.scenes[1].motifs.is_empty());
    }

    #[tokio::test]
    async fn parse_story_map_minimal_json() {
        let json = r#"{
            "characters": [],
            "scenes": [{"summary": "only scene"}],
            "threads": [],
            "motifs": []
        }"#;

        let story_map =
            outliner::parse_story_map(json, "A premise.", 1000, &["default".to_string()]).unwrap();

        assert_eq!(story_map.scenes.len(), 1);
        assert_eq!(story_map.scenes[0].estimated_paragraphs, 5); // default
    }

    #[tokio::test]
    async fn parse_story_map_bad_json_errors() {
        let result = outliner::parse_story_map("not json at all", "premise", 1000, &[]);
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn parse_story_map_foil_character_round_trip() {
        let json = r#"{
            "characters": [
                {
                    "name": "Asha",
                    "role": "Protagonist",
                    "desire_surface": "recover her sister",
                    "need_buried": "accept that she can't save everyone",
                    "misbelief": "Because I failed once, I must never stop trying, therefore I cannot rest.",
                    "ghost": "her sister drowned while Asha slept",
                    "history": "",
                    "personality": "",
                    "speech_patterns": ""
                },
                {
                    "name": "Dov",
                    "role": "Foil",
                    "foil_of": "Asha",
                    "foil_pressure": "also lost someone to the flood and must decide whether to search the ruins",
                    "foil_divergence": "Dov chooses to stop searching, revealing that Asha's refusal to stop is a choice, not a necessity",
                    "history": "",
                    "personality": "",
                    "speech_patterns": ""
                }
            ],
            "scenes": [{"summary": "only scene"}],
            "threads": [],
            "motifs": []
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "A woman searches flood ruins.",
            3000,
            &["sparse".to_string()],
        )
        .unwrap();

        assert_eq!(story_map.characters.len(), 2);
        let foil = story_map
            .characters
            .iter()
            .find(|c| c.name == "Dov")
            .unwrap();
        assert_eq!(foil.role, CharacterRole::Foil);
        assert_eq!(foil.foil_of.as_deref(), Some("Asha"));
        assert!(!foil.foil_pressure.is_empty());
        assert!(!foil.foil_divergence.is_empty());
    }

    #[tokio::test]
    async fn parse_story_map_stakes_delta_round_trip() {
        let json = r#"{
            "characters": [],
            "scenes": [
                {
                    "summary": "Inciting scene",
                    "scene_role": "Inciting",
                    "stakes_delta": ""
                },
                {
                    "summary": "Complication hits",
                    "scene_role": "Complication",
                    "stakes_delta": "her permit to operate the clinic is revoked publicly"
                },
                {
                    "summary": "Midpoint disaster",
                    "scene_role": "Midpoint",
                    "stakes_delta": "the clinic burns down; she is named in the police report"
                }
            ],
            "threads": [],
            "motifs": []
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "A doctor fights to keep her clinic open.",
            4000,
            &["sparse".to_string()],
        )
        .unwrap();

        assert_eq!(story_map.scenes.len(), 3);
        assert_eq!(story_map.scenes[0].stakes_delta, "");
        assert_eq!(
            story_map.scenes[1].stakes_delta,
            "her permit to operate the clinic is revoked publicly"
        );
        assert_eq!(
            story_map.scenes[2].stakes_delta,
            "the clinic burns down; she is named in the police report"
        );
    }

    #[tokio::test]
    async fn parse_story_map_irreversibility_test_round_trip() {
        let json = r#"{
            "characters": [],
            "scenes": [{"summary": "only scene"}],
            "threads": [],
            "motifs": [],
            "plot_scaffold": {
                "controlling_idea": "Freedom is achieved through surrender.",
                "forced_choice": "burn the letter vs. deliver it",
                "irreversibility_test": "she drops the lit match into the envelope — ash cannot be unwritten",
                "antagonist_name": "Holt",
                "antagonist_incompatibility": "only one of them can control the record",
                "protagonist_name": "Sela",
                "protagonist_misbelief": "Because I was silenced, silence is safety, therefore I must never speak first.",
                "causal_spine": []
            }
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "A woman decides whether to destroy evidence.",
            3500,
            &["sparse".to_string()],
        )
        .unwrap();

        let scaffold = story_map.plot_scaffold.unwrap();
        assert_eq!(
            scaffold.irreversibility_test,
            "she drops the lit match into the envelope — ash cannot be unwritten"
        );
    }

    #[tokio::test]
    async fn parse_story_map_backward_compat_no_new_fields() {
        // Old outline JSON without Foil/stakes_delta/irreversibility_test must parse without error.
        let json = r#"{
            "structural_authors": ["labyrinthine"],
            "characters": [
                {
                    "name": "Ren",
                    "history": "A courier.",
                    "personality": "watchful",
                    "speech_patterns": "clipped",
                    "mentions": [],
                    "avoids": [],
                    "relationships": {},
                    "role": "Protagonist",
                    "desire_surface": "deliver the package",
                    "need_buried": "trust someone",
                    "misbelief": "Because I was betrayed, no one can be trusted.",
                    "ghost": "the betrayal"
                }
            ],
            "scenes": [
                {
                    "summary": "Ren receives the package",
                    "purpose": "establish situation",
                    "register": "spare",
                    "characters_present": ["Ren"],
                    "emotional_target": "the reader notices Ren checks over his shoulder twice",
                    "estimated_paragraphs": 3,
                    "goal": "accept the job",
                    "conflict": "client is evasive",
                    "disaster": "the address given turns out to be a condemned building"
                }
            ],
            "threads": [],
            "motifs": []
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "A courier with a dangerous package.",
            2000,
            &["spare".to_string()],
        )
        .unwrap();

        // Fields that weren't in old JSON default to empty/None
        assert_eq!(story_map.characters[0].foil_of, None);
        assert_eq!(story_map.characters[0].foil_pressure, "");
        assert_eq!(story_map.characters[0].foil_divergence, "");
        assert_eq!(story_map.scenes[0].stakes_delta, "");
        assert!(story_map.plot_scaffold.is_none());
    }

    #[tokio::test]
    async fn parse_story_map_unknown_scene_role_is_unassigned() {
        let json = r#"{
            "characters": [],
            "scenes": [
                {
                    "summary": "A mystery scene",
                    "scene_role": "Foobar"
                }
            ],
            "threads": [],
            "motifs": []
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "Something happens.",
            1000,
            &["spare".to_string()],
        )
        .unwrap();

        assert_eq!(story_map.scenes[0].scene_role, SceneRole::Unassigned);
    }

    /// Resolution scenes with estimated_paragraphs > 2 are clamped to 2.
    /// This prevents the drafter from generating an explanatory coda paragraph
    /// after the climactic action.
    #[tokio::test]
    async fn parse_story_map_resolution_paragraph_cap() {
        let json = r#"{
            "characters": [],
            "scenes": [
                {
                    "summary": "Climax scene",
                    "scene_role": "Climax",
                    "estimated_paragraphs": 4
                },
                {
                    "summary": "Resolution scene",
                    "scene_role": "Resolution",
                    "estimated_paragraphs": 5
                }
            ],
            "threads": [],
            "motifs": []
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "Something happens.",
            2000,
            &["spare".to_string()],
        )
        .unwrap();

        // Climax is unaffected
        assert_eq!(story_map.scenes[0].estimated_paragraphs, 4);
        // Resolution is clamped from 5 to 2
        assert_eq!(
            story_map.scenes[1].estimated_paragraphs, 2,
            "Resolution scene must be clamped to 2 paragraphs max"
        );
    }

    /// required_outcomes parses correctly from JSON into the StoryMap.
    #[tokio::test]
    async fn parse_story_map_required_outcomes_round_trip() {
        let json = r#"{
            "characters": [],
            "scenes": [
                {
                    "summary": "Mei meets Iyabo in the calibration bay",
                    "purpose": "Introduce foil ally",
                    "register": "spare",
                    "characters_present": [],
                    "emotional_target": "the reader sees Iyabo as capable and independent",
                    "estimated_paragraphs": 3,
                    "required_outcomes": [
                        "Iyabo agrees to run an independent calibration",
                        "Mei hands her the carousel strip"
                    ]
                }
            ],
            "threads": [],
            "motifs": []
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "A scientist navigates competing interests.",
            3000,
            &["spare".to_string()],
        )
        .unwrap();

        assert_eq!(story_map.scenes.len(), 1);
        assert_eq!(story_map.scenes[0].required_outcomes.len(), 2);
        assert_eq!(
            story_map.scenes[0].required_outcomes[0],
            "Iyabo agrees to run an independent calibration"
        );
        assert_eq!(
            story_map.scenes[0].required_outcomes[1],
            "Mei hands her the carousel strip"
        );
    }

    /// Old outlines without required_outcomes must parse without error,
    /// defaulting to an empty vec.
    #[tokio::test]
    async fn parse_story_map_backward_compat_no_required_outcomes() {
        let json = r#"{
            "characters": [],
            "scenes": [
                {
                    "summary": "Opening scene",
                    "purpose": "establish situation",
                    "register": "spare",
                    "characters_present": [],
                    "emotional_target": "tension",
                    "estimated_paragraphs": 4
                }
            ],
            "threads": [],
            "motifs": []
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "Something happens.",
            2000,
            &["spare".to_string()],
        )
        .unwrap();

        assert_eq!(story_map.scenes.len(), 1);
        assert!(
            story_map.scenes[0].required_outcomes.is_empty(),
            "required_outcomes must default to empty vec when absent from JSON"
        );
    }

    /// Resolution scenes already within the cap are left unchanged.
    #[tokio::test]
    async fn parse_story_map_resolution_within_cap_unchanged() {
        let json = r#"{
            "characters": [],
            "scenes": [
                {
                    "summary": "Resolution scene, one paragraph",
                    "scene_role": "Resolution",
                    "estimated_paragraphs": 1
                }
            ],
            "threads": [],
            "motifs": []
        }"#;

        let story_map = outliner::parse_story_map(
            json,
            "Something happens.",
            1000,
            &["spare".to_string()],
        )
        .unwrap();

        assert_eq!(
            story_map.scenes[0].estimated_paragraphs, 1,
            "Resolution scene at or under cap must not be changed"
        );
    }

    // ===================================================================
    // INTEGRATION TESTS: Blind Review
    // ===================================================================

    #[tokio::test]
    async fn blind_review_marks_paragraphs_final() {
        let harness = test_harness(vec![
            r#"{"approved": true, "notes": "solid work"}"#.to_string(),
        ]);

        let tmp = TempDir::new().unwrap();
        let config = test_pipeline_config();
        let mut orch = Orchestrator::new(tmp.path(), config);
        orch.init_project().await.unwrap();

        // Create 3 paragraphs in Revised state
        let p1 = save_paragraph(orch.ledger(), "s1", "Para one.").await;
        let p2 = save_paragraph(orch.ledger(), "s1", "Para two.").await;
        let p3 = save_paragraph(orch.ledger(), "s1", "Para three.").await;

        orch.register_chunk(p1.clone(), ChunkState::Revised { version: 2 });
        orch.register_chunk(p2.clone(), ChunkState::Revised { version: 2 });
        orch.register_chunk(p3.clone(), ChunkState::Revised { version: 2 });

        let blind_review = BlindReview::new(harness, vec![ModelId::from("mock-reviewer")]);

        let outcome = blind_review.execute(&mut orch).await.unwrap();

        // Last paragraph should be Disposable (ending config = 1)
        assert!(matches!(
            orch.chunk_state(&p3),
            Some(ChunkState::Disposable)
        ));

        // First two should be Final
        assert!(matches!(orch.chunk_state(&p1), Some(ChunkState::Final)));
        assert!(matches!(orch.chunk_state(&p2), Some(ChunkState::Final)));

        // With a single reviewer defaulting to approve on parse, outcome is approved
        assert!(outcome.approved);
        assert_eq!(outcome.approvals, 1);
        assert_eq!(outcome.rejections, 0);
    }

    #[tokio::test]
    async fn blind_review_empty_story_errors() {
        let harness = test_harness(vec![]);

        let tmp = TempDir::new().unwrap();
        let config = test_pipeline_config();
        let mut orch = Orchestrator::new(tmp.path(), config);
        orch.init_project().await.unwrap();

        let blind_review = BlindReview::new(harness, vec![ModelId::from("mock-reviewer")]);

        let result = blind_review.execute(&mut orch).await;
        assert!(result.is_err());
    }
}
