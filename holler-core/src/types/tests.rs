#[cfg(test)]
mod tests {
    use chrono::Utc;
    use pretty_assertions::assert_eq;
    use std::collections::HashMap;

    use crate::types::*;

    /// Serialize to RON string and back, assert equality.
    fn round_trip<T>(value: &T)
    where
        T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let ron_string =
            ron::ser::to_string_pretty(value, ron::ser::PrettyConfig::default()).unwrap();
        let deserialized: T = ron::from_str(&ron_string).unwrap();
        assert_eq!(
            *value, deserialized,
            "Round-trip failed for RON:\n{ron_string}"
        );
    }

    #[test]
    fn id_types_round_trip() {
        round_trip(&ParagraphId::from("p_001"));
        round_trip(&SceneId::from("scene_001"));
        round_trip(&CharacterId::from("char_001"));
        round_trip(&ThreadId::from("thread_a"));
        round_trip(&MotifId::from("motif_x"));
        round_trip(&ModelId::from("claude-opus-4"));
        round_trip(&LoraId::from("lora_sparse"));
        round_trip(&IssueId::from("issue_001"));
    }

    #[test]
    fn story_metadata_round_trip() {
        let meta = StoryMetadata {
            title: "The Unraveling".to_string(),
            premise: "A story about stories".to_string(),
            target_length: 8000,
            registers: vec!["sparse".into(), "dense".into(), "dialogue".into()],
            structural_authors: vec!["author_a".into(), "author_b".into()],
            disposable_ending_count: 3,
            desire: "To recover the lost manuscript".to_string(),
            obstacle: "The archive is sealed by court order".to_string(),
            stakes: "The manuscript will be destroyed at month's end".to_string(),
            desire_type: DesireType::Acquisition,
        };
        round_trip(&meta);
    }

    #[test]
    fn character_round_trip() {
        let mut relationships = HashMap::new();
        relationships.insert(CharacterId::from("char_002"), "rival".to_string());

        let character = Character {
            id: CharacterId::from("char_001"),
            name: "Maren".to_string(),
            history: "Born in a library".to_string(),
            personality: "Relentless".to_string(),
            speech_patterns: "Short declarative sentences".to_string(),
            mentions: vec!["the fire".into()],
            avoids: vec!["her mother".into()],
            relationships,
            ..Default::default()
        };
        round_trip(&character);
    }

    #[test]
    fn scene_round_trip() {
        let scene = Scene {
            id: SceneId::from("scene_001"),
            summary: "Opening in the archive".to_string(),
            purpose: "Establish setting and plant thread_a".to_string(),
            register: "sparse".to_string(),
            characters_present: vec![CharacterId::from("char_001")],
            foreshadowing_plants: vec![ThreadId::from("thread_a")],
            foreshadowing_payoffs: vec![],
            motifs: vec![MotifId::from("motif_x")],
            emotional_target: "unease".to_string(),
            precedes: Some(SceneId::from("scene_002")),
            estimated_paragraphs: 8,
            ..Default::default()
        };
        round_trip(&scene);
    }

    #[test]
    fn thread_round_trip() {
        let thread = Thread {
            id: ThreadId::from("thread_a"),
            description: "The recurring smell of smoke".to_string(),
            planted_in: SceneId::from("scene_001"),
            echoed_in: vec![SceneId::from("scene_003"), SceneId::from("scene_005")],
            paid_off_in: Some(SceneId::from("scene_007")),
        };
        round_trip(&thread);
    }

    #[test]
    fn motif_round_trip() {
        let motif = Motif {
            id: MotifId::from("motif_x"),
            description: "Hands opening and closing".to_string(),
            appearances: vec![
                SceneId::from("scene_001"),
                SceneId::from("scene_004"),
                SceneId::from("scene_008"),
            ],
        };
        round_trip(&motif);
    }

    #[test]
    fn full_story_map_round_trip() {
        let mut relationships = HashMap::new();
        relationships.insert(CharacterId::from("char_002"), "mentor".to_string());

        let story_map = StoryMap {
            metadata: StoryMetadata {
                title: "Test Story".to_string(),
                premise: "A test".to_string(),
                target_length: 5000,
                registers: vec!["sparse".into()],
                structural_authors: vec![],
                disposable_ending_count: 3,
                desire: String::new(),
                obstacle: String::new(),
                stakes: String::new(),
                desire_type: DesireType::default(),
            },
            characters: vec![Character {
                id: CharacterId::from("char_001"),
                name: "Test".to_string(),
                history: String::new(),
                personality: String::new(),
                speech_patterns: String::new(),
                mentions: vec![],
                avoids: vec![],
                relationships,
                ..Default::default()
            }],
            scenes: vec![Scene {
                id: SceneId::from("scene_001"),
                summary: "Opening".to_string(),
                purpose: "Begin".to_string(),
                register: "sparse".to_string(),
                characters_present: vec![CharacterId::from("char_001")],
                foreshadowing_plants: vec![],
                foreshadowing_payoffs: vec![],
                motifs: vec![],
                emotional_target: "neutral".to_string(),
                precedes: None,
                estimated_paragraphs: 4,
                ..Default::default()
            }],
            threads: vec![],
            motifs: vec![],
            beats: vec![],
            ..Default::default()
        };
        round_trip(&story_map);
    }

    #[test]
    fn paragraph_record_round_trip() {
        let record = ParagraphRecord {
            id: ParagraphId::from("p_001"),
            scene_id: SceneId::from("scene_001"),
            register: "sparse".to_string(),
            is_dialogue: false,
            is_disposable: false,
            annotations: Annotations {
                foreshadowing: vec![ThreadId::from("thread_a")],
                motifs: vec![MotifId::from("motif_x")],
                purpose: "Establish setting".to_string(),
            },
            versions: vec![
                Version {
                    number: 1,
                    text: "The archive smelled of smoke.".to_string(),
                    source: VersionSource::Drafted,
                    timestamp: Utc::now(),
                },
                Version {
                    number: 2,
                    text: "Smoke hung in the archive like a question.".to_string(),
                    source: VersionSource::Revised {
                        lora: LoraId::from("lora_sparse"),
                        model: ModelId::from("qwen3.5-4b"),
                    },
                    timestamp: Utc::now(),
                },
            ],
            current_version: 2,
        };
        round_trip(&record);

        assert_eq!(
            record.current_text(),
            Some("Smoke hung in the archive like a question.")
        );
    }

    #[test]
    fn version_source_variants_round_trip() {
        round_trip(&VersionSource::Drafted);
        round_trip(&VersionSource::Revised {
            lora: LoraId::from("lora_dense"),
            model: ModelId::from("qwen3.5-9b"),
        });
        round_trip(&VersionSource::EditorRewrite);
        round_trip(&VersionSource::Rollback { from_version: 3 });
    }

    #[test]
    fn pipeline_config_round_trip() {
        let config = PipelineConfig {
            models: ModelAssignments {
                author: ModelId::from("claude-opus-4"),
                agent_team: vec![
                    ModelId::from("claude-opus-4"),
                    ModelId::from("claude-sonnet-4"),
                ],
                dialogue: ModelId::from("qwen3.5-2b"),
                revision_simple: ModelId::from("qwen3.5-4b"),
                revision_complex: ModelId::from("qwen3.5-9b"),
                readers: vec![
                    ModelId::from("claude-opus-4"),
                    ModelId::from("claude-sonnet-4"),
                    ModelId::from("qwen3.5-9b"),
                ],
                blind_reviewers: vec![
                    ModelId::from("claude-opus-4"),
                    ModelId::from("claude-sonnet-4"),
                ],
            },
            loom: LoomConfig {
                dialogue_candidates: 5,
                revision_2b_candidates: 5,
                revision_4b_candidates: 3,
                revision_9b_candidates: 2,
                outline_candidates: 3,
            },
            revision: RevisionConfig {
                coherency_check_interval: 5,
                max_targeted_loops: 2,
            },
            ending: EndingConfig {
                disposable_paragraphs: 3,
            },
        };
        round_trip(&config);
    }

    #[test]
    fn register_map_round_trip() {
        let mut registers = HashMap::new();
        registers.insert(
            "sparse".to_string(),
            RegisterConfig {
                description: None,
                model: ModelId::from("qwen3.5-4b"),
                lora: LoraId::from("lora_sparse"),
                candidates: 3,
                temperature: 0.7,
                repetition_penalty: 1.08,
            },
        );
        registers.insert(
            "dialogue".to_string(),
            RegisterConfig {
                description: None,
                model: ModelId::from("qwen3.5-2b"),
                lora: LoraId::from("lora_dialogue"),
                candidates: 5,
                temperature: 0.75,
                repetition_penalty: 1.12,
            },
        );
        let map = RegisterMap { registers };
        round_trip(&map);
    }

    #[test]
    fn chunk_state_variants_round_trip() {
        round_trip(&ChunkState::Drafted);
        round_trip(&ChunkState::Revised { version: 2 });
        round_trip(&ChunkState::EditorFlagged {
            issues: vec![IssueId::from("issue_001"), IssueId::from("issue_002")],
        });
        round_trip(&ChunkState::ReRevised {
            version: 3,
            loop_count: 1,
        });
        round_trip(&ChunkState::Final);
        round_trip(&ChunkState::Disposable);
    }

    #[test]
    fn pipeline_stage_round_trip() {
        let stages = vec![
            PipelineStage::Outlining,
            PipelineStage::StoryMapConstruction,
            PipelineStage::Drafting,
            PipelineStage::Revision,
            PipelineStage::TestReader,
            PipelineStage::TargetedRevision,
            PipelineStage::BlindReview,
            PipelineStage::Complete,
        ];
        for stage in &stages {
            round_trip(stage);
        }
    }

    #[test]
    fn reader_feedback_round_trip() {
        let feedback = ReaderFeedback {
            reader_id: "claude_clean_1".to_string(),
            overall_rating: 8,
            structural_issues: vec![Issue {
                id: IssueId::from("issue_001"),
                paragraphs: vec![ParagraphId::from("p_023"), ParagraphId::from("p_024")],
                severity: Severity::Major,
                description: "Foreshadowing thread_a dropped".to_string(),
            }],
            prose_issues: vec![Issue {
                id: IssueId::from("issue_002"),
                paragraphs: vec![ParagraphId::from("p_041")],
                severity: Severity::Minor,
                description: "Register drift in mid-paragraph".to_string(),
            }],
            strengths: vec![
                "Strong opening image".to_string(),
                "Character voice consistent".to_string(),
            ],
            emotional_response: "Unsettled in a productive way".to_string(),
        };
        round_trip(&feedback);
    }

    #[test]
    fn severity_round_trip() {
        round_trip(&Severity::Minor);
        round_trip(&Severity::Major);
        round_trip(&Severity::Critical);
    }

    #[test]
    fn id_new_generates_unique() {
        let a = ParagraphId::new();
        let b = ParagraphId::new();
        assert_ne!(a, b);
        assert_eq!(a.0.len(), 36); // UUID v4 string length
    }

    #[test]
    fn paragraph_round_trip() {
        let paragraph = Paragraph {
            id: ParagraphId::from("p_001"),
            scene_id: SceneId::from("scene_001"),
            register: "sparse".to_string(),
            text: "The archive smelled of smoke.".to_string(),
            is_dialogue: false,
            is_disposable: false,
        };
        round_trip(&paragraph);
    }

    #[test]
    fn paragraph_record_to_paragraph() {
        let record = ParagraphRecord {
            id: ParagraphId::from("p_001"),
            scene_id: SceneId::from("scene_001"),
            register: "sparse".to_string(),
            is_dialogue: false,
            is_disposable: false,
            annotations: Annotations {
                foreshadowing: vec![],
                motifs: vec![],
                purpose: "Test".to_string(),
            },
            versions: vec![Version {
                number: 1,
                text: "The archive smelled of smoke.".to_string(),
                source: VersionSource::Drafted,
                timestamp: Utc::now(),
            }],
            current_version: 1,
        };

        let paragraph = record.to_paragraph().unwrap();
        assert_eq!(paragraph.id, record.id);
        assert_eq!(paragraph.text, "The archive smelled of smoke.");
        assert_eq!(paragraph.register, "sparse");
    }

    #[test]
    fn thread_without_payoff_round_trip() {
        let thread = Thread {
            id: ThreadId::from("thread_b"),
            description: "Unresolved tension".to_string(),
            planted_in: SceneId::from("scene_002"),
            echoed_in: vec![],
            paid_off_in: None,
        };
        round_trip(&thread);
    }

    #[test]
    fn desire_type_round_trip() {
        round_trip(&DesireType::Acquisition);
        round_trip(&DesireType::Relief);
        round_trip(&DesireType::Knowledge);
        round_trip(&DesireType::Being);
    }

    #[test]
    fn beat_type_round_trip() {
        round_trip(&BeatType::CharacterIntroduced);
        round_trip(&BeatType::DesireEstablished);
        round_trip(&BeatType::ObstacleEncountered);
        round_trip(&BeatType::AttemptAndFailure);
        round_trip(&BeatType::Reversal);
        round_trip(&BeatType::Escalation);
        round_trip(&BeatType::Climax);
        round_trip(&BeatType::Aftermath);
        round_trip(&BeatType::Recognition);
        round_trip(&BeatType::Deepening);
        round_trip(&BeatType::Recursion);
        round_trip(&BeatType::Intensification);
        round_trip(&BeatType::Dissolution);
    }

    #[test]
    fn beat_round_trip() {
        let beat = Beat {
            beat_type: BeatType::Reversal,
            normalized_position: 0.65,
            description: "The protagonist discovers the archive was never sealed".to_string(),
            layer: BeatLayer::Surface,
        };
        round_trip(&beat);
    }

    #[test]
    fn beat_template_round_trip() {
        let template = BeatTemplate {
            schema_version: crate::types::HOLLER_ML_SCHEMA_VERSION,
            source_cluster: "cluster_escalating".to_string(),
            desire_type: DesireType::Acquisition,
            beats: vec![
                Beat {
                    beat_type: BeatType::DesireEstablished,
                    normalized_position: 0.15,
                    description: "Protagonist wants the manuscript".to_string(),
                    layer: BeatLayer::Surface,
                },
                Beat {
                    beat_type: BeatType::Climax,
                    normalized_position: 0.82,
                    description: "Confrontation at the archive".to_string(),
                    layer: BeatLayer::Surface,
                },
            ],
        };
        round_trip(&template);
    }

    #[test]
    fn pacing_profile_round_trip() {
        let profile = PacingProfile {
            schema_version: crate::types::HOLLER_ML_SCHEMA_VERSION,
            source_cluster: "cluster_0".to_string(),
            targets: vec![
                PacingTarget {
                    normalized_position: 0.0,
                    sentence_length: 12.0,
                    vocabulary_richness: 0.7,
                    syntactic_complexity: 1.2,
                },
                PacingTarget {
                    normalized_position: 0.5,
                    sentence_length: 18.0,
                    vocabulary_richness: 0.65,
                    syntactic_complexity: 1.8,
                },
                PacingTarget {
                    normalized_position: 1.0,
                    sentence_length: 8.0,
                    vocabulary_richness: 0.75,
                    syntactic_complexity: 0.9,
                },
            ],
        };
        round_trip(&profile);
    }

    #[test]
    fn story_map_with_beats_round_trip() {
        let mut relationships = HashMap::new();
        relationships.insert(CharacterId::from("char_002"), "mentor".to_string());

        let story_map = StoryMap {
            metadata: StoryMetadata {
                title: "Test Story".to_string(),
                premise: "A test".to_string(),
                target_length: 5000,
                registers: vec!["sparse".into()],
                structural_authors: vec![],
                disposable_ending_count: 3,
                desire: "To find the truth".to_string(),
                obstacle: "Everyone lies".to_string(),
                stakes: "An innocent person will be convicted".to_string(),
                desire_type: DesireType::Knowledge,
            },
            characters: vec![Character {
                id: CharacterId::from("char_001"),
                name: "Test".to_string(),
                history: String::new(),
                personality: String::new(),
                speech_patterns: String::new(),
                mentions: vec![],
                avoids: vec![],
                relationships,
                ..Default::default()
            }],
            scenes: vec![Scene {
                id: SceneId::from("scene_001"),
                summary: "Opening".to_string(),
                purpose: "Begin".to_string(),
                register: "sparse".to_string(),
                characters_present: vec![CharacterId::from("char_001")],
                foreshadowing_plants: vec![],
                foreshadowing_payoffs: vec![],
                motifs: vec![],
                emotional_target: "neutral".to_string(),
                precedes: None,
                estimated_paragraphs: 4,
                ..Default::default()
            }],
            threads: vec![],
            motifs: vec![],
            beats: vec![Beat {
                beat_type: BeatType::DesireEstablished,
                normalized_position: 0.1,
                description: "The question is posed".to_string(),
                layer: BeatLayer::Epistemic,
            }],
            ..Default::default()
        };
        round_trip(&story_map);
    }

    #[test]
    fn foil_character_round_trip() {
        let character = Character {
            id: CharacterId::from("char_foil"),
            name: "Delphine".to_string(),
            history: "Lost someone too".to_string(),
            personality: "Methodical where the protagonist is reckless".to_string(),
            speech_patterns: "Long conditionals, hedged conclusions".to_string(),
            mentions: vec![],
            avoids: vec![],
            relationships: HashMap::new(),
            role: CharacterRole::Foil,
            foil_of: Some("Nora".to_string()),
            foil_pressure: "same grief, earlier timeline".to_string(),
            foil_divergence: "kept digging anyway".to_string(),
            ..Default::default()
        };
        round_trip(&character);
    }

    #[test]
    fn scene_stakes_delta_round_trip() {
        let scene = Scene {
            id: SceneId::from("scene_stakes"),
            summary: "The handoff".to_string(),
            purpose: "Transfer of custody".to_string(),
            register: "sparse".to_string(),
            characters_present: vec![CharacterId::from("char_001")],
            foreshadowing_plants: vec![],
            foreshadowing_payoffs: vec![],
            motifs: vec![],
            emotional_target: "dread".to_string(),
            precedes: None,
            estimated_paragraphs: 4,
            stakes_delta: "the chain of custody now includes her name".to_string(),
            ..Default::default()
        };
        round_trip(&scene);
    }

    #[test]
    fn plot_scaffold_irreversibility_round_trip() {
        let scaffold = PlotScaffold {
            controlling_idea: "Truth costs everything".to_string(),
            forced_choice: "Expose the files vs protect her son".to_string(),
            antagonist_name: "Harlan".to_string(),
            antagonist_incompatibility: "Only one of them can control the record".to_string(),
            protagonist_name: "Nora".to_string(),
            protagonist_misbelief: "Silence is the only protection".to_string(),
            causal_spine: vec![],
            irreversibility_test: "signs and delivers the chain-of-title memo".to_string(),
        };
        round_trip(&scaffold);
    }

    #[test]
    fn scene_role_default_is_unassigned() {
        // A scene deserialized from RON without a scene_role key must yield
        // SceneRole::Unassigned, not SceneRole::Ambient.
        let ron_no_role = r#"(
            id: SceneId("scene_x"),
            summary: "Test",
            purpose: "Test",
            register: "sparse",
            characters_present: [],
            foreshadowing_plants: [],
            foreshadowing_payoffs: [],
            motifs: [],
            emotional_target: "neutral",
            precedes: None,
            estimated_paragraphs: 2,
        )"#;
        let scene: Scene = ron::from_str(ron_no_role).unwrap();
        assert_eq!(
            scene.scene_role,
            SceneRole::Unassigned,
            "scene_role should default to Unassigned, not Ambient"
        );
    }

    #[test]
    fn backward_compat_foil_fields_absent() {
        // Characters without foil fields (pre-upgrade data) still deserialize.
        let ron_old = r#"(
            id: CharacterId("char_old"),
            name: "Maren",
            history: "Born in a library",
            personality: "Relentless",
            speech_patterns: "Short declarative sentences",
            mentions: [],
            avoids: [],
            relationships: {},
        )"#;
        let ch: Character = ron::from_str(ron_old).unwrap();
        assert_eq!(ch.foil_of, None);
        assert_eq!(ch.foil_pressure, "");
        assert_eq!(ch.foil_divergence, "");
    }

    #[test]
    fn backward_compat_scene_without_stakes_delta() {
        // Scenes without stakes_delta still deserialize.
        let ron_old = r#"(
            id: SceneId("scene_old"),
            summary: "Old scene",
            purpose: "Test backward compat",
            register: "sparse",
            characters_present: [],
            foreshadowing_plants: [],
            foreshadowing_payoffs: [],
            motifs: [],
            emotional_target: "neutral",
            precedes: None,
            estimated_paragraphs: 3,
        )"#;
        let scene: Scene = ron::from_str(ron_old).unwrap();
        assert_eq!(scene.stakes_delta, "");
    }

    #[test]
    fn backward_compat_story_metadata_without_narrative_fields() {
        let old_ron = r#"(
            title: "Old Story",
            premise: "Before narrative fields",
            target_length: 5000,
            registers: ["sparse"],
            structural_authors: [],
            disposable_ending_count: 3,
        )"#;
        let meta: StoryMetadata = ron::from_str(old_ron).unwrap();
        assert_eq!(meta.title, "Old Story");
        assert_eq!(meta.desire, "");
        assert_eq!(meta.obstacle, "");
        assert_eq!(meta.stakes, "");
        assert_eq!(meta.desire_type, DesireType::Acquisition);
    }

    // ------- StoryFacts -------

    #[test]
    fn story_facts_record_then_get_round_trip() {
        let mut facts = StoryFacts::new();
        facts
            .record(
                "timer",
                FactValue::Number {
                    value: "42:01".to_string(),
                    units: String::new(),
                },
            )
            .unwrap();
        assert_eq!(
            facts.get("timer"),
            Some(&FactValue::Number {
                value: "42:01".to_string(),
                units: String::new()
            })
        );
    }

    #[test]
    fn story_facts_record_returns_err_on_contradiction() {
        let mut facts = StoryFacts::new();
        facts
            .record("location", FactValue::Name("Anchorage".to_string()))
            .unwrap();
        let result = facts.record("location", FactValue::Name("Fairbanks".to_string()));
        assert_eq!(result, Err(FactValue::Name("Anchorage".to_string())));
        // The stored value must remain the original.
        assert_eq!(
            facts.get("location"),
            Some(&FactValue::Name("Anchorage".to_string()))
        );
    }

    #[test]
    fn story_facts_use_motif_increments() {
        let mut facts = StoryFacts::new();
        assert_eq!(facts.motif_count("smoke"), 0);
        assert_eq!(facts.use_motif("smoke"), 1);
        assert_eq!(facts.use_motif("smoke"), 2);
        assert_eq!(facts.motif_count("smoke"), 2);
        // Different motif is independent.
        assert_eq!(facts.motif_count("hands"), 0);
    }

    #[test]
    fn story_facts_ron_round_trip_nonempty() {
        let mut facts = StoryFacts::new();
        facts
            .record(
                "ppm",
                FactValue::Number {
                    value: "-38.4".to_string(),
                    units: "ppm".to_string(),
                },
            )
            .unwrap();
        facts
            .record("date_filed", FactValue::Date("2022-03-11".to_string()))
            .unwrap();
        facts
            .record("agent", FactValue::Name("Reyes".to_string()))
            .unwrap();
        facts.record("filings_today", FactValue::Count(7)).unwrap();
        facts.use_motif("smoke");
        facts.use_motif("smoke");
        facts.use_motif("hands");
        round_trip(&facts);
    }

    #[test]
    fn fact_value_display_each_variant() {
        assert_eq!(
            FactValue::Number {
                value: "42:01".to_string(),
                units: String::new()
            }
            .to_string(),
            "42:01"
        );
        assert_eq!(
            FactValue::Number {
                value: "-38.4".to_string(),
                units: "ppm".to_string()
            }
            .to_string(),
            "-38.4 ppm"
        );
        assert_eq!(
            FactValue::Date("2022-03-11".to_string()).to_string(),
            "2022-03-11"
        );
        assert_eq!(FactValue::Name("Reyes".to_string()).to_string(), "Reyes");
        assert_eq!(FactValue::Count(42).to_string(), "42");
    }

    #[test]
    fn scene_required_outcomes_round_trip() {
        // A Scene with required_outcomes populated must round-trip losslessly.
        let scene = Scene {
            id: SceneId::from("scene_iyabo"),
            summary: "Mei meets Iyabo in the calibration bay".to_string(),
            purpose: "Establish Iyabo as an independent resource Mei can use".to_string(),
            register: "spare".to_string(),
            characters_present: vec![
                CharacterId::from("char_mei"),
                CharacterId::from("char_iyabo"),
            ],
            foreshadowing_plants: vec![],
            foreshadowing_payoffs: vec![],
            motifs: vec![],
            emotional_target:
                "the reader can now picture Iyabo as a specific, capable person with her own agenda"
                    .to_string(),
            precedes: None,
            estimated_paragraphs: 3,
            required_outcomes: vec![
                "Iyabo agrees to run an independent calibration".to_string(),
                "Mei hands her the carousel strip".to_string(),
            ],
            ..Default::default()
        };
        round_trip(&scene);
    }

    #[test]
    fn backward_compat_scene_without_required_outcomes() {
        // A Scene deserialized from RON without the required_outcomes field
        // (legacy data) must produce an empty vec, not a deserialization error.
        let ron_legacy = r#"(
            id: SceneId("scene_legacy"),
            summary: "Old scene",
            purpose: "Test backward compat",
            register: "spare",
            characters_present: [],
            foreshadowing_plants: [],
            foreshadowing_payoffs: [],
            motifs: [],
            emotional_target: "neutral",
            precedes: None,
            estimated_paragraphs: 3,
        )"#;
        let scene: Scene = ron::from_str(ron_legacy).unwrap();
        assert!(
            scene.required_outcomes.is_empty(),
            "required_outcomes must default to empty vec for legacy data"
        );
    }

    #[test]
    fn backward_compat_story_map_without_beats() {
        let old_ron = r#"(
            metadata: (
                title: "Old",
                premise: "Test",
                target_length: 5000,
                registers: [],
                structural_authors: [],
                disposable_ending_count: 0,
            ),
            characters: [],
            scenes: [],
            threads: [],
            motifs: [],
        )"#;
        let map: StoryMap = ron::from_str(old_ron).unwrap();
        assert!(map.beats.is_empty());
    }
}
