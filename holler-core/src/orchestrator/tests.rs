#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    use crate::orchestrator::Orchestrator;
    use crate::orchestrator::config::*;
    use crate::orchestrator::recovery::*;
    use crate::orchestrator::state_machine::*;
    use crate::types::*;

    // ------- Stage transitions -------

    #[tokio::test]
    async fn stage_next_follows_spec_order() {
        let stages = vec![
            (
                PipelineStage::Outlining,
                Some(PipelineStage::StoryMapConstruction),
            ),
            (
                PipelineStage::StoryMapConstruction,
                Some(PipelineStage::Drafting),
            ),
            (PipelineStage::Drafting, Some(PipelineStage::Revision)),
            (PipelineStage::Revision, Some(PipelineStage::TestReader)),
            (
                PipelineStage::TestReader,
                Some(PipelineStage::TargetedRevision),
            ),
            (
                PipelineStage::TargetedRevision,
                Some(PipelineStage::BlindReview),
            ),
            (PipelineStage::BlindReview, Some(PipelineStage::Complete)),
            (PipelineStage::Complete, None),
        ];

        for (stage, expected_next) in stages {
            assert_eq!(stage.next(), expected_next, "next() wrong for {:?}", stage);
        }
    }

    #[tokio::test]
    async fn stage_index_is_monotonic() {
        let stages = [
            PipelineStage::Outlining,
            PipelineStage::StoryMapConstruction,
            PipelineStage::Drafting,
            PipelineStage::Revision,
            PipelineStage::TestReader,
            PipelineStage::TargetedRevision,
            PipelineStage::BlindReview,
            PipelineStage::Complete,
        ];

        for i in 1..stages.len() {
            assert!(
                stages[i].index() > stages[i - 1].index(),
                "{:?} should have higher index than {:?}",
                stages[i],
                stages[i - 1]
            );
        }
    }

    // ------- Exit criteria -------

    #[tokio::test]
    async fn outlining_always_passes() {
        assert!(chunk_meets_exit_criteria(
            &PipelineStage::Outlining,
            &ChunkState::Drafted
        ));
    }

    #[tokio::test]
    async fn drafting_exit_any_state_passes() {
        // After drafting, any chunk state is valid (all imply drafted)
        let states = vec![
            ChunkState::Drafted,
            ChunkState::Revised { version: 2 },
            ChunkState::Final,
            ChunkState::Disposable,
        ];
        for cs in states {
            assert!(
                chunk_meets_exit_criteria(&PipelineStage::Drafting, &cs),
                "{:?} should pass Drafting exit",
                cs
            );
        }
    }

    #[tokio::test]
    async fn revision_exit_requires_at_least_revised() {
        assert!(!chunk_meets_exit_criteria(
            &PipelineStage::Revision,
            &ChunkState::Drafted
        ));
        assert!(chunk_meets_exit_criteria(
            &PipelineStage::Revision,
            &ChunkState::Revised { version: 2 }
        ));
        assert!(chunk_meets_exit_criteria(
            &PipelineStage::Revision,
            &ChunkState::Final
        ));
    }

    #[tokio::test]
    async fn blind_review_requires_final_or_disposable() {
        assert!(!chunk_meets_exit_criteria(
            &PipelineStage::BlindReview,
            &ChunkState::Revised { version: 3 }
        ));
        assert!(chunk_meets_exit_criteria(
            &PipelineStage::BlindReview,
            &ChunkState::Final
        ));
        assert!(chunk_meets_exit_criteria(
            &PipelineStage::BlindReview,
            &ChunkState::Disposable
        ));
    }

    // ------- can_advance -------

    #[tokio::test]
    async fn can_advance_empty_chunks_pre_drafting() {
        let state = PipelineState {
            stage: PipelineStage::Outlining,
            chunk_states: HashMap::new(),
        };
        assert!(can_advance(&state));
    }

    #[tokio::test]
    async fn cannot_advance_empty_chunks_post_drafting() {
        let state = PipelineState {
            stage: PipelineStage::Drafting,
            chunk_states: HashMap::new(),
        };
        // No chunks in a post-drafting stage is a broken state; can't advance
        assert!(!can_advance(&state));
    }

    #[tokio::test]
    async fn cannot_advance_from_complete() {
        let state = PipelineState {
            stage: PipelineStage::Complete,
            chunk_states: HashMap::new(),
        };
        assert!(!can_advance(&state));
    }

    #[tokio::test]
    async fn cannot_advance_with_unrevised_chunks_in_revision() {
        let mut chunks = HashMap::new();
        chunks.insert(ParagraphId::from("p_001"), ChunkState::Drafted);
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::Revised { version: 2 },
        );

        let state = PipelineState {
            stage: PipelineStage::Revision,
            chunk_states: chunks,
        };
        assert!(!can_advance(&state));
    }

    #[tokio::test]
    async fn can_advance_when_all_revised() {
        let mut chunks = HashMap::new();
        chunks.insert(
            ParagraphId::from("p_001"),
            ChunkState::Revised { version: 2 },
        );
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::Revised { version: 2 },
        );

        let state = PipelineState {
            stage: PipelineStage::Revision,
            chunk_states: chunks,
        };
        assert!(can_advance(&state));
    }

    // ------- advance -------

    #[tokio::test]
    async fn advance_transitions_stage() {
        let mut state = PipelineState {
            stage: PipelineStage::Outlining,
            chunk_states: HashMap::new(),
        };
        advance(&mut state).unwrap();
        assert_eq!(state.stage, PipelineStage::StoryMapConstruction);
    }

    #[tokio::test]
    async fn advance_fails_when_guard_blocks() {
        let mut chunks = HashMap::new();
        chunks.insert(ParagraphId::from("p_001"), ChunkState::Drafted);

        let mut state = PipelineState {
            stage: PipelineStage::Revision,
            chunk_states: chunks,
        };
        assert!(advance(&mut state).is_err());
    }

    // ------- chunks_needing_work -------

    #[tokio::test]
    async fn chunks_needing_work_returns_unrevised() {
        let mut chunks = HashMap::new();
        chunks.insert(ParagraphId::from("p_001"), ChunkState::Drafted);
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::Revised { version: 2 },
        );
        chunks.insert(ParagraphId::from("p_003"), ChunkState::Drafted);

        let state = PipelineState {
            stage: PipelineStage::Revision,
            chunk_states: chunks,
        };

        let pending = chunks_needing_work(&state);
        assert_eq!(pending.len(), 2);
        assert!(pending.contains(&ParagraphId::from("p_001")));
        assert!(pending.contains(&ParagraphId::from("p_003")));
    }

    // ------- Recovery -------

    #[tokio::test]
    async fn recovery_tracks_failures() {
        let mut recovery = RecoveryState::default();
        let id = ParagraphId::from("p_001");

        assert!(!recovery.record_failure(&id, "timeout", 3));
        assert_eq!(recovery.failure_count(&id), 1);

        assert!(!recovery.record_failure(&id, "timeout again", 3));
        assert_eq!(recovery.failure_count(&id), 2);

        // Third failure triggers skip
        assert!(recovery.record_failure(&id, "final timeout", 3));
        assert!(recovery.is_skipped(&id));
    }

    #[tokio::test]
    async fn recovery_success_clears_counter() {
        let mut recovery = RecoveryState::default();
        let id = ParagraphId::from("p_001");

        recovery.record_failure(&id, "error", 3);
        recovery.record_failure(&id, "error", 3);
        assert_eq!(recovery.failure_count(&id), 2);

        recovery.record_success(&id);
        assert_eq!(recovery.failure_count(&id), 0);
    }

    #[tokio::test]
    async fn recovery_reset_clears_everything() {
        let mut recovery = RecoveryState::default();
        let id = ParagraphId::from("p1");
        recovery.record_failure(&id, "error", 0);
        assert!(recovery.is_skipped(&id));

        recovery.reset();
        assert!(!recovery.is_skipped(&id));
        assert_eq!(recovery.failure_count(&id), 0);
    }

    #[tokio::test]
    async fn reconcile_registers_ledger_paragraph_missing_from_pipeline_state() {
        use crate::types::{Annotations, ParagraphRecord, Version, VersionSource};
        use chrono::Utc;

        let dir = tempfile::tempdir().unwrap();
        let mut orch = Orchestrator::new(dir.path(), make_test_config());
        orch.init_project().await.unwrap();
        let record = ParagraphRecord {
            id: ParagraphId::from("interrupted"),
            scene_id: SceneId::from("scene_001"),
            register: "default".to_string(),
            is_dialogue: false,
            is_disposable: false,
            annotations: Annotations {
                foreshadowing: vec![],
                motifs: vec![],
                purpose: "interrupted test".to_string(),
            },
            versions: vec![Version {
                number: 1,
                text: "persisted before interruption".to_string(),
                source: VersionSource::Drafted,
                timestamp: Utc::now(),
            }],
            current_version: 1,
        };
        orch.ledger().save_paragraph(&record).await.unwrap();
        assert!(orch.chunk_state(&record.id).is_none());

        let added = orch.reconcile_chunks_from_ledger().await.unwrap();

        assert_eq!(added, 1);
        assert_eq!(orch.chunk_state(&record.id), Some(&ChunkState::Drafted));
        let resumed = Orchestrator::resume(dir.path()).unwrap();
        assert_eq!(resumed.chunk_state(&record.id), Some(&ChunkState::Drafted));
    }

    #[tokio::test]
    async fn record_failure_and_save_survives_process_resume() {
        let dir = tempfile::tempdir().unwrap();
        let mut orch = Orchestrator::new(dir.path(), make_test_config());
        orch.init_project().await.unwrap();
        let id = ParagraphId::from("draft-retry:scene:0");

        let skipped = orch
            .record_failure_and_save(&id, "backend down", 3)
            .await
            .unwrap();

        assert!(!skipped);
        let resumed = Orchestrator::resume(dir.path()).unwrap();
        assert_eq!(resumed.recovery().failure_count(&id), 1);
        assert_eq!(resumed.recovery().errors.get(&id).unwrap(), "backend down");
    }

    // ------- detect_stage_from_chunks -------

    #[tokio::test]
    async fn detect_stage_empty_is_outlining() {
        let chunks = HashMap::new();
        assert_eq!(detect_stage_from_chunks(&chunks), PipelineStage::Outlining);
    }

    #[tokio::test]
    async fn detect_stage_all_drafted_is_revision() {
        let mut chunks = HashMap::new();
        chunks.insert(ParagraphId::from("p_001"), ChunkState::Drafted);
        chunks.insert(ParagraphId::from("p_002"), ChunkState::Drafted);
        assert_eq!(detect_stage_from_chunks(&chunks), PipelineStage::Revision);
    }

    #[tokio::test]
    async fn detect_stage_all_final_is_complete() {
        let mut chunks = HashMap::new();
        chunks.insert(ParagraphId::from("p_001"), ChunkState::Final);
        chunks.insert(ParagraphId::from("p_002"), ChunkState::Disposable);
        assert_eq!(detect_stage_from_chunks(&chunks), PipelineStage::Complete);
    }

    #[tokio::test]
    async fn detect_stage_with_flagged_is_targeted_revision() {
        let mut chunks = HashMap::new();
        chunks.insert(
            ParagraphId::from("p_001"),
            ChunkState::Revised { version: 2 },
        );
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::EditorFlagged {
                issues: vec![IssueId::from("issue_001")],
            },
        );
        assert_eq!(
            detect_stage_from_chunks(&chunks),
            PipelineStage::TargetedRevision
        );
    }

    #[tokio::test]
    async fn detect_stage_all_revised_is_test_reader() {
        let mut chunks = HashMap::new();
        chunks.insert(
            ParagraphId::from("p_001"),
            ChunkState::Revised { version: 1 },
        );
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::Revised { version: 2 },
        );
        assert_eq!(detect_stage_from_chunks(&chunks), PipelineStage::TestReader);
    }

    #[tokio::test]
    async fn detect_stage_all_editor_flagged_is_targeted_revision() {
        let mut chunks = HashMap::new();
        chunks.insert(
            ParagraphId::from("p_001"),
            ChunkState::EditorFlagged {
                issues: vec![IssueId::from("issue_001")],
            },
        );
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::EditorFlagged {
                issues: vec![IssueId::from("issue_002")],
            },
        );
        assert_eq!(
            detect_stage_from_chunks(&chunks),
            PipelineStage::TargetedRevision
        );
    }

    #[tokio::test]
    async fn detect_stage_all_rerevised_is_blind_review() {
        let mut chunks = HashMap::new();
        chunks.insert(
            ParagraphId::from("p_001"),
            ChunkState::ReRevised {
                version: 3,
                loop_count: 1,
            },
        );
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::ReRevised {
                version: 4,
                loop_count: 2,
            },
        );
        assert_eq!(
            detect_stage_from_chunks(&chunks),
            PipelineStage::BlindReview
        );
    }

    #[tokio::test]
    async fn detect_stage_mix_drafted_and_rerevised_is_revision() {
        // Drafted is the bottleneck regardless of higher states
        let mut chunks = HashMap::new();
        chunks.insert(ParagraphId::from("p_001"), ChunkState::Drafted);
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::ReRevised {
                version: 3,
                loop_count: 1,
            },
        );
        assert_eq!(detect_stage_from_chunks(&chunks), PipelineStage::Revision);
    }

    #[tokio::test]
    async fn detect_stage_mix_revised_and_rerevised_is_blind_review() {
        // Some chunks went through targeted revision (ReRevised), some didn't need it (Revised).
        // No flagged chunks, no drafted chunks — targeted revision is done.
        let mut chunks = HashMap::new();
        chunks.insert(
            ParagraphId::from("p_001"),
            ChunkState::Revised { version: 2 },
        );
        chunks.insert(
            ParagraphId::from("p_002"),
            ChunkState::ReRevised {
                version: 3,
                loop_count: 1,
            },
        );
        assert_eq!(
            detect_stage_from_chunks(&chunks),
            PipelineStage::BlindReview
        );
    }

    #[tokio::test]
    async fn detect_stage_mix_rerevised_and_final_is_blind_review() {
        let mut chunks = HashMap::new();
        chunks.insert(
            ParagraphId::from("p_001"),
            ChunkState::ReRevised {
                version: 3,
                loop_count: 1,
            },
        );
        chunks.insert(ParagraphId::from("p_002"), ChunkState::Final);
        assert_eq!(
            detect_stage_from_chunks(&chunks),
            PipelineStage::BlindReview
        );
    }

    #[tokio::test]
    async fn detect_stage_mix_drafted_final_disposable_is_revision() {
        // Drafted is always the bottleneck
        let mut chunks = HashMap::new();
        chunks.insert(ParagraphId::from("p_001"), ChunkState::Drafted);
        chunks.insert(ParagraphId::from("p_002"), ChunkState::Final);
        chunks.insert(ParagraphId::from("p_003"), ChunkState::Disposable);
        assert_eq!(detect_stage_from_chunks(&chunks), PipelineStage::Revision);
    }

    // ------- Config loading -------

    #[tokio::test]
    async fn config_save_load_roundtrip() {
        let dir = std::env::temp_dir()
            .join("holler_orch_tests")
            .join("config_roundtrip");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let config = make_test_config();
        let path = dir.join("config.ron");

        save_config(&config, &path).unwrap();
        let loaded = load_config(&path).unwrap();
        assert_eq!(config, loaded);
    }

    // ------- Orchestrator integration -------

    #[tokio::test]
    async fn orchestrator_init_and_status() {
        let dir = std::env::temp_dir()
            .join("holler_orch_tests")
            .join("init_status");
        let _ = std::fs::remove_dir_all(&dir);

        let config = make_test_config();
        let mut orch = Orchestrator::new(&dir, config);
        orch.init_project().await.unwrap();

        let status = orch.status_summary();
        assert_eq!(status.stage, PipelineStage::Outlining);
        assert_eq!(status.total_chunks, 0);
        assert!(!status.complete);
    }

    #[tokio::test]
    async fn orchestrator_advance_through_pre_drafting() {
        let dir = std::env::temp_dir()
            .join("holler_orch_tests")
            .join("advance");
        let _ = std::fs::remove_dir_all(&dir);

        let config = make_test_config();
        let mut orch = Orchestrator::new(&dir, config);
        orch.init_project().await.unwrap();

        // Advance through Outlining -> StoryMapConstruction -> Drafting
        orch.advance_stage().await.unwrap();
        assert_eq!(*orch.stage(), PipelineStage::StoryMapConstruction);

        orch.advance_stage().await.unwrap();
        assert_eq!(*orch.stage(), PipelineStage::Drafting);
    }

    #[tokio::test]
    async fn orchestrator_register_and_advance_chunks() {
        let dir = std::env::temp_dir()
            .join("holler_orch_tests")
            .join("chunks");
        let _ = std::fs::remove_dir_all(&dir);

        let config = make_test_config();
        let mut orch = Orchestrator::new(&dir, config);
        orch.init_project().await.unwrap();

        // Skip to Drafting
        orch.advance_stage().await.unwrap();
        orch.advance_stage().await.unwrap();
        assert_eq!(*orch.stage(), PipelineStage::Drafting);

        // Register chunks as Drafted
        orch.register_chunk(ParagraphId::from("p_001"), ChunkState::Drafted);
        orch.register_chunk(ParagraphId::from("p_002"), ChunkState::Drafted);

        // Can advance from Drafting (all are Drafted)
        assert!(orch.can_advance());
        orch.advance_stage().await.unwrap();
        assert_eq!(*orch.stage(), PipelineStage::Revision);

        // Cannot advance from Revision (chunks still Drafted)
        assert!(!orch.can_advance());

        // Revise one chunk
        orch.update_chunk(
            &ParagraphId::from("p_001"),
            ChunkState::Revised { version: 2 },
        )
        .unwrap();
        assert!(!orch.can_advance()); // p_002 still Drafted

        // Revise the other
        orch.update_chunk(
            &ParagraphId::from("p_002"),
            ChunkState::Revised { version: 2 },
        )
        .unwrap();
        assert!(orch.can_advance());
    }

    #[tokio::test]
    async fn orchestrator_disposable_endings() {
        use crate::types::{Annotations, ParagraphRecord, Version, VersionSource};
        use chrono::Utc;

        let dir = std::env::temp_dir()
            .join("holler_orch_tests")
            .join("disposable");
        let _ = std::fs::remove_dir_all(&dir);

        let mut config = make_test_config();
        config.ending.disposable_paragraphs = 2;

        let mut orch = Orchestrator::new(&dir, config);
        orch.init_project().await.unwrap();

        // Save 5 paragraphs via Ledger
        for i in 0..5 {
            let record = ParagraphRecord {
                id: ParagraphId::from(&format!("p_{:03}", i) as &str),
                scene_id: SceneId::from("scene_001"),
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
                    text: format!("Paragraph {}.", i),
                    source: VersionSource::Drafted,
                    timestamp: Utc::now(),
                }],
                current_version: 1,
            };
            orch.ledger().save_paragraph(&record).await.unwrap();
            orch.register_chunk(record.id.clone(), ChunkState::Final);
        }

        let marked = orch.mark_disposable_endings().await.unwrap();
        assert_eq!(marked, 2);

        // Last 2 should be disposable
        let cs = orch.chunk_state(&ParagraphId::from("p_003")).unwrap();
        assert_eq!(*cs, ChunkState::Disposable);
        let cs = orch.chunk_state(&ParagraphId::from("p_004")).unwrap();
        assert_eq!(*cs, ChunkState::Disposable);

        // First 3 should still be Final
        let cs = orch.chunk_state(&ParagraphId::from("p_002")).unwrap();
        assert_eq!(*cs, ChunkState::Final);
    }

    #[tokio::test]
    async fn orchestrator_resume_loads_state() {
        let dir = std::env::temp_dir()
            .join("holler_orch_tests")
            .join("resume");
        let _ = std::fs::remove_dir_all(&dir);

        let config = make_test_config();
        let mut orch = Orchestrator::new(&dir, config);
        orch.init_project().await.unwrap();
        orch.advance_stage().await.unwrap();
        orch.advance_stage().await.unwrap();
        orch.register_chunk(ParagraphId::from("p_001"), ChunkState::Drafted);
        orch.save_state().await.unwrap();

        // Resume from disk
        let resumed = Orchestrator::resume(&dir).unwrap();
        assert_eq!(*resumed.stage(), PipelineStage::Drafting);
        assert_eq!(
            resumed.chunk_state(&ParagraphId::from("p_001")),
            Some(&ChunkState::Drafted)
        );
    }

    // ------- collect_flagged_issues -------

    #[tokio::test]
    async fn collect_flagged_issues_returns_correct_paragraphs() {
        let dir = std::env::temp_dir()
            .join("holler_orch_tests")
            .join("collect_flagged");
        let _ = std::fs::remove_dir_all(&dir);

        let config = make_test_config();
        let mut orch = Orchestrator::new(&dir, config);

        let issue_a = IssueId::from("issue_a");
        let issue_b = IssueId::from("issue_b");
        let pid1 = ParagraphId::from("p_001");
        let pid2 = ParagraphId::from("p_002");
        let pid3 = ParagraphId::from("p_003");

        // p_001 and p_002 flagged with issue_a; p_003 flagged with issue_b
        orch.register_chunk(
            pid1.clone(),
            ChunkState::EditorFlagged {
                issues: vec![issue_a.clone()],
            },
        );
        orch.register_chunk(
            pid2.clone(),
            ChunkState::EditorFlagged {
                issues: vec![issue_a.clone()],
            },
        );
        orch.register_chunk(
            pid3.clone(),
            ChunkState::EditorFlagged {
                issues: vec![issue_b.clone()],
            },
        );
        // one non-flagged chunk — should not appear
        orch.register_chunk(
            ParagraphId::from("p_004"),
            ChunkState::Revised { version: 2 },
        );

        let issues = orch.collect_flagged_issues();

        // Two distinct issue IDs
        assert_eq!(issues.len(), 2);

        let a_entry = issues
            .iter()
            .find(|i| i.id == issue_a)
            .expect("issue_a missing");
        assert_eq!(a_entry.paragraphs.len(), 2);
        assert!(a_entry.paragraphs.contains(&pid1));
        assert!(a_entry.paragraphs.contains(&pid2));

        let b_entry = issues
            .iter()
            .find(|i| i.id == issue_b)
            .expect("issue_b missing");
        assert_eq!(b_entry.paragraphs.len(), 1);
        assert!(b_entry.paragraphs.contains(&pid3));
    }

    // ------- Test helpers -------

    fn make_test_config() -> PipelineConfig {
        PipelineConfig {
            models: ModelAssignments {
                author: ModelId::from("claude-opus-4"),
                agent_team: vec![ModelId::from("claude-opus-4")],
                dialogue: ModelId::from("qwen3.5-2b"),
                revision_simple: ModelId::from("qwen3.5-4b"),
                revision_complex: ModelId::from("qwen3.5-9b"),
                readers: vec![ModelId::from("claude-opus-4")],
                blind_reviewers: vec![ModelId::from("claude-opus-4")],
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
        }
    }
}
