#[cfg(test)]
mod tests {
    use chrono::Utc;
    use pretty_assertions::assert_eq;

    use crate::ledger::{Ledger, ParagraphIndex, SceneEntry};
    use crate::types::*;

    fn test_ledger(name: &str) -> Ledger {
        let dir = std::env::temp_dir().join("holler_ledger_tests").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        Ledger::new(dir)
    }

    fn make_paragraph(id: &str, scene: &str, text: &str) -> ParagraphRecord {
        ParagraphRecord {
            id: ParagraphId::from(id),
            scene_id: SceneId::from(scene),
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
        }
    }

    fn make_story_map() -> StoryMap {
        use std::collections::HashMap;
        StoryMap {
            metadata: StoryMetadata {
                title: "Test Story".to_string(),
                premise: "A test".to_string(),
                target_length: 5000,
                registers: vec!["sparse".into()],
                structural_authors: vec![],
                disposable_ending_count: 0,
                desire: String::new(),
                obstacle: String::new(),
                stakes: String::new(),
                desire_type: DesireType::default(),
            },
            characters: vec![Character {
                id: CharacterId::from("char_001"),
                name: "Maren".to_string(),
                history: String::new(),
                personality: String::new(),
                speech_patterns: String::new(),
                mentions: vec![],
                avoids: vec![],
                relationships: HashMap::new(),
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
        }
    }

    // ------- Init -------

    #[tokio::test]
    async fn init_creates_directories() {
        let ledger = test_ledger("init");
        ledger.init().await.unwrap();
        assert!(ledger.paragraphs_dir().exists());
        assert!(ledger.characters_dir().exists());
        assert!(ledger.skills_dir().exists());
    }

    // ------- Story Map -------

    #[tokio::test]
    async fn story_map_save_load_roundtrip() {
        let ledger = test_ledger("story_map_roundtrip");
        let map = make_story_map();

        ledger.save_story_map(&map).await.unwrap();
        let loaded = ledger.load_story_map().await.unwrap().unwrap();
        assert_eq!(map, loaded);
    }

    #[tokio::test]
    async fn story_map_load_returns_none_when_missing() {
        let ledger = test_ledger("story_map_missing");
        ledger.init().await.unwrap();
        assert!(ledger.load_story_map().await.unwrap().is_none());
    }

    // ------- Paragraph Index -------

    #[tokio::test]
    async fn paragraph_index_roundtrip() {
        let ledger = test_ledger("para_index_roundtrip");
        ledger.init().await.unwrap();

        let index = ParagraphIndex {
            scenes: vec![
                SceneEntry {
                    scene_id: SceneId::from("scene_001"),
                    paragraphs: vec![ParagraphId::from("p_001"), ParagraphId::from("p_002")],
                },
                SceneEntry {
                    scene_id: SceneId::from("scene_002"),
                    paragraphs: vec![ParagraphId::from("p_003")],
                },
            ],
        };

        ledger.save_paragraph_index(&index).await.unwrap();
        let loaded = ledger.load_paragraph_index().await.unwrap();
        assert_eq!(index, loaded);
    }

    #[tokio::test]
    async fn paragraph_ids_in_order_flattens_across_scenes() {
        let ledger = test_ledger("para_order");
        ledger.init().await.unwrap();

        let index = ParagraphIndex {
            scenes: vec![
                SceneEntry {
                    scene_id: SceneId::from("scene_001"),
                    paragraphs: vec![ParagraphId::from("p_001"), ParagraphId::from("p_002")],
                },
                SceneEntry {
                    scene_id: SceneId::from("scene_002"),
                    paragraphs: vec![ParagraphId::from("p_003")],
                },
            ],
        };
        ledger.save_paragraph_index(&index).await.unwrap();

        let ordered = ledger.paragraph_ids_in_order().await.unwrap();
        assert_eq!(ordered.len(), 3);
        assert_eq!(ordered[0], ParagraphId::from("p_001"));
        assert_eq!(ordered[2], ParagraphId::from("p_003"));
    }

    // ------- Paragraph CRUD -------

    #[tokio::test]
    async fn paragraph_save_and_get() {
        let ledger = test_ledger("para_save_get");
        let para = make_paragraph("p_001", "scene_001", "The archive smelled of smoke.");

        ledger.save_paragraph(&para).await.unwrap();
        let loaded = ledger
            .get_paragraph(&ParagraphId::from("p_001"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(para.id, loaded.id);
        assert_eq!(loaded.current_text(), Some("The archive smelled of smoke."));
    }

    #[tokio::test]
    async fn paragraph_save_registers_in_index() {
        let ledger = test_ledger("para_auto_index");
        let p1 = make_paragraph("p_001", "scene_001", "First paragraph.");
        let p2 = make_paragraph("p_002", "scene_001", "Second paragraph.");

        ledger.save_paragraph(&p1).await.unwrap();
        ledger.save_paragraph(&p2).await.unwrap();

        let ids = ledger
            .paragraph_ids_for_scene(&SceneId::from("scene_001"))
            .await
            .unwrap();
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[0], ParagraphId::from("p_001"));
        assert_eq!(ids[1], ParagraphId::from("p_002"));
    }

    #[tokio::test]
    async fn paragraph_get_text() {
        let ledger = test_ledger("para_get_text");
        let para = make_paragraph("p_001", "scene_001", "Smoke hung in the archive.");

        ledger.save_paragraph(&para).await.unwrap();
        let text = ledger
            .get_paragraph_text(&ParagraphId::from("p_001"))
            .await
            .unwrap();
        assert_eq!(text, Some("Smoke hung in the archive.".to_string()));
    }

    #[tokio::test]
    async fn paragraph_get_returns_none_for_missing() {
        let ledger = test_ledger("para_missing");
        ledger.init().await.unwrap();
        assert!(
            ledger
                .get_paragraph(&ParagraphId::from("nope"))
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn paragraph_update_appends_version() {
        let ledger = test_ledger("para_update");
        let para = make_paragraph("p_001", "scene_001", "Draft text.");

        ledger.save_paragraph(&para).await.unwrap();
        ledger
            .update_paragraph(
                &ParagraphId::from("p_001"),
                "Revised text.".to_string(),
                VersionSource::Revised {
                    lora: LoraId::from("lora_sparse"),
                    model: ModelId::from("qwen3.5-4b"),
                },
            )
            .await
            .unwrap();

        let loaded = ledger
            .get_paragraph(&ParagraphId::from("p_001"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.versions.len(), 2);
        assert_eq!(loaded.current_version, 2);
        assert_eq!(loaded.current_text(), Some("Revised text."));
    }

    #[tokio::test]
    async fn paragraph_rollback_preserves_history() {
        let ledger = test_ledger("para_rollback");
        let para = make_paragraph("p_001", "scene_001", "Original text.");
        ledger.save_paragraph(&para).await.unwrap();

        // Update to v2
        ledger
            .update_paragraph(
                &ParagraphId::from("p_001"),
                "Revised text.".to_string(),
                VersionSource::EditorRewrite,
            )
            .await
            .unwrap();

        // Rollback to v1
        ledger
            .rollback_paragraph(&ParagraphId::from("p_001"), 1)
            .await
            .unwrap();

        let loaded = ledger
            .get_paragraph(&ParagraphId::from("p_001"))
            .await
            .unwrap()
            .unwrap();
        // Should have 3 versions: original, revised, rollback
        assert_eq!(loaded.versions.len(), 3);
        assert_eq!(loaded.current_version, 3);
        assert_eq!(loaded.current_text(), Some("Original text."));

        // The rollback version should record where it came from
        let rollback_version = &loaded.versions[2];
        assert_eq!(
            rollback_version.source,
            VersionSource::Rollback { from_version: 1 }
        );
    }

    #[tokio::test]
    async fn paragraph_rollback_fails_for_bad_version() {
        let ledger = test_ledger("para_rollback_bad");
        let para = make_paragraph("p_001", "scene_001", "Text.");
        ledger.save_paragraph(&para).await.unwrap();

        let result = ledger
            .rollback_paragraph(&ParagraphId::from("p_001"), 99)
            .await;
        assert!(result.is_err());
    }

    // ------- Export -------

    #[tokio::test]
    async fn export_plain_text_excludes_disposable() {
        let ledger = test_ledger("export_no_disposable");

        let p1 = make_paragraph("p_001", "scene_001", "First.");
        let mut p2 = make_paragraph("p_002", "scene_001", "Disposable ending.");
        p2.is_disposable = true;
        let p3 = make_paragraph("p_003", "scene_001", "Third.");

        ledger.save_paragraph(&p1).await.unwrap();
        ledger.save_paragraph(&p2).await.unwrap();
        ledger.save_paragraph(&p3).await.unwrap();

        let text = ledger.export_plain_text().await.unwrap();
        assert!(text.contains("First."));
        assert!(!text.contains("Disposable"));
        assert!(text.contains("Third."));
    }

    #[tokio::test]
    async fn export_with_disposable_includes_all() {
        let ledger = test_ledger("export_with_disposable");

        let p1 = make_paragraph("p_001", "scene_001", "First.");
        let mut p2 = make_paragraph("p_002", "scene_001", "Disposable.");
        p2.is_disposable = true;

        ledger.save_paragraph(&p1).await.unwrap();
        ledger.save_paragraph(&p2).await.unwrap();

        let text = ledger.export_plain_text_with_disposable().await.unwrap();
        assert!(text.contains("First."));
        assert!(text.contains("Disposable."));
    }

    #[tokio::test]
    async fn get_paragraphs_in_range_returns_slice() {
        let ledger = test_ledger("para_range");

        for i in 0..5 {
            let p = make_paragraph(
                &format!("p_{:03}", i),
                "scene_001",
                &format!("Paragraph {}.", i),
            );
            ledger.save_paragraph(&p).await.unwrap();
        }

        let range = ledger.get_paragraphs_in_range(1, 3).await.unwrap();
        assert_eq!(range.len(), 2);
        assert_eq!(range[0].text, "Paragraph 1.");
        assert_eq!(range[1].text, "Paragraph 2.");
    }

    // ------- Story Facts -------

    #[tokio::test]
    async fn story_facts_save_load_roundtrip() {
        let ledger = test_ledger("story_facts_roundtrip");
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
            .record("agent", FactValue::Name("Reyes".to_string()))
            .unwrap();
        facts.use_motif("smoke");
        facts.use_motif("smoke");

        ledger.save_story_facts(&facts).await.unwrap();
        let loaded = ledger.load_story_facts().await.unwrap();
        assert_eq!(facts, loaded);
    }

    #[tokio::test]
    async fn story_facts_load_returns_default_when_missing() {
        let ledger = test_ledger("story_facts_missing");
        ledger.init().await.unwrap();
        let loaded = ledger.load_story_facts().await.unwrap();
        assert_eq!(loaded, StoryFacts::default());
        assert!(loaded.facts.is_empty());
        assert!(loaded.motif_uses.is_empty());
    }

    // ------- Access Control -------

    #[tokio::test]
    async fn revisor_view_returns_text_and_register_only() {
        let ledger = test_ledger("revisor_view");
        let para = make_paragraph("p_001", "scene_001", "The archive smelled of smoke.");
        ledger.save_paragraph(&para).await.unwrap();

        let view = ledger
            .get_revisor_view(&ParagraphId::from("p_001"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(view.0, "The archive smelled of smoke.");
        assert_eq!(view.1, "sparse");
    }

    #[tokio::test]
    async fn scene_paragraphs_returns_ordered_lightweight_views() {
        let ledger = test_ledger("scene_paras");

        let p1 = make_paragraph("p_001", "scene_001", "First.");
        let p2 = make_paragraph("p_002", "scene_001", "Second.");
        let p3 = make_paragraph("p_003", "scene_002", "Different scene.");

        ledger.save_paragraph(&p1).await.unwrap();
        ledger.save_paragraph(&p2).await.unwrap();
        ledger.save_paragraph(&p3).await.unwrap();

        let paras = ledger
            .get_scene_paragraphs(&SceneId::from("scene_001"))
            .await
            .unwrap();
        assert_eq!(paras.len(), 2);
        assert_eq!(paras[0].text, "First.");
        assert_eq!(paras[1].text, "Second.");
    }
}
