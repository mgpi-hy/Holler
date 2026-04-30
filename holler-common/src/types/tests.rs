#[cfg(test)]
mod tests {
    use chrono::Utc;
    use pretty_assertions::assert_eq;

    use crate::ron_config::holler_pretty_config;
    use crate::types::*;

    fn round_trip<T>(value: &T)
    where
        T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let ron_string = ron::ser::to_string_pretty(value, holler_pretty_config()).unwrap();
        let deserialized: T = ron::from_str(&ron_string).unwrap();
        assert_eq!(
            *value, deserialized,
            "Round-trip failed for RON:\n{ron_string}"
        );
    }

    #[test]
    fn id_types_round_trip() {
        round_trip(&CorpusId::from("corpus_001"));
        round_trip(&CorpusParagraphId::from("cp_001"));
        round_trip(&ClusterId::from("cluster_001"));
        round_trip(&RegisterId::from("register_sparse"));
    }

    #[test]
    fn corpus_entry_round_trip() {
        let entry = CorpusEntry {
            id: CorpusId::from("corpus_001"),
            author: "Virginia Woolf".to_string(),
            work: "The Waves".to_string(),
            source: CorpusSource {
                path: "/data/texts/woolf_waves.txt".to_string(),
                url: Some("https://gutenberg.org/ebooks/12345".to_string()),
                license: "public_domain".to_string(),
                date_ingested: Utc::now(),
                format: IngestFormat::Gutenberg,
            },
            paragraphs: vec![
                CorpusParagraphId::from("cp_001"),
                CorpusParagraphId::from("cp_002"),
                CorpusParagraphId::from("cp_003"),
            ],
        };
        round_trip(&entry);
    }

    #[test]
    fn corpus_source_url_some_round_trip() {
        let source = CorpusSource {
            path: "/data/texts/woolf_waves.txt".to_string(),
            url: Some("https://gutenberg.org/ebooks/12345".to_string()),
            license: "public_domain".to_string(),
            date_ingested: Utc::now(),
            format: IngestFormat::PlainText,
        };
        round_trip(&source);
    }

    #[test]
    fn corpus_source_url_none_round_trip() {
        let source = CorpusSource {
            path: "/data/texts/local_file.txt".to_string(),
            url: None,
            license: "proprietary".to_string(),
            date_ingested: Utc::now(),
            format: IngestFormat::RawDirectory,
        };
        round_trip(&source);
    }

    #[test]
    fn ingest_format_variants_round_trip() {
        round_trip(&IngestFormat::PlainText);
        round_trip(&IngestFormat::Gutenberg);
        round_trip(&IngestFormat::StandardEbooks);
        round_trip(&IngestFormat::RawDirectory);
    }

    #[test]
    fn corpus_paragraph_round_trip() {
        let paragraph = CorpusParagraph {
            id: CorpusParagraphId::from("cp_001"),
            text: "The sun had not yet risen.".to_string(),
            author: "Virginia Woolf".to_string(),
            work: "The Waves".to_string(),
            index: 0,
            text_hash: "abc123def456".to_string(),
            metadata: ParagraphMetadata {
                char_count: 25,
                word_count: 6,
                sentence_count: 1,
            },
        };
        round_trip(&paragraph);
    }

    #[test]
    fn stylometric_profile_round_trip() {
        let profile = StylometricProfile {
            id: CorpusParagraphId::from("cp_001"),
            features: vec![0.42, 1.7, 0.003, 88.5, 0.0],
            feature_names: vec![
                "ttr".to_string(),
                "avg_sentence_length".to_string(),
                "hapax_ratio".to_string(),
                "flesch_score".to_string(),
                "passive_rate".to_string(),
            ],
        };
        round_trip(&profile);
    }

    #[test]
    fn cluster_assignment_with_register_round_trip() {
        let assignment = ClusterAssignment {
            paragraph_id: CorpusParagraphId::from("cp_001"),
            semantic_cluster: ClusterId::from("sem_cluster_04"),
            stylometric_cluster: ClusterId::from("sty_cluster_02"),
            register_label: Some(RegisterId::from("register_sparse")),
        };
        round_trip(&assignment);
    }

    #[test]
    fn cluster_assignment_no_register_round_trip() {
        let assignment = ClusterAssignment {
            paragraph_id: CorpusParagraphId::from("cp_002"),
            semantic_cluster: ClusterId::from("sem_cluster_07"),
            stylometric_cluster: ClusterId::from("sty_cluster_11"),
            register_label: None,
        };
        round_trip(&assignment);
    }

    #[test]
    fn discovered_register_round_trip() {
        let register = DiscoveredRegister {
            id: RegisterId::from("register_sparse"),
            name: "sparse".to_string(),
            description: "Short declarative sentences, minimal subordination, high lexical density"
                .to_string(),
            base_model: "qwen2.5-3b".to_string(),
            lora_rank: 16,
            lora_alpha: 32,
            epochs: 3,
            learning_rate: 0.0002,
            paragraph_ids: vec![
                CorpusParagraphId::from("cp_001"),
                CorpusParagraphId::from("cp_015"),
                CorpusParagraphId::from("cp_042"),
            ],
        };
        round_trip(&register);
    }

    #[test]
    fn register_discovery_map_round_trip() {
        let map = RegisterDiscoveryMap {
            registers: vec![
                DiscoveredRegister {
                    id: RegisterId::from("register_sparse"),
                    name: "sparse".to_string(),
                    description: "Minimal, declarative".to_string(),
                    base_model: "qwen2.5-3b".to_string(),
                    lora_rank: 16,
                    lora_alpha: 32,
                    epochs: 3,
                    learning_rate: 0.0002,
                    paragraph_ids: vec![CorpusParagraphId::from("cp_001")],
                },
                DiscoveredRegister {
                    id: RegisterId::from("register_dense"),
                    name: "dense".to_string(),
                    description: "Complex, subordinated, Latinate".to_string(),
                    base_model: "qwen2.5-3b".to_string(),
                    lora_rank: 16,
                    lora_alpha: 32,
                    epochs: 4,
                    learning_rate: 0.0001,
                    paragraph_ids: vec![
                        CorpusParagraphId::from("cp_020"),
                        CorpusParagraphId::from("cp_021"),
                    ],
                },
            ],
        };
        round_trip(&map);
    }

    #[test]
    fn training_pair_with_context_round_trip() {
        let pair = TrainingPair {
            input_text: "Continue in the sparse register:".to_string(),
            target_text: "The door opened. No one came through.".to_string(),
            register: RegisterId::from("register_sparse"),
            preceding_context: Some("She waited.".to_string()),
            following_context: Some("The window was still open.".to_string()),
        };
        round_trip(&pair);
    }

    #[test]
    fn training_pair_no_context_round_trip() {
        let pair = TrainingPair {
            input_text: "Write a dense sentence about grief:".to_string(),
            target_text: "The grief that had accumulated over decades of small surrenders finally expressed itself not as weeping but as an inability to finish sentences.".to_string(),
            register: RegisterId::from("register_dense"),
            preceding_context: None,
            following_context: None,
        };
        round_trip(&pair);
    }

    // Verify that newtype ID wrappers serialize to bare JSON strings (transparent),
    // not as {"0": "value"} or {"CorpusParagraphId": "value"}.
    #[test]
    fn corpus_paragraph_id_json_is_bare_string() {
        let id = CorpusParagraphId::from("cp_001");
        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(
            json, r#""cp_001""#,
            "CorpusParagraphId should serialize as a bare JSON string"
        );
    }

    // Verify the full ClusterAssignment JSON shape: ID fields appear as bare strings,
    // optional field absent when None.
    #[test]
    fn cluster_assignment_json_format() {
        let assignment = ClusterAssignment {
            paragraph_id: CorpusParagraphId::from("cp_001"),
            semantic_cluster: ClusterId::from("sem_cluster_04"),
            stylometric_cluster: ClusterId::from("sty_cluster_02"),
            register_label: Some(RegisterId::from("register_sparse")),
        };
        let json = serde_json::to_string_pretty(&assignment).unwrap();
        let expected = serde_json::json!({
            "paragraph_id": "cp_001",
            "semantic_cluster": "sem_cluster_04",
            "stylometric_cluster": "sty_cluster_02",
            "register_label": "register_sparse"
        });
        let actual: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            actual, expected,
            "ClusterAssignment JSON shape mismatch:\n{json}"
        );
    }
}
