#[cfg(test)]
mod tests {
    use chrono::Utc;
    use std::io::BufRead;
    use tempfile::NamedTempFile;

    use crate::harness::*;
    use crate::types::ModelId;

    fn sample_request() -> CompletionRequest {
        CompletionRequest {
            model: ModelId::from("claude-opus-4"),
            system_prompt: Some("You are a fiction author.".to_string()),
            messages: vec![Message {
                role: Role::User,
                content: "Write an opening line.".to_string(),
            }],
            temperature: 0.8,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 1024,
            lora_adapter: None,
            effort: None,
        }
    }

    fn sample_response() -> CompletionResponse {
        CompletionResponse {
            text: "The archive smelled of smoke.".to_string(),
            token_count: TokenCount {
                input: 25,
                output: 8,
            },
            model: ModelId::from("claude-opus-4"),
            request_id: "msg_test_001".to_string(),
            timestamp: Utc::now(),
        }
    }

    #[test]
    fn completion_request_json_round_trip() {
        let req = sample_request();
        let json = serde_json::to_string(&req).unwrap();
        let back: CompletionRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(req.model, back.model);
        assert_eq!(req.messages.len(), back.messages.len());
        assert_eq!(req.temperature, back.temperature);
    }

    #[test]
    fn completion_response_json_round_trip() {
        let resp = sample_response();
        let json = serde_json::to_string(&resp).unwrap();
        let back: CompletionResponse = serde_json::from_str(&json).unwrap();
        assert_eq!(resp.text, back.text);
        assert_eq!(resp.token_count.input, back.token_count.input);
        assert_eq!(resp.token_count.output, back.token_count.output);
    }

    #[test]
    fn log_entry_json_round_trip() {
        let entry = LogEntry {
            timestamp: Utc::now(),
            context: CallContext {
                stage: "drafting".to_string(),
                module: "loom".to_string(),
            },
            request: sample_request(),
            response: Some(sample_response()),
            error: None,
            duration_ms: 1234,
        };

        let json = serde_json::to_string(&entry).unwrap();
        let back: LogEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(entry.duration_ms, back.duration_ms);
        assert_eq!(entry.context.stage, back.context.stage);
        assert!(back.response.is_some());
        assert!(back.error.is_none());
    }

    #[tokio::test]
    async fn logger_appends_jsonl() {
        let tmpfile = NamedTempFile::new().unwrap();
        let logger = Logger::new(tmpfile.path());

        let entry1 = LogEntry {
            timestamp: Utc::now(),
            context: CallContext {
                stage: "drafting".to_string(),
                module: "loom".to_string(),
            },
            request: sample_request(),
            response: Some(sample_response()),
            error: None,
            duration_ms: 100,
        };

        let entry2 = LogEntry {
            timestamp: Utc::now(),
            context: CallContext {
                stage: "revision".to_string(),
                module: "revisor".to_string(),
            },
            request: sample_request(),
            response: None,
            error: Some("rate limited".to_string()),
            duration_ms: 50,
        };

        logger.log(&entry1).await.unwrap();
        logger.log(&entry2).await.unwrap();

        // Read back and verify two lines of valid JSON
        let file = std::fs::File::open(tmpfile.path()).unwrap();
        let reader = std::io::BufReader::new(file);
        let lines: Vec<String> = reader.lines().map(|l| l.unwrap()).collect();

        assert_eq!(lines.len(), 2);

        let parsed1: LogEntry = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(parsed1.context.stage, "drafting");
        assert!(parsed1.response.is_some());

        let parsed2: LogEntry = serde_json::from_str(&lines[1]).unwrap();
        assert_eq!(parsed2.context.stage, "revision");
        assert!(parsed2.error.is_some());
    }

    #[test]
    fn error_retriable_classification() {
        assert!(HollerError::RateLimited { retry_after: None }.is_retriable());
        assert!(
            HollerError::ServerError {
                status: 500,
                body: String::new()
            }
            .is_retriable()
        );
        assert!(
            HollerError::ServerError {
                status: 502,
                body: String::new()
            }
            .is_retriable()
        );
        assert!(
            HollerError::ServerError {
                status: 503,
                body: String::new()
            }
            .is_retriable()
        );

        assert!(
            HollerError::ServerError {
                status: 504,
                body: String::new()
            }
            .is_retriable()
        );

        assert!(
            !HollerError::ClientError {
                status: 400,
                body: String::new()
            }
            .is_retriable()
        );
        assert!(
            !HollerError::ClientError {
                status: 401,
                body: String::new()
            }
            .is_retriable()
        );
        assert!(
            !HollerError::ClientError {
                status: 403,
                body: String::new()
            }
            .is_retriable()
        );

        assert!(!HollerError::Pipeline("bad state".to_string()).is_retriable());
    }

    #[test]
    fn error_display_messages() {
        let e = HollerError::RateLimited {
            retry_after: Some(std::time::Duration::from_secs(5)),
        };
        assert!(e.to_string().contains("retry after"));

        let e = HollerError::ServerError {
            status: 500,
            body: "internal".to_string(),
        };
        assert!(e.to_string().contains("500"));

        let e = HollerError::Pipeline("missing paragraph".to_string());
        assert!(e.to_string().contains("missing paragraph"));
    }
}
