use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use tracing::debug;

use super::client::ModelClient;
use super::error::HollerError;
use super::types::{CompletionRequest, CompletionResponse};

/// Routes completion requests to different backends based on model ID.
///
/// The pipeline uses multiple model backends (Claude API, Together AI, CLI, etc.).
/// Each module just sets the model field on CompletionRequest; the RoutingClient
/// dispatches to the right backend transparently.
///
/// Routes are checked in order; first matching prefix wins.
/// If no route matches, the default backend is used.
pub struct RoutingClient {
    backends: HashMap<String, Arc<dyn ModelClient>>,
    routes: Vec<(String, String)>, // (model_id_prefix, backend_name)
    default_backend: String,
}

impl RoutingClient {
    pub fn new(default_backend: impl Into<String>) -> Self {
        Self {
            backends: HashMap::new(),
            routes: Vec::new(),
            default_backend: default_backend.into(),
        }
    }

    /// Register a named backend. The name is used in route rules.
    pub fn register_backend(&mut self, name: impl Into<String>, client: Arc<dyn ModelClient>) {
        self.backends.insert(name.into(), client);
    }

    /// Add a routing rule: requests whose model ID starts with `prefix`
    /// are dispatched to the named backend.
    pub fn add_route(&mut self, model_prefix: impl Into<String>, backend_name: impl Into<String>) {
        self.routes.push((model_prefix.into(), backend_name.into()));
    }

    fn resolve_backend(&self, model_id: &str) -> Result<&Arc<dyn ModelClient>, HollerError> {
        for (prefix, backend_name) in &self.routes {
            if model_id.starts_with(prefix.as_str()) {
                debug!(
                    model = model_id,
                    prefix = prefix.as_str(),
                    backend = backend_name.as_str(),
                    "routed by prefix"
                );
                return self.backends.get(backend_name).ok_or_else(|| {
                    HollerError::Pipeline(format!(
                        "route matched prefix '{}' -> backend '{}', \
                         but backend not registered",
                        prefix, backend_name
                    ))
                });
            }
        }

        debug!(
            model = model_id,
            backend = self.default_backend.as_str(),
            "routed to default"
        );
        self.backends.get(&self.default_backend).ok_or_else(|| {
            HollerError::Pipeline(format!(
                "no route matched model '{}' and default backend '{}' \
                 not registered",
                model_id, self.default_backend
            ))
        })
    }
}

#[async_trait]
impl ModelClient for RoutingClient {
    async fn complete(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, HollerError> {
        let backend = self.resolve_backend(&request.model.0)?;
        backend.complete(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::types::{Message, Role, TokenCount};
    use crate::types::ModelId;
    use chrono::Utc;

    struct MockClient {
        name: String,
    }

    #[async_trait]
    impl ModelClient for MockClient {
        async fn complete(
            &self,
            _request: &CompletionRequest,
        ) -> Result<CompletionResponse, HollerError> {
            Ok(CompletionResponse {
                text: format!("from-{}", self.name),
                token_count: TokenCount {
                    input: 0,
                    output: 0,
                },
                model: ModelId("mock".to_string()),
                request_id: "test".to_string(),
                timestamp: Utc::now(),
            })
        }
    }

    fn make_request(model: &str) -> CompletionRequest {
        CompletionRequest {
            model: ModelId(model.to_string()),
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

    #[tokio::test]
    async fn routes_by_prefix() {
        let mut router = RoutingClient::new("default");
        router.register_backend(
            "claude",
            Arc::new(MockClient {
                name: "claude".to_string(),
            }),
        );
        router.register_backend(
            "together",
            Arc::new(MockClient {
                name: "together".to_string(),
            }),
        );
        router.register_backend(
            "default",
            Arc::new(MockClient {
                name: "default".to_string(),
            }),
        );
        router.add_route("claude-", "claude");
        router.add_route("Qwen", "together");

        let resp = router
            .complete(&make_request("claude-opus-4-6"))
            .await
            .unwrap();
        assert_eq!(resp.text, "from-claude");

        let resp = router.complete(&make_request("Qwen3.5-4B")).await.unwrap();
        assert_eq!(resp.text, "from-together");

        let resp = router
            .complete(&make_request("unknown-model"))
            .await
            .unwrap();
        assert_eq!(resp.text, "from-default");
    }

    #[tokio::test]
    async fn first_matching_route_wins() {
        let mut router = RoutingClient::new("default");
        router.register_backend(
            "a",
            Arc::new(MockClient {
                name: "a".to_string(),
            }),
        );
        router.register_backend(
            "b",
            Arc::new(MockClient {
                name: "b".to_string(),
            }),
        );
        router.register_backend(
            "default",
            Arc::new(MockClient {
                name: "default".to_string(),
            }),
        );
        router.add_route("claude-", "a");
        router.add_route("claude-opus", "b"); // more specific but second

        let resp = router
            .complete(&make_request("claude-opus-4-6"))
            .await
            .unwrap();
        assert_eq!(resp.text, "from-a"); // first match wins
    }

    #[tokio::test]
    async fn missing_backend_errors() {
        let mut router = RoutingClient::new("nonexistent");
        router.register_backend(
            "claude",
            Arc::new(MockClient {
                name: "claude".to_string(),
            }),
        );

        let result = router.complete(&make_request("unknown-model")).await;
        assert!(result.is_err());
    }
}
