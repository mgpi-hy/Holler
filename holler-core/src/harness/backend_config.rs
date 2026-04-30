use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::error::HollerError;

/// Configuration for model backends and routing.
///
/// Stored separately from PipelineConfig because it's deployment-specific
/// (API keys, CLI paths) rather than story-specific (model assignments,
/// loom settings).
///
/// PipelineConfig says *which models* to use for each role.
/// BackendConfig says *how to reach* those models.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendConfig {
    /// Named backend definitions. Each backend is a model provider
    /// that implements the ModelClient trait.
    pub backends: HashMap<String, BackendEntry>,

    /// Routing rules checked in order. First matching prefix wins.
    /// If no rule matches, `default_backend` is used.
    pub routes: Vec<RouteRule>,

    /// Fallback backend for model IDs that don't match any route.
    pub default_backend: String,
}

/// A single backend definition.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendEntry {
    pub client_type: ClientType,
}

/// Known client implementations. Each variant maps to a ModelClient
/// implementation in the harness module.
///
/// Adding a new backend requires:
/// 1. Implementing ModelClient for the new client
/// 2. Adding a variant here
/// 3. Handling the variant in the CLI's backend builder
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ClientType {
    /// Anthropic Messages API (direct billing, per-token).
    ClaudeApi {
        /// Environment variable name containing the API key.
        api_key_env: String,
    },

    /// Claude CLI subprocess (Max subscription billing).
    ClaudeCli {
        /// Path to the claude CLI executable. Defaults to "claude".
        command: Option<String>,
    },

    /// Generic subprocess backend. HOLLER sends the flattened prompt on stdin
    /// and reads the model response from stdout.
    CommandCli { command: String, args: Vec<String> },

    /// Together AI completions API (LoRA inference, fine-tuning).
    TogetherApi {
        /// Environment variable name containing the API key.
        api_key_env: String,
    },

    /// OpenAI-compatible chat completions endpoint. Useful for OpenAI,
    /// Gemini's OpenAI-compatible endpoint, local routers, and providers that
    /// expose `/chat/completions`.
    OpenAiCompatibleApi {
        /// Base URL up to the version path, for example
        /// `https://api.openai.com/v1` or a local router URL.
        base_url: String,
        /// Optional environment variable containing the bearer token.
        api_key_env: Option<String>,
    },
}

/// A routing rule mapping model ID prefixes to backend names.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteRule {
    /// Model IDs starting with this string match this rule.
    pub model_prefix: String,
    /// Name of the backend to dispatch to (must be in `backends`).
    pub backend: String,
}

impl BackendConfig {
    /// Load from a RON file.
    pub fn load(path: &Path) -> Result<Self, HollerError> {
        let raw = std::fs::read_to_string(path)?;
        let config: Self = ron::from_str(&raw)?;
        Ok(config)
    }

    /// Save to a RON file.
    pub fn save(&self, path: &Path) -> Result<(), HollerError> {
        let pretty = ron::ser::PrettyConfig::default()
            .struct_names(true)
            .enumerate_arrays(true);
        let serialized = ron::ser::to_string_pretty(self, pretty)?;
        std::fs::write(path, serialized)?;
        Ok(())
    }

    /// Convenience constructor: single Claude CLI backend for everything.
    /// For testing via Max subscription.
    pub fn claude_cli_only() -> Self {
        let mut backends = HashMap::new();
        backends.insert(
            "claude-cli".to_string(),
            BackendEntry {
                client_type: ClientType::ClaudeCli { command: None },
            },
        );

        Self {
            backends,
            routes: Vec::new(),
            default_backend: "claude-cli".to_string(),
        }
    }
}
