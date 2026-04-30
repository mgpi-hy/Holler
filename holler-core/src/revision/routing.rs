use crate::harness::{CompletionRequest, Message, Role};
use crate::prompts::revision as prompts;
use crate::types::{PlotScaffold, RegisterConfig, RegisterMap, Scene, StoryMetadata};

/// Look up the RegisterConfig for a given register name.
/// Returns None if the register isn't in the map (e.g., testing mode with no LoRAs).
pub fn lookup_register<'a>(
    register_map: &'a RegisterMap,
    register: &str,
) -> Option<&'a RegisterConfig> {
    register_map.registers.get(register)
}

/// Build a CompletionRequest for LoRA revision of a paragraph.
/// The request targets the Together API via the LoRA adapter field.
///
/// The prompt gives the LoRA model the paragraph text plus scaffold
/// constraints so the revisor cannot dilute scaffolded prose.
/// When `scene`, `metadata`, and `scaffold` are available the scaffold-aware
/// prompt variant is used; old runs without a PlotScaffold pass `None` for
/// `scaffold` and get a gracefully degraded prompt.
pub fn build_revision_request(
    text: &str,
    register: &str,
    config: &RegisterConfig,
    scene: &Scene,
    metadata: &StoryMetadata,
    scaffold: Option<&PlotScaffold>,
) -> CompletionRequest {
    let system_prompt =
        prompts::lora_revision_system_with_scaffold(register, scene, metadata, scaffold);

    CompletionRequest {
        model: config.model.clone(),
        system_prompt: Some(system_prompt),
        messages: vec![Message {
            role: Role::User,
            content: text.to_string(),
        }],
        temperature: config.temperature,
        top_k: None,
        top_p: None,
        repetition_penalty: Some(config.repetition_penalty),
        max_tokens: 1024,
        lora_adapter: Some(config.lora.clone()),
        effort: None, // Together inference, not Claude CLI
    }
}

/// Build a selection context string for the Opus selector.
/// Includes the register name and the original text for comparison.
pub fn build_selection_context(
    original_text: &str,
    register: &str,
    paragraph_position: usize,
    total_paragraphs: usize,
) -> String {
    prompts::revision_selection_context(
        original_text,
        register,
        paragraph_position,
        total_paragraphs,
    )
}
