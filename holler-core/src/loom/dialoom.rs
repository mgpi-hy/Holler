use std::sync::Arc;

use tracing::warn;

use crate::harness::{CallContext, CompletionRequest, Harness, HollerError, Message, Role};
use crate::prompts::selection as prompts;
use crate::types::{Character, CharacterId, LoraId, ModelId};

use super::selector::Selector;

/// A single dialogue turn: who spoke and what they said.
#[derive(Clone, Debug)]
pub struct DialogueTurn {
    pub character_id: CharacterId,
    pub character_name: String,
    pub text: String,
    pub was_interrupted: bool,
}

/// Result of a full dialogue generation.
#[derive(Clone, Debug)]
pub struct DialogueResult {
    pub turns: Vec<DialogueTurn>,
    /// The full transcript with attributions (e.g., "Maren: line\nElias: line").
    pub full_text: String,
}

/// Configuration for a character in dialogue: their identity + which model voices them.
pub struct DialogueCharacter {
    pub character: Character,
    pub model: ModelId,
    pub lora_adapter: Option<LoraId>,
}

/// The dialogue sub-module of the Loom.
///
/// Generates dialogue turn-by-turn. Each turn:
/// 1. Opus determines who speaks next (and whether they interrupt)
/// 2. N candidate lines are generated for that character
/// 3. Opus selects the best line
/// 4. The selected line becomes context for the next turn
pub struct Dialoom {
    harness: Arc<Harness>,
    selector: Arc<dyn Selector>,
    candidates_per_turn: usize,
}

impl Dialoom {
    pub fn new(
        harness: Arc<Harness>,
        selector: Arc<dyn Selector>,
        candidates_per_turn: usize,
    ) -> Self {
        Self {
            harness,
            selector,
            candidates_per_turn,
        }
    }

    /// Generate a dialogue scene turn by turn.
    pub async fn generate(
        &self,
        characters: &[DialogueCharacter],
        scene_context: &str,
        max_turns: usize,
        opus_model: &ModelId,
    ) -> Result<DialogueResult, HollerError> {
        if characters.is_empty() {
            return Err(HollerError::Pipeline(
                "no characters provided for dialogue".to_string(),
            ));
        }

        let mut turns: Vec<DialogueTurn> = Vec::new();
        let mut transcript = String::new();

        for turn_idx in 0..max_turns {
            // 1. Opus decides who speaks next
            let speaker = self
                .determine_speaker(characters, &transcript, scene_context, opus_model, turn_idx)
                .await?;

            let char_config = characters
                .iter()
                .find(|c| c.character.id == speaker.character_id)
                .ok_or_else(|| {
                    HollerError::Pipeline(format!(
                        "speaker {} not found in character list",
                        speaker.character_id
                    ))
                })?;

            // 2. Fan out N candidate lines for this character
            let system_prompt = prompts::character_system_prompt(&char_config.character);
            let user_prompt = prompts::dialogue_line_user_message(
                scene_context,
                &transcript,
                &char_config.character.name,
            );

            let request = CompletionRequest {
                model: char_config.model.clone(),
                system_prompt: Some(system_prompt),
                messages: vec![Message {
                    role: Role::User,
                    content: user_prompt,
                }],
                temperature: 0.8,
                top_k: None,
                top_p: None,
                repetition_penalty: Some(1.1),
                max_tokens: 256,
                lora_adapter: char_config.lora_adapter.clone(),
                effort: Some("low".into()), // dialogue drafting is simpler
            };

            let call_context = CallContext {
                stage: "drafting".to_string(),
                module: format!("dialoom[turn_{}]", turn_idx),
            };

            let responses = self
                .harness
                .complete_n(&request, self.candidates_per_turn, &call_context)
                .await?;

            let candidates: Vec<String> = responses.iter().map(|r| r.text.clone()).collect();

            // 3. Opus selects the best line
            let selected_text = if candidates.len() == 1 {
                candidates[0].clone()
            } else {
                let selection_context = format!(
                    "Selecting dialogue for {} in context: {}\nTranscript:\n{}",
                    char_config.character.name, scene_context, transcript
                );
                let selection = self
                    .selector
                    .select(&candidates, &selection_context)
                    .await?;
                candidates[selection.index].clone()
            };

            // 4. Handle interruption: truncate and add em dash
            let line = if speaker.interrupts {
                truncate_for_interruption(&selected_text)
            } else {
                selected_text
            };

            // 5. Append to transcript
            let attributed = format!("{}: {}", char_config.character.name, line);
            if !transcript.is_empty() {
                transcript.push('\n');
            }
            transcript.push_str(&attributed);

            turns.push(DialogueTurn {
                character_id: char_config.character.id.clone(),
                character_name: char_config.character.name.clone(),
                text: line,
                was_interrupted: speaker.interrupts,
            });

            if speaker.end_dialogue {
                break;
            }
        }

        Ok(DialogueResult {
            turns,
            full_text: transcript,
        })
    }

    /// Ask Opus who speaks next in the dialogue.
    async fn determine_speaker(
        &self,
        characters: &[DialogueCharacter],
        transcript: &str,
        scene_context: &str,
        opus_model: &ModelId,
        turn_index: usize,
    ) -> Result<SpeakerDecision, HollerError> {
        let char_names: Vec<&str> = characters
            .iter()
            .map(|c| c.character.name.as_str())
            .collect();

        let request = CompletionRequest {
            model: opus_model.clone(),
            system_prompt: Some(prompts::DIALOGUE_DIRECTOR_SYSTEM.to_string()),
            messages: vec![Message {
                role: Role::User,
                content: prompts::dialogue_director_user_message(
                    scene_context,
                    &char_names.join(", "),
                    transcript,
                    turn_index + 1,
                ),
            }],
            temperature: 0.3,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            max_tokens: 128,
            lora_adapter: None,
            effort: Some("medium".into()),
        };

        let call_context = CallContext {
            stage: "drafting".to_string(),
            module: format!("dialoom_director[turn_{}]", turn_index),
        };

        let response = self.harness.complete(&request, &call_context).await?;
        parse_speaker_decision(&response.text, characters)
    }
}

// --- Internal types and helpers ---

pub(crate) struct SpeakerDecision {
    pub(crate) character_id: CharacterId,
    pub(crate) interrupts: bool,
    pub(crate) end_dialogue: bool,
}

/// Truncate a line at roughly 2/3 and append a dash to simulate interruption.
pub(crate) fn truncate_for_interruption(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() <= 3 {
        return format!(
            "{}—",
            text.trim_end_matches(|c: char| c.is_ascii_punctuation())
        );
    }
    let cut_point = (words.len() * 2) / 3;
    let truncated: String = words[..cut_point].join(" ");
    format!(
        "{}—",
        truncated.trim_end_matches(|c: char| c.is_ascii_punctuation())
    )
}

pub(crate) fn parse_speaker_decision(
    text: &str,
    characters: &[DialogueCharacter],
) -> Result<SpeakerDecision, HollerError> {
    // Extract JSON from response
    let json_text = crate::json_utils::extract_json_object(text).unwrap_or(text);

    if let Ok(value) = serde_json::from_str::<serde_json::Value>(json_text) {
        let speaker_name = value.get("speaker").and_then(|v| v.as_str()).unwrap_or("");
        let interrupts = value
            .get("interrupts")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let end_dialogue = value
            .get("end_dialogue")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // Match by name (case-insensitive exact, then substring)
        let found = characters
            .iter()
            .find(|c| c.character.name.eq_ignore_ascii_case(speaker_name))
            .or_else(|| {
                characters.iter().find(|c| {
                    speaker_name
                        .to_lowercase()
                        .contains(&c.character.name.to_lowercase())
                        || c.character
                            .name
                            .to_lowercase()
                            .contains(&speaker_name.to_lowercase())
                })
            });

        if let Some(char_config) = found {
            return Ok(SpeakerDecision {
                character_id: char_config.character.id.clone(),
                interrupts,
                end_dialogue,
            });
        }
    }

    // Fallback: first character speaks
    warn!(
        response = %crate::text::byte_prefix(text, 100),
        "could not parse speaker decision, falling back to first character"
    );
    if let Some(first) = characters.first() {
        Ok(SpeakerDecision {
            character_id: first.character.id.clone(),
            interrupts: false,
            end_dialogue: false,
        })
    } else {
        Err(HollerError::Pipeline(
            "no characters available for dialogue".to_string(),
        ))
    }
}
