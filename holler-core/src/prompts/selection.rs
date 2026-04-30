//! Prompt templates for the Loom: selection, dialogue direction, and character voice.

use crate::types::Character;

/// System prompt for the Opus literary selector.
pub const SELECTOR_SYSTEM: &str =
    "You are a literary selection agent. Respond only with the requested JSON.";

/// Build the user message for candidate selection.
pub fn selector_user_message(context: &str, candidate_text: &str) -> String {
    format!(
        "You are selecting the best prose candidate for a fiction project.\n\n\
         Context: {}\n\n\
         Candidates:\n{}\
         Respond with ONLY a JSON object: \
         {{\"index\": <number>, \"rationale\": \"<reason>\"}}\n\
         The index is zero-based. Pick the candidate that best serves the narrative.",
        context, candidate_text
    )
}

/// System prompt for the dialogue director (who speaks next).
pub const DIALOGUE_DIRECTOR_SYSTEM: &str =
    "You are a dialogue director. Respond only with the requested JSON.";

/// Build the user message for the dialogue director.
pub fn dialogue_director_user_message(
    scene_context: &str,
    char_names: &str,
    transcript: &str,
    turn_number: usize,
) -> String {
    format!(
        "You are directing a dialogue scene.\n\n\
         Scene context: {}\n\n\
         Characters present: {}\n\n\
         Dialogue so far:\n{}\n\n\
         Turn {}: Who speaks next? Should they interrupt the previous speaker? \
         Should the dialogue end after this turn?\n\n\
         Respond with ONLY a JSON object:\n\
         {{\"speaker\": \"<name>\", \"interrupts\": <bool>, \"end_dialogue\": <bool>}}",
        scene_context,
        char_names,
        if transcript.is_empty() {
            "(beginning of scene)"
        } else {
            transcript
        },
        turn_number
    )
}

/// Build the character system prompt for dialogue generation.
pub fn character_system_prompt(character: &Character) -> String {
    format!(
        "You are writing dialogue as {}.\n\n\
         Personality: {}\n\
         Speech patterns: {}\n\
         History: {}\n\n\
         Things this character mentions: {}\n\
         Things this character avoids: {}",
        character.name,
        character.personality,
        character.speech_patterns,
        character.history,
        if character.mentions.is_empty() {
            "nothing specific".to_string()
        } else {
            character.mentions.join(", ")
        },
        if character.avoids.is_empty() {
            "nothing specific".to_string()
        } else {
            character.avoids.join(", ")
        },
    )
}

/// Build the user message for generating a dialogue line.
pub fn dialogue_line_user_message(
    scene_context: &str,
    transcript: &str,
    character_name: &str,
) -> String {
    format!(
        "{}\n\nDialogue so far:\n{}\n\nWrite the next line of dialogue for {}. \
         Write ONLY the dialogue line, no attribution or quotation marks.",
        scene_context,
        if transcript.is_empty() {
            "(beginning of scene)".to_string()
        } else {
            transcript.to_string()
        },
        character_name
    )
}
