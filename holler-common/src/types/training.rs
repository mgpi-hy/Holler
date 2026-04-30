use serde::{Deserialize, Serialize};

use super::RegisterId;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingPair {
    pub input_text: String,
    pub target_text: String,
    pub register: RegisterId,
    pub preceding_context: Option<String>,
    pub following_context: Option<String>,
}
