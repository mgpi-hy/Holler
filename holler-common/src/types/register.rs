use serde::{Deserialize, Serialize};

use super::{CorpusParagraphId, RegisterId};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscoveredRegister {
    pub id: RegisterId,
    pub name: String,
    pub description: String,
    pub base_model: String,
    pub lora_rank: u32,
    pub lora_alpha: u32,
    pub epochs: u32,
    pub learning_rate: f64,
    pub paragraph_ids: Vec<CorpusParagraphId>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegisterDiscoveryMap {
    pub registers: Vec<DiscoveredRegister>,
}
