use serde::{Deserialize, Serialize};

use super::{ClusterId, CorpusParagraphId, RegisterId};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StylometricProfile {
    pub id: CorpusParagraphId,
    pub features: Vec<f64>,
    pub feature_names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterAssignment {
    pub paragraph_id: CorpusParagraphId,
    pub semantic_cluster: ClusterId,
    pub stylometric_cluster: ClusterId,
    pub register_label: Option<RegisterId>,
}
