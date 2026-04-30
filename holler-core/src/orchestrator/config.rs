use std::fs;
use std::path::Path;

use crate::harness::HollerError;
use crate::types::PipelineConfig;

/// Load a PipelineConfig from a RON file.
pub fn load_config(path: &Path) -> Result<PipelineConfig, HollerError> {
    let raw = fs::read_to_string(path)?;
    let config: PipelineConfig = ron::from_str(&raw)?;
    Ok(config)
}

/// Save a PipelineConfig to a RON file.
pub fn save_config(config: &PipelineConfig, path: &Path) -> Result<(), HollerError> {
    let pretty = ron::ser::PrettyConfig::default()
        .struct_names(true)
        .enumerate_arrays(true);
    let serialized = ron::ser::to_string_pretty(config, pretty)?;
    fs::write(path, serialized)?;
    Ok(())
}
