//! Centralized prompt templates for all pipeline stages.
//!
//! Each submodule groups prompts by pipeline stage. Prompt TEXT lives here;
//! the call sites that format dynamic content and build CompletionRequests
//! remain in their respective modules but import the templates from here.
//!
//! Drafting prompts live in `crate::drafting::prompts` (already well-organized)
//! and are re-exported here for discoverability.

pub mod editing;
pub mod outlining;
pub mod revision;
pub mod selection;

// Re-export drafting prompts so all prompt text is findable from one root.
pub use crate::drafting::prompts as drafting;
