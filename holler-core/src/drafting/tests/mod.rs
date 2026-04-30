//! Drafting module tests, split by concern. Fixtures live in `fixtures.rs`
//! and are `pub(super)` so sibling test modules can import them.

pub(super) mod fixtures;

mod context;
mod dialogue;
mod duplication;
mod parsing;
mod pipeline;
mod prompts;
