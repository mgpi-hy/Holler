"""Schema version for holler_ml output files consumed by holler-core.

Bump when on-disk JSON contracts change in a breaking way. Rust deserializers
warn on mismatch and on missing field (legacy files emit 0 via serde default).
Keep in sync with `HOLLER_ML_SCHEMA_VERSION` in holler-core/src/types/story.rs.
"""

HOLLER_ML_SCHEMA_VERSION: int = 1
