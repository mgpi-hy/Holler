# Module: corpus and provenance

`holler-corpus` persists entries/paragraphs in RON and exports both legacy
analysis rows and provenance-complete HOOT rows.

## Key files

- [`store.rs`](../../../../holler-corpus/src/store.rs) — atomic storage, collision checks, ordered export.
- [`main.rs`](../../../../holler-corpus/src/main.rs) — ingestion and export CLI.
- [`training.rs`](../../../../holler-common/src/types/training.rs) — mirror source/rights types.
- [`split.py`](../../../../holler_ml/training/split.py) — deterministic work/component splitting.

## Export contract

Rows retain IDs, text hash, author/work, stable work ID, narrative index, true
neighbors, source and rights metadata. `export-bundle` publishes analysis JSON
and provenance JSONL together.

The splitter connects works sharing exact or near passages, then assigns the
whole component to one split. Output ordering and assignment are independent of
input row order.

## Gotchas

- License labels are not rights decisions.
- Narrative context comes from stored work order, never register membership or
  lexical ID order.
- Acquisition is a separate review boundary; downstream code must not rewrite
  protected acquisition scripts to repair provenance.
