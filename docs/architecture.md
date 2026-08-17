# HOLLER architecture

HOLLER is a mixed Rust, Python, and TypeScript system for building fiction through a resumable staged pipeline.

## Runtime path

```text
React UI (ui/src)
  -> loopback Node adapter (ui/server.mjs)
  -> holler Rust CLI (src/main.rs)
  -> PipelineRunner (holler-core/src/integration/runner.rs)
  -> Orchestrator + Ledger (holler-core/src/orchestrator, ledger)
  -> model harnesses / local CLI processes
  -> project RON, JSON, JSONL, Markdown, and text artifacts
```

The Node service is an adapter over project artifacts and the Rust CLI. It is not the source of truth for schemas. Rust types and ledger serialization are authoritative.

## Rust workspace

- `src/main.rs`: user-facing `holler` CLI.
- `holler-common`: shared identifiers, corpus/register types, and RON formatting.
- `holler-core`: pipeline stages, orchestration, persistence, model routing, retries, drafting, revision, review, and export.
- `holler-corpus`: corpus ingestion, paragraph chunking, persistence, and JSON export.
- `holler-synth`: two-stage neutral mirror generation with atomic canonical pair records.
- `holler-lora`: verified Together file/training lifecycle and runtime-bundle export.
- `holler-validate`: frozen held-out base-versus-adapter evaluation and optional detector diagnostics.

HOOT's supported corpus-to-runtime graph, manifests, paid boundaries, and
recovery rules are documented in [`hoot.md`](hoot.md). Its training path uses a
work-grouped split before fitting, calibrated mirror quality/review state,
assistant-only SFT loss, frozen held-out evaluation, and a validated runtime
bundle.

## Python package

- `stylometry`: spaCy-backed prose measurements.
- `clustering`: semantic/stylometric register discovery.
- `pacing`: work-level pacing curves and clustering.
- `beats`: beat extraction and templates.
- `training`: grouped splits, mirror quality/review, and deterministic dataset assembly.
- `hoot`: content-addressed orchestration and lifecycle status.
- `detection`: Pangram/GPTZero aggregation.

`holler_ml` tests are the supported pytest collection root. Files under `scripts/` are operational programs, not unit tests.

## Pipeline stages

1. Outlining
2. Story-map construction
3. Drafting
4. Revision
5. Test reader
6. Targeted revision
7. Blind review
8. Complete/submission packet

`pipeline_state.ron` records stage and chunk state. Paragraph content and history live in `paragraphs/*.ron`; `paragraph_index.ron` defines canonical narrative order. Random paragraph UUID order must never be used as story order.

## Artifact contracts

- `config.ron`: `PipelineConfig`, used by `holler new`.
- `backends/*.ron`: `BackendConfig`, used by `--backends`.
- `run_config.ron`: saved per-run inputs and flags.
- `story_map.ron`: scenes, characters, plot scaffold, and scene registers.
- `paragraph_index.ron`: scene and paragraph narrative order.
- `paragraphs/*.ron`: versioned paragraph records.
- `pipeline_state.ron`: pipeline/chunk state.
- `editor_issues.ron` and `editor_report.md`: review artifacts.
- `blind_review.json`: final quality-gate votes.
- `story.txt`, `system_card.md`, `submission.md`: final exports.
- `logs/api_calls.jsonl`: model-call log.

## Correctness boundaries

- A stage advances only after its exit criteria pass.
- Blind review is fail-closed: malformed or failed reviews reject; rejected stories do not become `Final` or `Complete`.
- Revision backend failures remain pending and stop the stage; they are not equivalent to “no LoRA configured.”
- Canonical paragraph order comes from `paragraph_index.ron`.
- Corrupt synthesis progress is an error; only a missing progress file starts a new run.
- User/data-derived output names must pass filename validation.

## Known architectural risks

See `docs/code-review-2026-08-07.md`. The most important unresolved risks are partial-scene resume reconciliation, cross-process project locking, recovery-state persistence, and replacing the UI's regex-based RON parsing with a schema-aware Rust/JSON boundary.
