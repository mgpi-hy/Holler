# HOOT reference wiki

HOOT is the content-addressed build system that turns an exported literary
corpus into runtime voice assets for HOLLER. It combines Rust generation and
provider clients with Python analysis, leakage control, quality validation,
and orchestration.

## Key concepts

- **Run** — one immutable semantic configuration rooted at a dedicated run directory.
- **Stage manifest** — code/config/input/output hashes authorizing safe reuse.
- **Mirror** — synthetic drafter-like input paired one-way with a human target.
- **Frozen split** — work/duplicate-component assignment created before fitting.
- **Runtime bundle** — validated, parseable RON assets plus a hash manifest.

## Entry points

- [`holler_ml/hoot/__main__.py`](../../../holler_ml/hoot/__main__.py) — supported HOOT operator CLI.
- [`holler-corpus/src/main.rs`](../../../holler-corpus/src/main.rs) — corpus/export boundary.
- [`holler-synth/src/main.rs`](../../../holler-synth/src/main.rs) — canonical mirror preparation/generation.
- [`holler_ml/training/__main__.py`](../../../holler_ml/training/__main__.py) — split, quality, review, assembly.
- [`holler-lora/src/main.rs`](../../../holler-lora/src/main.rs) — training lifecycle and runtime export.
- [`holler-validate/src/main.rs`](../../../holler-validate/src/main.rs) — held-out live evaluation.

## Module map

| Module | Purpose |
|---|---|
| [Orchestration](modules/orchestration.md) | Config, DAG, manifests, locking, lifecycle |
| [Corpus and provenance](modules/corpus-provenance.md) | Ordered export and rights metadata |
| [Analysis](modules/analysis.md) | Split-aware stylometry, embedding, clustering, pacing, beats |
| [Synthetic generation](modules/synthetic-generation.md) | Neutral two-step mirrors and atomic pair store |
| [Training data](modules/training-data.md) | Quality, review, contamination, provider assembly |
| [Provider training](modules/provider-training.md) | Together contract, idempotency, registry |
| [Evaluation](modules/evaluation.md) | Frozen base-versus-adapter held-out comparison |
| [Runtime handoff](modules/runtime-handoff.md) | Deterministic runtime bundle export/verification |

See [architecture.md](architecture.md), [getting-started.md](getting-started.md),
the [core type diagram](diagrams/class-diagram.md), and the
[workflow sequences](diagrams/sequences.md).
