# Module: provider training

`holler-lora` verifies dataset bytes, executes the current Together upload and
fine-tune contract, and persists content-addressed lifecycle state.

## Key files

- [`manifest.rs`](../../../../holler-lora/src/manifest.rs) — strict global/per-register dataset readers.
- [`client.rs`](../../../../holler-lora/src/client.rs) — signed upload, preprocess polling, fine-tune/status API.
- [`types.rs`](../../../../holler-lora/src/types.rs) — pinned request and provider response types.
- [`store.rs`](../../../../holler-lora/src/store.rs) — atomic adapter registry and idempotency.
- [`main.rs`](../../../../holler-lora/src/main.rs) — preview, explicit submit/resume/status CLI.

## Training identity

One submission key is `(per-register sidecar SHA-256, training-config SHA-256)`.
Global manifests expand to deterministically sorted sidecars. `--resume` skips
only exact recorded keys and saves after every provider-confirmed job; default
duplicates fail and `--force-resubmit` is explicit.

## Gotchas

- `--submit` is mandatory; preview performs no network action.
- Train and validation files both complete preprocessing before submission.
- Input masking is nested under `training_method`, not the deprecated top-level field.
- Submitted is not trained. Poll provider jobs and persist terminal state before evaluation.
