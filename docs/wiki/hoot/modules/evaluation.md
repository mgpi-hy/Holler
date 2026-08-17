# Module: held-out evaluation

`holler-validate::mirrors` performs bounded, live, base-versus-adapter inference
against frozen work-level test pairs.

## Key files

- [`mirrors.rs`](../../../../holler-validate/src/mirrors.rs) — preflight, selection, provider boundary, metrics, publication.
- [`types.rs`](../../../../holler-validate/src/types.rs) — report and gate contracts.
- [`main.rs`](../../../../holler-validate/src/main.rs) — explicit `mirrors --live` CLI.

## Report contract

An exportable report has schema 1, contract `mirror-validation-v1`, terminal
status `passed`, frozen dataset/sidecar/test/registry/profile hashes, per-register
gates, metric contract, and deterministic blind samples.

## Gotchas

- The current semantic measure is a named deterministic lexical proxy.
- Detectors are diagnostic-only.
- The evaluator does not deploy an adapter. The recorded model ID must already
  be callable and complete.
- Any frozen-byte mutation aborts publication.
