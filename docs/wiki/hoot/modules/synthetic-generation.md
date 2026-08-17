# Module: synthetic generation

`holler-synth` turns each selected human target into a neutral/current-drafter
input without teaching the generator the target register.

## Key files

- [`content_mirror.rs`](../../../../holler-synth/src/content_mirror.rs) — structured content representation.
- [`prompts.rs`](../../../../holler-synth/src/prompts.rs) — versioned extraction/render contracts.
- [`claude.rs`](../../../../holler-synth/src/claude.rs) — isolated structured provider boundary.
- [`pair_store.rs`](../../../../holler-synth/src/pair_store.rs) — atomic pair and attempt persistence.
- [`manifest.rs`](../../../../holler-synth/src/manifest.rs) — run/generation manifest chain.

## Workflow

`prepare` locks corpus, split, registers, prompts, model, and limits. `generate`
extracts content with true neighbors, renders one bounded variant, validates the
cheap structural contract, and atomically publishes a pair. The generation
manifest hashes the complete pristine pair set.

## Gotchas

- Target author/title/register/profile must never enter render prompts.
- Neighbors are extraction context only and do not enter training messages.
- Resumption requires an exact generator contract; `--resume` does not waive
  drift checks.
