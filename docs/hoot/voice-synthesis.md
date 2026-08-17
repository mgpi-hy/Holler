# HOOT voice synthesis

HOOT creates one-way mirrored examples:

```text
synthetic current-drafter-like input -> original human-authored target
```

The human paragraph is never generated and generated prose never becomes a
future target. Multiple bounded synthetic variants may share a target, but all
variants inherit that source work's frozen split.

## Generation contract

`holler-synth prepare` snapshots the split corpus, discovered registers, exact
model, prompt bytes, backend settings, and generation limits. It writes
`mirrors/source-manifest.jsonl` and `mirrors/run-manifest.json`.

Generation then performs two operations:

1. `extract_content` reads the human target and its true same-work neighbors.
   It records facts, actions, point of view, tense, entities, dialogue,
   numerals, sensory details, and approximate length.
2. `render_drafter` renders that content in a neutral current-drafter
   distribution. The prompt contains no target author, work title, register
   label, register profile, or target-style instruction.

Neighbors assist content extraction only. Provider training receives the focal
synthetic paragraph, not concatenated flanking context.

The versioned prompts are:

- `holler-synth/prompts/content_mirror_v1.txt`
- `holler-synth/prompts/drafter_render_v1.txt`

## Canonical records

Each pair is a standalone atomic JSON file under `mirrors/pairs/`. Its ID is a
hash of target bytes, register, generator contract, variant, and schema. It
contains source/work/rights metadata, split, content mirror, input and target
hashes, exact generation provenance, quality state, and human reviews.

Provider responses and failures are retained separately under
`mirrors/attempts/`. Completion is derived from canonical pair files; there is
no independent progress list that can get ahead of durable output.

`generation-manifest.json` is written only after generation and hashes every
pristine pair file. Later quality/review mutations are authorized by their own
state manifests; they do not rewrite the pristine generation claim.

## Claude CLI boundary

The CLI backend uses an exact model identifier, structured JSON, one turn, an
isolated temporary working directory, disabled tools/MCP/slash commands, a
hard request deadline, process-group cleanup, classified retries, and usage
capture. Secrets are never placed in argv. Auth/configuration failures are not
retried as transient errors.

Direct debugging commands are:

```bash
cargo run -p holler-synth -- prepare --run .hoot/runs/voice-v1
cargo run -p holler-synth -- generate --run .hoot/runs/voice-v1 --resume
cargo run -p holler-synth -- status --run .hoot/runs/voice-v1
```

Prefer the configured HOOT stages for production so prompt, code, config, and
artifact hashes participate in resume decisions.

## Recovery

- A nonempty pair store requires `--resume`.
- A changed corpus, split, register map, prompt, model, or generator config
  refuses reuse of the old run.
- Pair publication is atomic. A killed write leaves the previous record or no
  record, never an accepted partial JSON file.
- `--allow-partial` preserves successful work but does not certify a complete
  production generation.

The historical one-pass target-style path is compatibility-only and must not
be mixed into a production generation manifest.
