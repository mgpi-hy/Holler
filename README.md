# HOLLER

AI fiction production pipeline. Generates finished short stories from a one-line premise through a multi-stage process: outlining, drafting, revision, and blind review. This README is for developers running HOLLER locally; basic Rust and CLI familiarity is assumed.

The corpus-to-adapter pre-pipeline is **HOOT**. Its supported, resumable
operator workflow and synthetic mirrored-data contract are documented in
[`docs/hoot.md`](docs/hoot.md). HOOT is separate from the story-writing CLI
described below.

## Why this exists

Single-shot LLM generation produces short stories that are structurally weak and voice-inconsistent. Asking one model to handle outlining, drafting, sentence-level voice, and revision in a single 5,000-word prompt is asking too much of any current model. HOLLER treats fiction generation as a production problem instead of a single prompt.

## Pipeline

HOLLER takes a one-line premise and produces a finished short story of roughly 5,000 words. Each stage of the pipeline runs on the model best suited to its task, and state persists between stages so any run can be resumed. A voice-tuned LoRA handles the revision pass.

Stages run in order:

| Stage | Purpose |
|-------|---------|
| Outlining | Expand premise into scene-level plan |
| StoryMapConstruction | Build narrative structure with beats and pacing |
| Drafting | Write paragraphs scene-by-scene |
| Revision | Apply LoRA-driven voice revision to drafted paragraphs |
| TestReader | Aggregate critic feedback on the draft |
| TargetedRevision | Rewrite paragraphs flagged by critics |
| BlindReview | Final pass: coherence, ending, lexical audit |
| Complete | Export-ready |

## Prerequisites

- **Rust toolchain**, edition 2024. Install via rustup if you don't have it.
- **At least one LLM backend:**
  - Claude CLI with a Max subscription. Install from Anthropic's Claude Code documentation. HOLLER routes through it when you pass `--claude-cli`.
  - Together AI API key, if you want to route stages there. Set `TOGETHER_API_KEY` in the environment and configure per-stage routing in `backends.ron`.
- **A voice-tuned LoRA** uploaded to Together AI, if you want to run the Revision stage. The adapter ID goes in `backends.ron`. Without one, run with `--skip-revision` and paragraphs stop at the Drafted state.

## Install

```bash
cd ~/projects/holler
cargo build --release
```

The binary is `target/release/holler`.

## Quickstart

```bash
# 1. Create a project directory with a config.
./target/release/holler new --project ./my-story --config ./config.ron

# 2. Run the full pipeline.
./target/release/holler run \
  --project ./my-story \
  --premise "A cartographer discovers their maps are being edited at night." \
  --target-length 5000 \
  --claude-cli
```

The pipeline writes state and artifacts into `./my-story/`. Re-running picks up from the last completed stage.

## Commands

```
holler new          Initialize a project from a config
holler run          Run all remaining stages to completion
holler run-stage    Run a single stage (outlining, drafting, revision, ...)
holler resume       Show resumable state for a project
holler status       Print pipeline position without running
holler export       Emit the current story as plain text to stdout
```

All commands take `--project <path>`. See `holler <command> --help` for full flags.

## Configuration

Two config files, both RON:

- **`config.ron`**: project-level. Passed to `holler new`. Defines registers, default target length, and orchestrator options.
- **`backends.ron`**: backend routing. Maps pipeline stages to specific model endpoints. Can be overridden per-run with `--backends`. If `--claude-cli` is passed, all stages route through the Claude CLI regardless of this file.

Backend routing examples live under `backends/`; for example, `backends/claude-api.ron`. `opus-4-7-sans-config.ron` is a pipeline configuration and is not valid for `--backends`.

## Key flags

- `--premise "..."`: required on the first run of a project.
- `--target-length 5000`: target word count. The outliner uses this to scale scene count.
- `--claude-cli`: route everything through the Claude CLI (Max subscription billing). Overrides `--backends`.
- `--skip-revision`: stop paragraphs at the Drafted state (no LoRA pass).
- `--skip-targeted-revision`: skip the post-critic rewrite pass.
- `--registers spare,complex,rhythmic,dialogue,exclamatory`: override the register labels the outliner can assign. Omitting the flag uses the CLI's built-in register palette; pass `--registers default` to disable register-specific prompting.
- `--beat-template-path <path>`: JSON beat template from `holler_ml/beats/templates.py`. Outliner plans scenes to land on the template's beat positions.
- `--pacing-profile-path <path>`: JSON pacing profile. Constrains scene planning to a target pacing shape.

## Workspace layout

```
holler/
├── src/main.rs           # CLI entry
├── holler-core/          # Pipeline, orchestrator, prompts, types
├── holler-common/        # Shared types across crates
├── holler-corpus/        # Training-corpus tooling
├── holler-synth/         # Synthetic data generation
├── holler-lora/          # LoRA training/inference adapters
├── holler-validate/      # Validation and stylometry
├── holler_ml/            # Python side (beats, clustering, embeddings)
└── docs/                 # Additional documentation
```

`holler-core::integration::runner` is the top-level pipeline driver. `holler-core::orchestrator` owns project state and stage transitions.

## Resuming a run

Completed stages checkpoint. Re-running `holler run --project <path>` resumes from the recorded stage. Treat interruptions during a scene draft as requiring inspection: paragraph records may have been written before that scene's state checkpoint. `--premise` and `--target-length` are loaded from saved state and do not need to be re-passed on resume.

```bash
holler resume --project ./my-story    # Show where it stopped.
holler run --project ./my-story       # Continue.
```

## Exporting

```bash
holler export --project ./my-story > story.txt
holler export --project ./my-story --with-issues > story-with-report.txt
```

`--with-issues` appends the aggregated editor report (TestReader, artifact check, lexical audit, ending review) after the story text.

## Logging

Tracing is initialized with an env filter. Default level is `holler=info`. Override:

```bash
RUST_LOG=holler=debug,holler_core::orchestrator=trace holler run ...
```

## Backends

The harness supports four client types:

- `ClaudeCliClient`: shells out to the Claude CLI. Uses Max subscription billing.
- `TogetherClient`: Together AI API. Used for the LoRA revision stage.
- `RoutingClient`: dispatches per stage based on `backends.ron`.
- `RetryClient`: wraps any of the above with retry logic.

The `--claude-cli` flag forces a `ClaudeCliClient` for every stage, bypassing the routing config.

## Troubleshooting

**`error: premise required for new run`**
The project has no saved state and no `--premise` was passed. Add `--premise "..."`.

**Revision stage hangs or 429s**
Check Together AI rate limits and the LoRA endpoint status. `--skip-revision` leaves paragraphs in the Drafted state if you need to unblock the pipeline.

**Pipeline runs the wrong stage**
Check `holler status --project <path>`. The orchestrator resumes from the next incomplete stage. If a previous stage wrote partial output and crashed, the recovery logic in `orchestrator/recovery.rs` may need a manual reset.
