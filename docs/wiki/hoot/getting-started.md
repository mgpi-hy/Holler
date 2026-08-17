# Getting started with HOOT

## Prerequisites

- Python 3.11+ with `.[dev]` installed
- Rust toolchain supporting edition 2024
- Git LFS for the pinned embedding weight
- Claude CLI only when synthesis is enabled
- `TOGETHER_API_KEY` only for explicitly authorized training/evaluation

## Setup

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e '.[dev]'
cargo build --workspace
git lfs pull --include='models/embedding/all-MiniLM-L6-v2/model.safetensors'
cp hoot.example.toml hoot.toml
```

## First useful commands

```bash
.venv/bin/python -m holler_ml.embedding.model_store verify
.venv/bin/python -m holler_ml.hoot doctor --config hoot.toml
.venv/bin/python -m holler_ml.hoot plan --config hoot.toml
```

`plan` is read-only. Enable paid settings only after inspecting the exact
commands and configured limits.

## Common workflows

```bash
# Local stages through clustering
.venv/bin/python -m holler_ml.hoot run --config hoot.toml --through clustering

# Resume local work
.venv/bin/python -m holler_ml.hoot run --config hoot.toml

# Explicit paid training after assembly and config opt-in
.venv/bin/python -m holler_ml.hoot train \
  --run .hoot/runs/voice-v1 --submit

# Inspect and verify
.venv/bin/python -m holler_ml.hoot status --run .hoot/runs/voice-v1
.venv/bin/python -m holler_ml.hoot verify --run .hoot/runs/voice-v1
```

See [the operator guide](../../hoot.md) before a live run.
