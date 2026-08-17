# Development and verification

## Prerequisites

- Rust/Cargo supporting edition 2024
- Python 3.11+
- Node.js and npm
- Optional external credentials only for live model, detector, or Together operations

## Setup

```bash
cargo build --workspace
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e '.[dev]'
cd ui && npm ci && cd ..
```

The Python development extra installs the `en_core_web_sm` model required by stylometry tests.

## Local verification

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo test --workspace
cargo clippy --workspace --all-targets --all-features -- -D warnings

.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q holler_ml scripts
uvx ruff check holler_ml scripts --select E9,F63,F7,F82

cd ui
npm run build
npm audit --json
```

The narrow Ruff selection is a correctness gate for syntax and undefined-name failures. The repository still has broader Ruff cleanup work; do not turn all optional style families into blocking policy without a dedicated cleanup.

## Running

```bash
cargo build --release
./target/release/holler new --project ./runs/example --config ./config.ron
./target/release/holler run \
  --project ./runs/example \
  --premise 'A cartographer discovers their maps are being edited at night.' \
  --target-length 5000 \
  --claude-cli
```

Backend routing files live under `backends/`. Pipeline configuration files are not interchangeable with backend configuration.

## UI

In separate terminals:

```bash
cd ui
npm run api
```

```bash
cd ui
npm run dev
```

The API binds to `127.0.0.1:8787`. Trusted browser origins default to `http://localhost:5173` and `http://127.0.0.1:5173`; override with `HOLLER_UI_ALLOWED_ORIGINS` as a comma-separated list.

The API intentionally limits request bodies, premise length, project paths, and retained child-process output. Do not expose it publicly as an authenticated multi-user service.

## Training pipeline

`scripts/run_pipeline.sh` accepts environment overrides:

```bash
PYTHON=.venv/bin/python \
SYNTH_BIN=./target/release/holler-synth \
LORA_BIN=./target/release/holler-lora \
BASE_MODEL=Qwen/Qwen3.5-9B \
./scripts/run_pipeline.sh
```

Clustering writes `clustering/registers.json`; synthesis consumes that same artifact.
