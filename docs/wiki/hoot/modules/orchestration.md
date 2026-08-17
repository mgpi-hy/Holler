# Module: HOOT orchestration

`holler_ml.hoot` is the noninteractive control plane. It loads one strict TOML
configuration, selects a topological stage slice, applies paid-action guards,
executes argv without a shell, and publishes verified stage state.

## Key files

- [`config.py`](../../../../holler_ml/hoot/config.py) — strict dataclasses, path containment, model/training drift checks.
- [`stages.py`](../../../../holler_ml/hoot/stages.py) — stable stage enum, dependencies, paid-stage set.
- [`manifest.py`](../../../../holler_ml/hoot/manifest.py) — canonical digests and atomic stage records.
- [`runner.py`](../../../../holler_ml/hoot/runner.py) — planning, locking, reuse, failure state, semantic status.
- [`__main__.py`](../../../../holler_ml/hoot/__main__.py) — doctor/plan/run/status/verify/train CLI.

## Public API

- `HootConfig.load(path) -> HootConfig`
- `HootRunner.plan(...) -> tuple[StagePlan, ...]`
- `HootRunner.run(...) -> tuple[StagePlan, ...]`
- `HootRunner.status() -> dict`
- `HootRunner.verify() -> tuple[str, ...]`

## Gotchas

- A run directory belongs to one semantic config digest.
- Reuse verifies relevant production code, not only orchestration code.
- Paid authorization is checked only when execution is needed; a previously
  verified paid output can be reused without spending again.
- `complete` is internal stage-command completion. Operator status maps paid
  lifecycle to `submitted`, `trained`, `validated`, and `bundled`.
