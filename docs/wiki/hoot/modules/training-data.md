# Module: training-data validation and assembly

`holler_ml.training` owns the mutable quality/review state and deterministic
derivation of provider JSONL.

## Key files

- [`schema.py`](../../../../holler_ml/training/schema.py) — exact record/manifest schemas and hash verification.
- [`quality.py`](../../../../holler_ml/training/quality.py) — semantic, preservation, style, anomaly, duplicate, retention gates.
- [`review.py`](../../../../holler_ml/training/review.py) — deterministic review sampling/import.
- [`compiler.py`](../../../../holler_ml/training/compiler.py) — rights/split/contamination enforcement and JSONL assembly.
- [`revision_contract.py`](../../../../holler_ml/training/revision_contract.py) — Python side of the shared inference envelope.

## State chain

The generation manifest authorizes pristine pair bytes. Quality uses a journal
to atomically converge all pair mutations, then publishes a quality manifest.
Review publishes a successor manifest. Assembly accepts only the current
authorized state and writes the global dataset manifest last.

## Gotchas

- Accepted rows require a positive train-profile style delta.
- Same-target variants are allowed only for the same source paragraph and split.
- Provider JSONL contains `messages` only; provenance stays in sidecars.
- Calibration has real pinned-model measurements but remains a small bootstrap set.
