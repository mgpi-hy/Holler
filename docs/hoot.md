# HOOT operator guide

HOOT is HOLLER's corpus-to-runtime build pipeline. HOLLER writes stories; HOOT
builds the register definitions, pacing profiles, beat templates, mirrored
training datasets, LoRA registry, evaluation report, and runtime bundle that
HOLLER consumes.

The supported operator surface is:

```text
python -m holler_ml.hoot doctor --config hoot.toml
python -m holler_ml.hoot plan   --config hoot.toml
python -m holler_ml.hoot run    --config hoot.toml [--through STAGE]
python -m holler_ml.hoot status --run .hoot/runs/voice-v1
python -m holler_ml.hoot verify --run .hoot/runs/voice-v1
python -m holler_ml.hoot train  --run .hoot/runs/voice-v1 --submit
```

`scripts/run_pipeline.sh` is a thin compatibility wrapper around this CLI.
Copy [`hoot.example.toml`](../hoot.example.toml) to `hoot.toml` before changing
paths or enabling an external action.

## Safety model

Local deterministic stages run through `hoot run`. Four external-state gates
are closed by default:

- `external.synthesis` authorizes Claude-backed beat or mirror generation.
- `external.submit_training` and the separate `hoot train --submit` command
  are both required before a training upload or submission.
- `external.paid_validation` authorizes live base-versus-adapter inference.
- `external.deploy` never deploys implicitly; bundle installation remains a
  separate explicit operation.

Planning, status, verification, and a training preview make no paid calls.
Credentials are read from environment variables at the provider boundary.

## Stage graph

```mermaid
flowchart TD
    C[corpus-export] --> S[split]
    S --> Y[stylometry]
    S --> E[embedding]
    Y --> K[clustering]
    E --> K
    Y --> P[pacing]
    C --> B[beats]
    K --> MP[mirror-prepare]
    P --> MP
    B --> MP
    MP --> MG[mirror-generate]
    MG --> MV[mirror-validate]
    MV --> MA[mirror-assemble]
    MA --> L[lora-train]
    L --> V[validate]
    K --> R[runtime-bundle]
    P --> R
    B --> R
    V --> R
```

The split is created before any learned fit. Scalers, reducers, clustering,
register profiles, and centroids fit training rows only; validation and test
rows are transformed and assigned afterward.

## First run

```bash
cp hoot.example.toml hoot.toml
git lfs pull --include='models/embedding/all-MiniLM-L6-v2/model.safetensors'
.venv/bin/python -m holler_ml.embedding.model_store verify
.venv/bin/python -m holler_ml.hoot doctor --config hoot.toml
.venv/bin/python -m holler_ml.hoot plan --config hoot.toml
```

Inspect the plan before enabling synthesis. A normal local run stops at the
first disabled paid boundary. After an explicitly authorized training run,
use `hoot status`; it reports provider lifecycle stages as `submitted` or
`trained`, evaluation as `validated`, and export as `bundled`. It never calls a
mere submission “pipeline complete.”

## Resume and integrity

Each stage records config, code, input, and output SHA-256 digests in
`RUN/manifests/<stage>.json`. A stage is reusable only when every digest still
matches. Writes use sibling temporary files, `fsync`, and atomic replacement
where the artifact contract requires it. A per-run advisory lock refuses a
second writer. Configuration drift refuses reuse of the same run directory.

Use:

```bash
python -m holler_ml.hoot status --run .hoot/runs/voice-v1
python -m holler_ml.hoot verify --run .hoot/runs/voice-v1
python -m holler_ml.hoot plan --config hoot.toml --from mirror-validate
```

Missing inputs are blockers; changed or corrupt outputs are stale. Do not edit
a manifest to “repair” a run. Restore the expected bytes or force the owning
stage in a configuration-consistent run.

## Artifact map

| Boundary | Commit artifact | Important payloads |
|---|---|---|
| Corpus | `artifacts/corpus-manifest.jsonl` | provenance, rights, work order, true neighbors |
| Split | `artifacts/split-manifest.jsonl` | work/component grouped train/validation/test |
| Embedding | `artifacts/embeddings/manifest.json` | IDs, matrix and pinned model identity |
| Clustering | `artifacts/clustering/manifest.json` | registers, assignments, train-only RON/JSON profiles |
| Pacing | `artifacts/pacing/manifest.json` | clusters and individual runtime profile JSON |
| Beats | `artifacts/beats/manifest.json` | extraction analysis and runtime template JSON |
| Mirrors | `mirrors/generation-manifest.json` | immutable pristine pair artifact set |
| Quality | `mirrors/quality-manifest.json` | calibrated gates, retention, authorized pair state |
| Dataset | `datasets/manifest.json` | per-register sidecars and provider JSONL hashes |
| Training | `adapters.ron` | dataset/config-bound provider lifecycle |
| Evaluation | `validation/report.json` | frozen test hashes, gates, blind samples |
| Runtime | `runtime-bundle/bundle-manifest.json` | complete runtime file hashes and references |

## Further reading

- [Voice synthesis](hoot/voice-synthesis.md)
- [Mirrored training data](hoot/mirrored-data.md)
- [Local model assets](hoot/model-assets.md)
- [Held-out evaluation](hoot/evaluation.md)
- [Rights and provenance](hoot/rights-and-provenance.md)
- [Data-card template](hoot/data-card-template.md)
- [HOOT reference wiki](wiki/hoot/README.md)

Corpus acquisition scripts are intentionally outside this review. This guide
describes provenance and rights enforcement after ingestion and does not alter
or endorse an acquisition source.
