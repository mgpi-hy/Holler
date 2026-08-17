# Module: split-aware analysis

Python analysis discovers training-derived structures while preserving the
held-out boundary.

## Components

- [`stylometry`](../../../../holler_ml/stylometry) — 32 canonical prose features.
- [`embedding`](../../../../holler_ml/embedding) — verified local MiniLM vectors and manifest.
- [`clustering`](../../../../holler_ml/clustering) — train-only reducers/clusters/profiles plus held-out assignment.
- [`pacing`](../../../../holler_ml/pacing) — work curves, clusters, exact runtime profiles.
- [`beats`](../../../../holler_ml/beats) — extraction, templates, exact runtime artifacts.

## Important outputs

Clustering emits `registers.json` with both train-only `fit_paragraph_ids` and
all-split assigned `paragraph_ids`. `register_profiles.ron` is the runtime
shape; `register_profiles.json` carries the same rounded bounds for quality
scoring. Pacing and beat manifests enumerate individual runtime JSON paths.

## Gotchas

- All learned transforms, labels, naming, centroids, and profiles use training
  rows only.
- Held-out coverage failures publish a diagnostic report but no success manifest.
- Analysis manifests are the integration surface; directory existence is not
  evidence of completion.
