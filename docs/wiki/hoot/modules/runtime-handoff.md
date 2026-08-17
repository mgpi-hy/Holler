# Module: runtime handoff

`holler-lora::runtime_export` consolidates passed HOOT artifacts into one
deterministic directory for explicit installation.

## Public API

- `export_runtime_bundle(run, output)`
- `verify_runtime_bundle(bundle)`
- CLI: `holler-lora export-runtime --run RUN --output OUTPUT`

## Outputs

The exporter writes `registers.ron`, `register_profiles.ron`,
`pacing_profiles.ron`, `beat_templates.ron`, and `adapters.ron` atomically,
then publishes `bundle-manifest.json` last. Register coverage, adapter status,
base model, hyperparameters, assistant-only loss, validation hashes, and all
analysis source hashes must agree.

Real `holler-core` types parse the register/profile/pacing/beat artifacts before
publication. Bundle verification rehashes every file and parses it again.

## Gotchas

- Output is mandatory and cannot be an implicit active project directory.
- Export does not deploy endpoints.
- Runtime inference defaults absent from clustering are explicit manifest data:
  3 candidates, temperature 0.7, repetition penalty 1.08.
