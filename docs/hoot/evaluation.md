# Held-out adapter evaluation

`holler-validate mirrors` compares the base model with each completed adapter
on untouched work-grouped test pairs. It writes a report only after strict
preflight and complete paired inference.

## Frozen boundary

Before the first provider request, validation verifies and freezes:

- global dataset manifest;
- each per-register sidecar and held-out JSONL;
- every target hash and revision message envelope;
- adapter registry, dataset binding, config metadata, base model, and completed
  lifecycle;
- optional train-derived register profiles.

The same bytes are rechecked before each paired adapter request, after all
inference, after optional detector execution, and before atomic publication.
A mutation aborts without an exportable report.

## Measures and gates

The report contains base and adapter aggregates for semantic preservation,
length fidelity, structure fidelity, and register-profile distance. Current
semantic evaluation is a deterministic lexical proxy named in
`metric_contract`; it is not presented as an embedding or human judgment.
Register gates enforce an absolute semantic floor and bounded regression in
semantic, length/structure, and style measures.

Blind A/B samples shuffle base and adapter output deterministically and expose
only a commitment to the hidden assignment. They are review material, not an
automatic preference claim.

Pangram/GPTZero execution is optional and diagnostic-only. Detector failure or
score cannot decide adapter acceptance.

## Live command

```bash
TOGETHER_API_KEY=... cargo run -p holler-validate -- mirrors \
  --run .hoot/runs/voice-v1 \
  --live \
  --sample-cap 20 \
  --timeout-seconds 120 \
  --max-tokens 512
```

`--live` is mandatory. Sample count, tokens, and timeout have hard caps. The
validator never creates or deploys an endpoint; `adapter_model_id` must already
be callable. Endpoint/deployment readiness remains an explicit operational
responsibility.

Runtime export accepts only `schema_version = 1`, contract
`mirror-validation-v1`, `terminal = true`, and `status = "passed"` with all
frozen hashes still matching.
