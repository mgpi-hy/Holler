# HOOT dataset and adapter data card

Copy this template into the run record before paid training.

## Identity

- Run ID:
- Date / operator:
- HOOT config SHA-256:
- Corpus manifest SHA-256:
- Split manifest SHA-256:
- Quality manifest SHA-256:
- Dataset manifest SHA-256:
- Adapter registry SHA-256:
- Validation report SHA-256:

## Purpose and limits

- Intended use:
- Out-of-scope uses:
- Base model and provider:
- Register IDs/descriptions:
- Known domain/language limits:

## Sources and rights

- Source inventory:
- Rights basis counts:
- Rights reviewer/date:
- Statutory-exception evidence (if explicitly enabled):
- Exclusions/withdrawals:
- Provider retention/usage terms reviewed:

## Splits and leakage controls

- Split seed/fractions:
- Work count by split:
- Duplicate-component count:
- Train/validation/test examples by register:
- Cross-split contamination result:
- Confirmation that all variants share their source split:

## Synthetic generation

- Backend/model/revision:
- Extraction prompt ID/SHA-256:
- Drafter prompt ID/SHA-256:
- Generator contract SHA-256:
- Variant cap:
- Request/token/cost totals:
- Failure/partial-run disposition:

## Quality and review

- Calibration ID/SHA-256 and labeled case count:
- Semantic/style/lexical/length thresholds:
- Accepted/rejected/needs-review counts:
- Rejection reasons:
- Retention and zero-accepted strata:
- Human-review sample method/rubric/reviewers:
- Known calibration limitations:

## Training

- Dataset/config idempotency keys:
- Train/validation file IDs:
- Model, rank, alpha, dropout, epochs, learning rate, seed:
- `train_on_inputs = false` confirmed:
- Job IDs and terminal statuses:
- Adapter model IDs / deployment readiness:
- Actual provider cost:

## Held-out evaluation

- Frozen test hashes:
- Samples per register:
- Base-versus-adapter metric deltas:
- Gate results:
- Blind A/B review result and reviewer:
- Detector diagnostics (non-gating):
- Known metric limitations:

## Release decision

- Runtime bundle SHA-256:
- Approved / rejected / conditional:
- Approver/date:
- Conditions and rollback procedure:
