# Synthetic mirrored training data

## Invariant

Every supervised row teaches this direction only:

```text
system: runtime revision contract for the discovered register
user: synthetic drafter-like focal paragraph
assistant: original human focal paragraph
```

Input tokens are masked during SFT (`training_method.method = "sft"` and
`train_on_inputs = false`). Only the human assistant target contributes loss.
The reverse direction is not assembled into the adapter.

## Leakage boundary

`holler_ml.training split` groups complete works and connects works that share
exact or near-duplicate passages. Each connected component receives one
deterministic train, validation, or test assignment. The split happens before
scaler, UMAP, HDBSCAN, centroid, profile, or threshold fitting.

Training rows discover registers. Held-out rows pass through train-fitted
transforms and are assigned to nearest train centroids. A source paragraph,
work, duplicate component, target hash, and all synthetic variants must remain
in one split.

## Quality gates

`python -m holler_ml.training validate` records every metric and reason. The
production HOOT command enables:

- Unicode, control-character, fence, preamble, refusal, and instruction checks;
- word-count and calibrated input/target length-ratio bounds;
- dialogue, numeral, entity, point-of-view, tense, and negation preservation;
- a pinned local MiniLM semantic-equivalence floor;
- a calibrated lexical-copy ceiling;
- a positive reduction in normalized distance to the train-derived register
  profile (`stylometric_delta > 0`);
- front matter, heading, bibliography, OCR, link, and repeated-line filters;
- exact and near input/target duplicate checks;
- cross-split five-gram contamination failure;
- retention reporting by register, work, author, length decile, and rare
  dialogue/numeral/negation strata.

The semantic operating point is tied to the exact model-lock digest and a
human-labeled fixture. It is a bootstrap calibration, not evidence that four
cases characterize every corpus. Expand and version the fixture before tuning
thresholds; changing a threshold without a matching calibration record fails.

Zero-retention strata are surfaced rather than hidden. There is no universal
retention cutoff because a meaningful limit depends on corpus and register
size; the run's data card must record the review decision.

## Human review

`review-sample` selects a deterministic stratified sample spanning registers,
works, random accepted rows, and worst-scoring rows. Review CSV rows are keyed
by `pair_id`. Imported reviews preserve reviewer, timestamp, rubric version,
decision, issue codes, and notes.

Example direct workflow:

```bash
python -m holler_ml.training validate \
  --run .hoot/runs/voice-v1 \
  --register-profiles .hoot/runs/voice-v1/artifacts/clustering/register_profiles.json \
  --strict
python -m holler_ml.training review-sample \
  --run .hoot/runs/voice-v1 --output review.csv
python -m holler_ml.training apply-review \
  --run .hoot/runs/voice-v1 --input review.csv
python -m holler_ml.training assemble \
  --run .hoot/runs/voice-v1 --strict
```

## Deterministic assembly

Assembly re-verifies the quality/review manifest chain, rights policy, split
integrity, calibration identity, positive style delta, duplicates, and
cross-split contamination before its first output write. Rows sort by
`pair_id`; repeated assembly is byte-identical.

Each register receives `train.jsonl`, `validation.jsonl`, `test.jsonl`, and a
provenance-rich `manifest.json`. Provider JSONL contains only `messages`.
Provenance stays in the sidecar/global manifests so it cannot accidentally
become model input.
