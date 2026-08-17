# Debugging and recovery

## HOOT state

Use `python -m holler_ml.hoot plan --config hoot.toml` before execution and
`python -m holler_ml.hoot verify --run <run-dir>` after a failure. A `blocked`
stage names a missing prerequisite; `stale` means a config/code/input/output
fingerprint no longer matches. Do not repair state by editing manifests. See
[`hoot.md`](hoot.md) for lock, resume, paid-boundary, and recovery behavior.

## Establish state first

```bash
git status --short
./target/release/holler status --project <project>
./target/release/holler resume --project <project>
```

Inspect these together:

- `pipeline_state.ron`
- `paragraph_index.ron`
- `paragraphs/*.ron`
- `story_map.ron`
- `logs/api_calls.jsonl`
- `blind_review.json`

Do not infer narrative order from paragraph filenames or UUIDs. Flatten `paragraph_index.ron` in scene order.

## Interrupted drafting

Drafting freezes each generated scene plan under `drafting_plans/` and checkpoints
each paragraph record in pipeline state immediately after the ledger write. At
startup, drafting reconciles indexed ledger paragraphs that are absent from
pipeline state before generating more prose. Resume therefore continues against
the same paragraph instructions rather than regenerating a different scene plan.

The chosen durability boundary is per record. Multi-record dialogue output is not
journaled as one transaction; an interruption can occur between dialogue records,
but every completed record is independently durable and reconciled on resume.

## Blind-review rejection

Malformed output, failed reviewer calls, missing `approved`, and insufficient approval rate are rejections. A rejected story remains at BlindReview and paragraphs are not promoted to `Final`.

Review `blind_review.json`, correct the underlying manuscript or backend problem, and rerun the stage. Do not manually mark chunks Final merely to bypass the gate.

## Revision failure

Candidate-generation or candidate-selection backend errors now stop revision and leave affected paragraphs pending. Check:

- backend routing and credentials;
- LoRA adapter IDs;
- `logs/api_calls.jsonl`;
- HTTP/CLI timeout messages;
- provider rate limits.

A missing LoRA mapping is distinct from a backend failure: only the former receives a no-op Revised transition.

## Timeout behavior

Core HTTP and CLI model calls now have bounded deadlines. Timeouts are failures and release harness capacity rather than holding semaphore permits forever. Synthesis and LoRA HTTP clients also use connection and request deadlines.

## Synthesis resume

Each register writes a JSONL file and a RON progress file. Invalid register names are rejected. A missing progress file starts a run; malformed progress stops with an error to avoid duplicate output.

## Python failures

Use Python 3.11+ and install development dependencies:

```bash
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q
```

Detection now fails if every configured detector fails for a paragraph. An empty report is no longer evidence that text passed validation.

## UI/API

```bash
curl -i http://127.0.0.1:8787/api/projects
curl -i -H 'Origin: http://localhost:5173' \
  -X OPTIONS http://127.0.0.1:8787/api/projects
```

Untrusted browser origins should receive 403. Projects must be one safe path component under `runs/` or `stories/`. The Node adapter still parses RON text; structured parsing should eventually move into Rust.
