# Systematic code review — 2026-08-07

> Historical review snapshot. For the completed HOOT-specific remediation and
> current verification evidence, see
> [HOOT Code Review — 2026-08-17](code-review-2026-08-17-hoot.md). Findings below
> that are outside HOOT remain independent follow-up work.

Baseline: `021846485b2a72e8a5bf09ab568d2b0c1b9e3272`

Review scope: all Rust crates, root CLI, Python package and scripts, React/Node UI, persistence and cross-language artifact contracts, build/test/lint gates, and tracked documentation.

## Repaired findings

| Severity | Finding | Resolution |
|---|---|---|
| High | Blind review treated malformed output as approval and completed rejected stories | Fail-closed parsing; failed calls count as rejection; rejected stories remain non-Final and block stage advance |
| High | Revision backend failure was converted to successful Revised state | Candidate and selection errors now stop the stage; only explicit no-LoRA results receive no-op revision |
| High | HTTP/CLI model calls could hang indefinitely | Added connection/request or subprocess deadlines and kill-on-drop behavior |
| High | Successful empty model responses could persist empty drafts | Anthropic, Together, and OpenAI-compatible adapters reject empty completions |
| High | Detector outages produced successful empty validation reports | Detection aborts when every configured detector fails for a paragraph |
| High | UI displayed paragraphs in random UUID order | UI orders records by `paragraph_index.ron` and places unindexed records last |
| High | UI version parser omitted structured Revised/Rollback variants | Source capture now accepts structured RON variants; long-term replacement with schema-aware parsing remains advised |
| High | Loopback UI allowed wildcard cross-origin reads/writes and unconstrained launches | Origin allowlist, path validation, input caps, bounded output, and client-error responses added |
| High | Training pipeline expected `register_map.json` but clustering writes `registers.json` | Pipeline now consumes `registers.json` |
| Medium | Logger write visibility was timing-dependent | Flush before releasing logger mutex; full core suite passed 20 repeated runs after repair |
| Medium | Corrupt synth progress silently restarted | Only NotFound starts fresh; malformed progress propagates |
| Medium | Register names could escape synthesis output directory | Safe filename validation and regression coverage |
| Medium | Beat frequency exceeded 100% for repeated beats in one work | Frequency counts distinct works; total occurrence count remains separate |
| Medium | One-work pacing corpus requested two KMeans clusters | One sample deterministically becomes cluster 0 |
| Medium | Clustering ignored `random_state` | UMAP now honors the requested seed |
| Medium | Calibration sweep repeatedly detected identical text and labeled first parameters optimal | Sweep now returns explicit not-implemented error |
| Medium | UI downgraded Rust `Critical` issues to minor | UI contract aligned to Critical/Major/Minor |
| Medium | Rapid UI selection could apply a stale project response | Prior project request is aborted on selection change |
| Medium | README confused PipelineConfig and BackendConfig and overstated defaults/resume | Corrected examples and limitations |
| Medium | npm audit reported four vulnerabilities | Lockfile updated; subsequent audit reported zero vulnerabilities |
| Low | Two LoRA scripts referenced `os` without importing it | Imports added; focused Ruff correctness gate passes |

## Open findings

### Accepted durability boundary: per-record drafting checkpoints

Scene plans are frozen before drafting, each saved paragraph is immediately
registered and checkpointed, and drafting reconciles ledger records missing from
pipeline state. The project intentionally uses per-record durability rather than
a prepared-unit journal for an entire dialogue batch.

### Explicit recovery and counters

`holler recover --project <path>` reconstructs typed pipeline state from the
ledger. Recovery counters are preserved, drafting failure increments are saved
before retry, and drafting attempt keys are stable across restarts.

### Medium: `holler new` can combine fresh state with stale project artifacts

Initialization does not reject or clean an already populated project. Add refusal by default and an explicit, carefully scoped force/reset mode.

### Architecture: no cross-process project lock

In-process mutexes do not protect two Holler processes. Atomic writers share predictable temporary names. Add a per-project lock and unique same-directory temporary files.

### Architecture: UI still parses RON with regular expressions

The immediate structured-version incompatibility was repaired, but regex remains brittle. Preferred direction: Rust-generated JSON endpoints or a schema-aware parser shared with Rust tests.

### Medium: `lora_select_assemble.py --limit` can assemble a truncated story

Limited evaluation should not overwrite the complete `story.txt`. Preserve originals for unprocessed IDs, skip assembly, or require an explicit partial-output path.

### Quality: broad Python lint debt

A broad Ruff run found approximately 200 findings, mostly import, executable-bit, broad-exception, and style issues. The focused correctness selection passes. Establish policy before mass cleanup.

## Verification evidence

At points during the repair:

- `cargo test -p holler-core --lib`: 304 passed after fail-closed review/revision/JSON changes.
- `cargo test -p holler-synth`: 13 passed.
- `.venv/bin/python -m pytest -q`: 123 passed.
- Python compileall: passed.
- focused Ruff correctness gate: passed.
- UI Vite build passed before the latest contract edits; rerun required after final diff.
- npm audit after lockfile update: zero vulnerabilities.

Final workspace validation must be rerun after all changes. Do not interpret this document as a final green report until the final verification section is updated.
