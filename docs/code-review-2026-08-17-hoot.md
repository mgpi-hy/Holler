# HOOT Code Review — 2026-08-17

## Baseline

- Branch: `review/systematic-code-audit`
- HEAD at review start: `021846485b2a72e8a5bf09ab568d2b0c1b9e3272`
- Worktree at review start: 118 modified tracked files plus untracked review, test, and plan files
- Existing changes are user-owned and must not be reset or broadly restaged.
- `git diff --check`: pass

### Baseline verification

| Command | Result |
|---|---|
| `cargo test --workspace --all-targets` | Pass: all workspace tests passed. |
| `.venv/bin/python -m pytest -q` | Pass: 125 tests, one joblib physical-core warning. |
| `npm --prefix ui test -- --run` | Not available: `ui/package.json` has no `test` script. |

The missing UI test command is an infrastructure gap, not a test failure. UI lint/build remain required in final verification.

## Protected acquisition boundary

Acquisition is out of scope for this implementation. The current working-copy bytes, including pre-existing user modifications, are protected:

| Path | Mode | SHA-256 at review start |
|---|---:|---|
| `scripts/acquire_corpus.py` | `0755` | `11ca823c7806f78dcbe80e1baeca6719550ab6c3a6e9e094a1d6c96044a6e3ee` |
| `scripts/download_corpus.sh` | `0755` | `9819e3e2b8d0e8e98245a30ef57235253f0f3e9bef2bc7984e7e777e94ae3b29` |
| `scripts/ingest_corpus.sh` | `0755` | `a45c4742c39c50ddd27a661954f743c6a3e14453657498735deab11f88ac996b` |
| `scripts/epub_to_txt.py` | `0755` | `6e54b02575f0b80be15f5bb12cb4d4f2ccd2f58e95a567a0bc976f5e65d401d2` |
| `CORPUS_SELECTION.md` | `0755` | `90c27c40f1974d1541aa7e07ebbe9f4847caf1b9151ffae4b5fc614f60036faf` |
| `ACQUISITION_LIST.md` | `0755` | `874ba6a50d04604a5667217c299e79221036787623102dffa59ea3528de2968f` |

These fingerprints, not HEAD cleanliness, are the invariant because two protected scripts already contain user-owned modifications.

## Findings

| ID | Severity | Status | Finding | Evidence |
|---|---|---|---|---|
| HOOT-001 | Critical | Open | The advertised full pipeline is incomplete and has no runtime-bundle handoff. | `SPEC.md:96-152`; `scripts/run_pipeline.sh:42-254` |
| HOOT-002 | Critical | Open | Embedding blocks on a manual Colab exchange despite a local CLI and has no pinned model/input manifest. | `scripts/run_pipeline.sh:90-113`; `holler_ml/embedding/__main__.py:11-35`; `embedder.py:18-124` |
| HOOT-003 | Critical | Open | Synthetic inputs are prompted toward the target literary register rather than the current drafter distribution. | `SPEC.md:140-144`; `holler-synth/src/claude.rs:126-169,296-326` |
| HOOT-004 | Critical | Open | Training messages do not match runtime revision messages. | `holler-synth/src/jsonl.rs:21-60`; `holler-core/src/revision/routing.rs:22-47` |
| HOOT-005 | Critical | Open | Synthesis derives flanking context from sparse register membership order, not narrative order. | `holler-synth/src/pipeline.rs:150-184`; `holler_ml/clustering/engine.py:324-360` |
| HOOT-006 | Critical | Open | Synthesis can mark an example complete before writing it, causing silent permanent loss on crash. | `holler-synth/src/pipeline.rs:278-290`; `holler-synth/src/progress.rs:10-18` |
| HOOT-007 | Critical | Open | The primary path has no work-grouped validation/test split and corpus export loses the metadata required to create one. | `holler-corpus/src/store.rs:166-188`; `scripts/run_pipeline.sh:224-247` |
| HOOT-008 | High | Open | Mirror quality is gated only by an upper whitespace bag-of-words similarity threshold. | `holler-synth/src/pipeline.rs:15-57,239-254` |
| HOOT-009 | High | Open | Shell training defaults conflict with discovery and SPEC model/hyperparameter settings. | `scripts/run_pipeline.sh:28,236-244`; `holler_ml/clustering/labeler.py:55-61,126-136`; `SPEC.md:128,148` |
| HOOT-010 | High | Open | Paid training is non-idempotent and pipeline completion means only job submission. | `scripts/run_pipeline.sh:224-257`; `holler-lora/src/store.rs:81-83` |
| HOOT-011 | High | Open | Clustering, pacing, beats, and adapter artifacts do not share runtime-consumable contracts. | `holler_ml/pacing/clustering.py:338-342`; `holler-core/src/types/story.rs:111-135`; `src/main.rs:700-721` |
| HOOT-012 | High | Open | Claude CLI execution lacks a pinned structured, isolated, deadline-bound contract. | `holler-synth/src/claude.rs:328-404` |
| HOOT-013 | Medium | Open | SPEC and operator documentation disagree with actual crate names, models, dimensions, threading, and outputs. | `SPEC.md`; `README.md`; `docs/development.md` |
| HOOT-014 | Medium | Open | The UI package has no automated test script. | `ui/package.json` |

## Implementation record

Closing commits and verification evidence will be added as each phase lands. A finding remains open until its behavior is covered by a focused regression test and the full relevant suite passes.
