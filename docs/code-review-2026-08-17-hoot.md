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
| HOOT-001 | Critical | Closed | The advertised full pipeline was incomplete and had no runtime-bundle handoff. | The versioned `holler_ml/hoot` DAG now covers analysis through validation and `holler-lora export-runtime`; manifests make every handoff explicit. |
| HOOT-002 | Critical | Closed | Embedding blocked on a manual Colab exchange and had no pinned model/input manifest. | The exact MiniLM snapshot is byte-locked in the repository through Git LFS, verified by the model store, and exercised offline; no mutable fallback remains. |
| HOOT-003 | Critical | Closed | Synthetic inputs were prompted toward the target literary register rather than the current drafter distribution. | Generation is now one-way neutral drafter input to original human target, with target identity and target-style instructions excluded from the generation prompt. |
| HOOT-004 | Critical | Closed | Training messages did not match runtime revision messages. | Rust and Python now share `revision-contract-v1`; the same fixture verifies exact system/user/assistant envelopes across languages. |
| HOOT-005 | Critical | Closed | Synthesis derived flanking context from sparse register membership order, not narrative order. | Extraction resolves context only through same-work narrative adjacency; model input intentionally contains only the focal synthetic paragraph. |
| HOOT-006 | Critical | Closed | Synthesis could mark an example complete before writing it. | Pair and attempt records are written atomically before durable completion manifests; fault-injection tests cover interruption and resume. |
| HOOT-007 | Critical | Closed | The primary path had no work-grouped validation/test split or durable split metadata. | Split manifests preserve work, author, and paragraph identity; clustering fits training rows only and assigns held-out rows without refitting. |
| HOOT-008 | High | Closed | Mirror quality used only an upper whitespace bag-of-words threshold. | The quality gate now combines byte-preserving provenance, calibrated local semantic similarity, contamination and duplicate checks, anomaly/retention reporting, and positive train-derived stylometric movement. |
| HOOT-009 | High | Closed | Shell training defaults conflicted with discovery and specification settings. | One strict config now pins Qwen 3.5 27B, rank 32, alpha 64, three epochs, learning rate `2e-4`, seed 42, and assistant-only loss. |
| HOOT-010 | High | Closed | Paid training was non-idempotent and pipeline completion meant only job submission. | Dataset/config identities key the registry, `--resume` skips exact completed/submitted work, submission is explicitly reported as `submitted`, and validation/runtime export require terminal verified artifacts. |
| HOOT-011 | High | Closed | Analysis and adapter artifacts did not share runtime-consumable contracts. | Clustering, pacing, beats, validation, and adapter manifests are verified and converted into five real runtime RON artifacts plus a manifest written last. |
| HOOT-012 | High | Closed | Claude CLI execution lacked a structured, isolated, deadline-bound contract. | Synthesis uses a versioned structured response contract, bounded attempts and timeouts, provider-free validation, and atomic attempt records. |
| HOOT-013 | Medium | Closed | Specification and operator documentation disagreed with actual implementation. | `SPEC.md`, root docs, the HOOT operator guide, and the generated HOOT wiki now describe the implemented commands, dimensions, models, contracts, and lifecycle states. |
| HOOT-014 | Medium | Deferred | The UI package has no automated test script. | `npm --prefix ui run build` passes, but `ui/package.json` still exposes no unit/integration test command. This is outside the HOOT pipeline revision. |

## Final verification

| Boundary | Result |
|---|---|
| Python | `.venv/bin/python -m pytest -q`: 290 passed, 1 opt-in test skipped, 5 expected small-fixture/platform warnings. |
| Rust | `cargo test --workspace --all-targets`: pass, including common/core/corpus/synth/LoRA/provider-contract/validation/runtime-export suites. |
| Rust static checks | `cargo fmt --all -- --check`, workspace `cargo check`, and workspace Clippy with warnings denied: pass. |
| Python static checks | Ruff, `compileall`, and `git diff --check`: pass. |
| Embedding boundary | Byte-lock verification and real `HF_HUB_OFFLINE=1` embedding smoke: pass with output shape `(2, 384)`. |
| Operator surface | `hoot doctor` passes; `hoot plan` resolves the full DAG and reports only the intentionally absent corpus input. |
| UI | TypeScript and Vite production build: pass. No UI test script exists. |
| CI/config/docs | Workflow YAML parses, shell entrypoints pass `bash -n`, and all local Markdown links resolve. |
| Acquisition boundary | All six protected paths retain their starting modes and SHA-256 values. |

The baseline checkpoint is commit `6673c05de470726e824f64026e3a413df6c34c9a`, pushed to `origin/review/systematic-code-audit`. The implementation recorded above is the current worktree state after that checkpoint.

## Residual limitations and deliberate boundaries

- Corpus acquisition and its rights claims were deliberately preserved for a separate review, per owner instruction.
- No paid Together training or live validation request was made. The provider boundary is covered with strict local mocks and preflight tests.
- Training submission is resumable but not a long-running daemon: operators poll jobs to terminal completion before starting live validation.
- The four-case semantic calibration fixture is a bootstrap operating point, not a statistically mature calibration dataset.
- Retention reports expose zero-retention strata but do not impose one corpus-independent rejection percentage.
- Validation's semantic comparison is a deterministic lexical proxy; it is reported alongside, not substituted for, blind preference and exact contract checks.
- A returned adapter model identifier must already be callable; deployment lifecycle management is intentionally outside validation/export.
- The embedded model is technically pinned and carries upstream Apache-2.0 metadata, but redistribution should still receive owner/legal review because the pinned upstream tree does not contain a standalone license file.
- Mermaid sources and internal links were checked locally; no Mermaid renderer is installed in this workspace, so rendered-diagram visual QA remains a documentation follow-up.
