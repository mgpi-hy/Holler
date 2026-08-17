# HOOT Code Review, Automation, and Synthetic Mirrored Data Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** Turn HOOT from a partially manual six-stage script into a reproducible, resumable, documented corpus-to-runtime pipeline, with a locally available pinned embedding model and a defensible synthetic mirrored-data workflow whose training examples match HOLLER inference.

**Architecture:** Add one Python orchestration layer (`holler_ml.hoot`) over the existing Rust and Python tools. Every stage is described by a versioned TOML configuration and a content-addressed manifest; local, deterministic work runs by default, while synthesis, paid training, deployment, and external validation require explicit flags. Preserve canonical corpus and mirror records separately from provider JSONL. Use a shared Rust revision contract for training/runtime message parity, work-grouped splits created before fitting, atomic per-pair storage, deterministic assembly, and a final runtime-bundle export.

**Tech Stack:** Rust 2024 workspace (`clap`, `serde`, `tokio`, `reqwest`, `ron`), Python 3.11+ (`tomllib`, NumPy, sentence-transformers, scikit-learn/UMAP/HDBSCAN, JSON Schema), TOML/JSON/JSONL/RON artifacts, Claude CLI/API for capped synthesis, Together AI fine-tuning API, Git LFS for the one large embedding weight, Cargo/pytest/Ruff/Clippy for verification.

---

## Scope, sequencing, and protected files

This plan is based on the current dirty worktree on branch `review/systematic-code-audit` at baseline commit `0218464`. The existing 118 modified files and untracked review/test files are user-owned. Implementation must stage only named files, must never reset or overwrite unrelated changes, and must re-run the existing systematic audit before claiming completion.

The requested order is binding:

1. Stabilize HOOT orchestration and make the embedding model reproducibly local.
2. Make synthetic mirrored training data the next focus.
3. Repair provider training, validation, runtime-bundle handoff, and documentation.

Acquisition is explicitly out of scope for this instance. Preserve these files exactly, including their modes and contents:

- `scripts/acquire_corpus.py`
- `scripts/download_corpus.sh`
- `scripts/ingest_corpus.sh`
- `scripts/epub_to_txt.py`
- `CORPUS_SELECTION.md`
- `ACQUISITION_LIST.md`

Do not retire, quarantine, rename, reformat, or document revisions to those paths. Provenance and rights policy will be enforced only after ingestion, at corpus export and dataset assembly boundaries. A later dedicated instance will review acquisition.

“Preserve” means preserve the current working-copy bytes, including the user's pre-existing modifications to `scripts/acquire_corpus.py` and `scripts/epub_to_txt.py`; it does not mean restore the HEAD versions. Before implementation, record and later re-check these mode/content fingerprints:

| Path | Mode | SHA-256 on 2026-08-17 |
|---|---:|---|
| `scripts/acquire_corpus.py` | `0755` | `11ca823c7806f78dcbe80e1baeca6719550ab6c3a6e9e094a1d6c96044a6e3ee` |
| `scripts/download_corpus.sh` | `0755` | `9819e3e2b8d0e8e98245a30ef57235253f0f3e9bef2bc7984e7e777e94ae3b29` |
| `scripts/ingest_corpus.sh` | `0755` | `a45c4742c39c50ddd27a661954f743c6a3e14453657498735deab11f88ac996b` |
| `scripts/epub_to_txt.py` | `0755` | `6e54b02575f0b80be15f5bb12cb4d4f2ccd2f58e95a567a0bc976f5e65d401d2` |
| `CORPUS_SELECTION.md` | `0755` | `90c27c40f1974d1541aa7e07ebbe9f4847caf1b9151ffae4b5fc614f60036faf` |
| `ACQUISITION_LIST.md` | `0755` | `874ba6a50d04604a5667217c299e79221036787623102dffa59ea3528de2968f` |

For this plan, “synthetic mirrored data” means a one-way pair:

```text
synthetic current-drafter-like input  ->  original human-authored target
```

Never add the reverse direction to the same adapter. Multiple synthetic inputs may share one human target, but all variants stay in the source work's split and are capped so a paragraph with more variants does not dominate the dataset.

## Review findings that this plan must close

| Priority | Finding | Repository evidence | Required closure |
|---|---|---|---|
| P0 | The advertised full pipeline is incomplete. | `SPEC.md:96-152` defines nine stages; `scripts/run_pipeline.sh:42-254` has six and omits ingestion, pacing, beat-template materialization, validation, and runtime export. | A tested stage DAG plus runtime-bundle stage. |
| P0 | Embedding is unnecessarily manual and unpinned. | `scripts/run_pipeline.sh:90-113` blocks on Colab although `holler_ml/embedding/__main__.py:11-35` exists; `embedder.py:18-124` records no model/input manifest. | Local/offline model store, exact revision, hash verification, automated stage. |
| P0 | Synthetic source generation points toward the target style. | `SPEC.md:140-144` requires drafter-to-original; `holler-synth/src/claude.rs:126-169,296-326` requests ambitious target-like prose and can inject target register profiles. | Two-stage content extraction and neutral/current-drafter rendering with no target-register leakage. |
| P0 | Training and runtime request shapes differ. | `holler-synth/src/jsonl.rs:21-60` has no system prompt and concatenates flanks; `holler-core/src/revision/routing.rs:22-47` uses a system prompt and focal text only. | One shared revision contract; focal-only v1 training rows. |
| P0 | Context is not narrative context. | `holler-synth/src/pipeline.rs:150-184` treats adjacent sparse register members as neighboring paragraphs. | Provenance-rich export and same-work neighbor lookup; context used only during mirror generation in v1. |
| P0 | Resume can silently lose examples. | `holler-synth/src/pipeline.rs:278-290` marks completion before appending JSONL; progress has no corpus/model/prompt/config fingerprint. | Atomic canonical pair files as source of truth; derived progress and JSONL. |
| P0 | There is no defensible split. | Corpus export loses work/author/source metadata (`holler-corpus/src/store.rs:166-188`); primary training path has no validation/test split. | Work-grouped split before fitting, duplicate-component isolation, frozen test set. |
| P1 | Quality filtering is lexical only. | `holler-synth/src/pipeline.rs:15-57,239-254` uses whitespace bag-of-words cosine and only an upper threshold. | Structural, semantic, preservation, style-delta, dedupe, contamination, and human-review gates. |
| P1 | Training configuration conflicts with discovery and SPEC. | Shell uses Qwen 3.5 9B/rank 16/alpha 32/`2e-5`; discovery and SPEC use 27B/rank 32/alpha 64/`2e-4`. | One authoritative config; drift is an error unless explicitly forced. |
| P1 | Paid training is not idempotent and “complete” means submitted. | `scripts/run_pipeline.sh:224-257`; `holler-lora/src/store.rs:81-83`. | Dataset/config idempotency key, explicit `--submit`, full terminal state, cost boundary. |
| P1 | Analysis artifacts do not bridge to runtime. | Pacing JSON differs from `PacingProfile`; clustering does not export profiles; adapter registry never becomes project `registers.ron`. | Schema converters and validated runtime bundle. |
| P1 | Claude CLI execution is under-specified. | `holler-synth/src/claude.rs:328-404` uses text output, mutable aliases, repository context, broad retries, and no subprocess deadline. | Structured output, pinned model, isolated cwd, disabled tools, timeout, classified retries, usage capture. |
| P2 | SPEC and docs have drifted from implementation. | Crate names, model size, clustering dimensions, UMAP threading, beat model, and supported formats disagree across `SPEC.md`, README, and code. | Evidence-backed documentation rewrite and explicit decision log. |

## Research decisions

1. **Embedding model.** Pin `sentence-transformers/all-MiniLM-L6-v2` at commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its `model.safetensors` is 90,868,376 bytes with SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`; the model is 384-dimensional and truncates after 256 word pieces. The [pinned model tree](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/README.md), and [SentenceTransformers constructor](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html) support the model, exact revision, local paths, and local-only loading.
2. **Distribution.** Put the configs, model card, notices, license texts, and lock manifest in normal Git; put only `model.safetensors` in Git LFS. Ordinary Git is inappropriate for a 90.9 MB binary even though it remains below GitHub's hard 100 MB file limit. GitHub documents the [large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) and [LFS pointer/quota behavior](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage). Keep a pinned, hash-verified Hugging Face fetch command as recovery when an LFS object is absent.
3. **License handling.** The upstream metadata declares Apache-2.0, but the pinned tree lacks a license file. Vendor the canonical Apache-2.0 text, preserve the upstream card, attribute the MIT-licensed base model, and record the absence in `THIRD_PARTY_NOTICES.md`. Do not claim legal approval; require owner review before publishing redistributed weights.
4. **Claude automation.** Use exact model IDs, JSON output, one turn, no session persistence, no tools/MCP/slash commands, an isolated working directory, and a deadline. Anthropic's current [CLI reference](https://code.claude.com/docs/en/cli-usage), [headless guidance](https://code.claude.com/docs/en/headless), and [model-ID guidance](https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions) support those controls. `--bare` requires API-key authentication; a subscription-authenticated path must use safe mode instead.
5. **Fine-tuning contract.** Together's current docs support conversational `messages`, assistant-only loss via `train_on_inputs=false`, a separate validation file, evaluation loops, random seeds, LoRA rank up to 64, and Qwen 3.5 27B. Use the [data-preparation guide](https://docs.together.ai/docs/fine-tuning/data-preparation), [SFT guide](https://docs.together.ai/docs/fine-tuning/supervised), [CLI contract](https://docs.together.ai/reference/cli/finetune), and [supported-model list](https://docs.together.ai/docs/fine-tuning/supported-models) as implementation fixtures; verify the API schema again immediately before changing provider request structs.
6. **Synthetic-data caution.** Research on recursive synthetic training is not directly equivalent to HOOT's paired style transfer. One study reports tail loss under recursive generated-data training ([Shumailov et al.](https://www.nature.com/articles/s41586-024-07566-y)); a countervailing analysis finds that accumulating real with synthetic data can avoid collapse in studied settings ([Gerstgrasser et al.](https://arxiv.org/abs/2404.01413)). The appropriate inference is conservative: human prose remains the only supervised target, generated text never becomes a future target, provenance is retained, and diversity/tail retention are measured rather than assumed.

## Phase A — Orchestration and local embedding model

### Task 1: Re-baseline the dirty audit worktree

**Files:**

- Create: `docs/code-review-2026-08-17-hoot.md`
- Read only: every currently modified/untracked path

**Steps:**

1. Capture `git status --short`, `git diff --stat`, `git diff --check`, branch, and HEAD in the review document.
2. Run the unchanged baseline suites below. Record pass/fail/skip and the first actionable error; do not “fix while baselining.”
3. Record the P0/P1/P2 findings table above with exact file/line references and mark each as `open`.
4. Record the protected acquisition paths' working-copy hashes/modes and confirm they match the protected fingerprint table before continuing. Do not use `git diff` cleanliness as the invariant because two protected files already contain user-owned modifications.

**Verification:**

```bash
git diff --check
cargo test --workspace --all-targets
.venv/bin/python -m pytest -q
npm --prefix ui test -- --run
```

Expected: `git diff --check` is clean. Test status is recorded honestly; a failing baseline does not authorize discarding current changes.

**Commit:**

```bash
git add docs/code-review-2026-08-17-hoot.md
git commit -m "docs(hoot): record review baseline"
```

### Task 2: Define the versioned HOOT configuration and stage DAG

**Files:**

- Create: `hoot.example.toml`
- Create: `holler_ml/hoot/__init__.py`
- Create: `holler_ml/hoot/config.py`
- Create: `holler_ml/hoot/stages.py`
- Create: `holler_ml/hoot/test_config.py`
- Modify: `pyproject.toml`

**Contract:**

```python
class Stage(str, Enum):
    CORPUS_EXPORT = "corpus-export"
    STYLOMETRY = "stylometry"
    EMBEDDING = "embedding"
    SPLIT = "split"
    CLUSTERING = "clustering"
    PACING = "pacing"
    BEATS = "beats"
    MIRROR_PREPARE = "mirror-prepare"
    MIRROR_GENERATE = "mirror-generate"
    MIRROR_VALIDATE = "mirror-validate"
    MIRROR_ASSEMBLE = "mirror-assemble"
    LORA_TRAIN = "lora-train"
    VALIDATE = "validate"
    RUNTIME_BUNDLE = "runtime-bundle"
```

`HootConfig.load()` must reject unknown keys, relative paths that escape the repository/workspace, mutable production model aliases, conflicting register/training parameters, and cost-incurring defaults. `external.submit_training`, `external.deploy`, and `external.paid_validation` default to `false`.

**TDD steps:**

1. Write tests for the default stage order, invalid stage names, unknown keys, protected path mutation, and `submit_training = false`.
2. Run `pytest holler_ml/hoot/test_config.py`; expect failures.
3. Implement typed dataclasses and TOML parsing with `tomllib`.
4. Add the console script:

```toml
[project.scripts]
hoot = "holler_ml.hoot.__main__:main"
```

5. Re-run the focused tests; expect pass.

**Commit:** `git commit -m "feat(hoot): define pipeline configuration and stages"`

### Task 3: Add content-addressed stage manifests and safe resume

**Files:**

- Create: `holler_ml/hoot/manifest.py`
- Create: `holler_ml/hoot/runner.py`
- Create: `holler_ml/hoot/test_manifest.py`
- Create: `holler_ml/hoot/test_runner.py`
- Create: `tests/fixtures/hoot/hoot-test.toml`

**Core rule:**

```python
def reusable(stage: StageRecord, inputs: dict[str, str], config_digest: str) -> bool:
    return (
        stage.status == "complete"
        and stage.config_sha256 == config_digest
        and stage.inputs == inputs
        and all(sha256_file(p) == digest for p, digest in stage.outputs.items())
    )
```

Write manifests atomically via a temporary sibling file, `fsync`, then `os.replace`. A stage may be skipped only when every input, output, code/config fingerprint, and schema version matches. A stale output must be reported, never silently reused. Use a per-run lock and refuse a second writer.

**TDD cases:** changed corpus, changed model lock, missing `ids.json`, changed prompt, corrupt output, killed write, concurrent runner, invalid `--from`/`--only`, and a dry run that produces no mutations.

**Verification:**

```bash
.venv/bin/python -m pytest -q holler_ml/hoot/test_manifest.py holler_ml/hoot/test_runner.py
```

Expected: all tests pass; two runs over unchanged fixtures produce identical plans and no stage execution on the second run.

**Commit:** `git commit -m "feat(hoot): add verified resumable stage runner"`

### Task 4: Expose one noninteractive HOOT command

**Files:**

- Create: `holler_ml/hoot/__main__.py`
- Create: `holler_ml/hoot/test_cli.py`
- Modify: `scripts/run_pipeline.sh`

**CLI:**

```text
hoot doctor --config hoot.toml
hoot plan --config hoot.toml [--from STAGE|--only STAGE]
hoot run --config hoot.toml [--through STAGE] [--force-stage STAGE]
hoot status --run RUN_DIR
hoot verify --run RUN_DIR
hoot train --run RUN_DIR --submit
```

`doctor`, `plan`, `status`, and `verify` never call paid services. `run` stops before `lora-train` unless the config and command both opt in. `scripts/run_pipeline.sh` becomes a thin compatibility wrapper that executes `python -m holler_ml.hoot`; remove the Colab `read` loop and shell-side stage logic.

**TDD cases:** bad stage names exit 2, missing prerequisites name the exact artifact, no JSONL is fatal before training, `--submit` is mandatory, and `--only train` does not require unrelated upstream source files when a verified dataset manifest is supplied.

**Commit:** `git commit -m "feat(hoot): add unified noninteractive CLI"`

### Task 5: Lock and verify the embedding model asset

**Files:**

- Create: `models/embedding/manifest.toml`
- Create: `holler_ml/embedding/model_store.py`
- Create: `holler_ml/embedding/test_model_store.py`
- Create: `LICENSES/Apache-2.0.txt`
- Create: `LICENSES/MIT.txt`
- Create: `THIRD_PARTY_NOTICES.md`

**Lock header:**

```toml
schema_version = 1
model_id = "sentence-transformers/all-MiniLM-L6-v2"
revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
dimension = 384
max_wordpieces = 256
backend = "torch"
normalized = false

[[files]]
path = "model.safetensors"
size = 90868376
sha256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
```

Add lock rows for `1_Pooling/config.json`, `config.json`, `config_sentence_transformers.json`, `modules.json`, `sentence_bert_config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, and `README.upstream.md` using hashes computed from the same pinned commit.

`model_store.py` implements `verify`, `resolve`, and `fetch`. `fetch` uses an allowlist and exact revision, downloads into a temporary directory, verifies every byte, and atomically installs. It never falls back to `main`; network access requires `--allow-download`.

**TDD cases:** exact local snapshot, missing file, extra file, hash mismatch, offline cache miss, attempted mutable revision, interrupted fetch, and explicit-path precedence.

**Commit:** `git commit -m "feat(embedding): add pinned model lock and verifier"`

### Task 6: Include the minimal model in the repository via Git LFS

**Files:**

- Create: `.gitattributes`
- Create: `models/embedding/all-MiniLM-L6-v2/1_Pooling/config.json`
- Create: `models/embedding/all-MiniLM-L6-v2/config.json`
- Create: `models/embedding/all-MiniLM-L6-v2/config_sentence_transformers.json`
- Create: `models/embedding/all-MiniLM-L6-v2/model.safetensors` (Git LFS only)
- Create: `models/embedding/all-MiniLM-L6-v2/modules.json`
- Create: `models/embedding/all-MiniLM-L6-v2/sentence_bert_config.json`
- Create: `models/embedding/all-MiniLM-L6-v2/special_tokens_map.json`
- Create: `models/embedding/all-MiniLM-L6-v2/tokenizer.json`
- Create: `models/embedding/all-MiniLM-L6-v2/tokenizer_config.json`
- Create: `models/embedding/all-MiniLM-L6-v2/vocab.txt`
- Create: `models/embedding/all-MiniLM-L6-v2/README.upstream.md`
- Create: `models/embedding/all-MiniLM-L6-v2/LICENSE.apache-2.0`

**Steps:**

1. Confirm `git lfs version` and repository LFS quota/ownership before downloading.
2. Add exactly this attribute; do not LFS-track all model configs:

```gitattributes
models/embedding/all-MiniLM-L6-v2/model.safetensors filter=lfs diff=lfs merge=lfs -text
```

3. Populate only the allowlisted files from the pinned revision; do not include PyTorch `.bin`, TensorFlow, ONNX, OpenVINO, or Rust duplicates.
4. Run `python -m holler_ml.embedding.model_store verify`.
5. Confirm `git lfs ls-files` lists exactly `model.safetensors`, and `git show :models/embedding/all-MiniLM-L6-v2/model.safetensors` is an LFS pointer rather than 90 MB of binary history.
6. Before pushing the LFS object publicly, have the repository owner review `THIRD_PARTY_NOTICES.md` and the upstream-license caveat. If that approval is withheld, do not commit the weight; keep Task 5's pinned fetch path and record the exception in the review document.

**Commit:** `git commit -m "build(embedding): vendor pinned MiniLM snapshot with LFS"`

### Task 7: Make embedding local, offline-capable, and self-describing

**Files:**

- Modify: `holler_ml/embedding/embedder.py`
- Modify: `holler_ml/embedding/__main__.py`
- Modify: `holler_ml/embedding/test_embedder.py`
- Modify: `scripts/stylometric_derivation.py`
- Modify: `notebooks/holler_embed_corpus.ipynb`

**Rules:**

- Default to the verified repository-local snapshot with `local_files_only=True`.
- Permit a remote fetch only through `model_store.fetch --allow-download`.
- Remove the silent 384-dimensional fallback; inspect `get_sentence_embedding_dimension()` and compare it with the lock.
- Default `trust_remote_code=False`; any alternate model requiring remote code needs a separate explicit unsafe flag and is prohibited in CI.
- Add `--model-path`, `--device`, `--offline`, `--normalize`, `--batch-size`, and `--force`.
- Write `embeddings.npy`, `ids.json`, and `manifest.json` together. The manifest records ordered corpus hash, model/revision/file hashes, dtype, dimension, normalization, device, package versions, truncation count, and output hashes.
- The notebook calls the package CLI/API and verifies the same lock; it is optional acceleration, not a separate implementation.

**TDD cases:** local-only constructor arguments, dimension mismatch, deterministic ID ordering, stale corpus invalidation, all-finite `(2, 384)` opt-in smoke, and a paragraph over 256 word pieces incrementing the truncation metric.

**Verification:**

```bash
.venv/bin/python -m pytest -q holler_ml/embedding
HF_HUB_OFFLINE=1 .venv/bin/python -m holler_ml.embedding \
  tests/fixtures/hoot/corpus-export.json \
  /tmp/hoot-embedding-smoke --offline
```

Expected: three verified artifacts are produced without network access.

**Commit:** `git commit -m "feat(embedding): automate verified offline embedding"`

### Task 8: Complete analysis-stage artifact contracts

**Files:**

- Modify: `holler_ml/clustering/engine.py`
- Modify: `holler_ml/clustering/labeler.py`
- Modify: `holler_ml/clustering/test_clustering.py`
- Modify: `holler_ml/pacing/profiler.py`
- Modify: `holler_ml/pacing/clustering.py`
- Modify: `holler_ml/pacing/__main__.py`
- Modify: `holler_ml/pacing/test_pacing.py`
- Modify: `holler_ml/beats/extractor.py`
- Modify: `holler_ml/beats/templates.py`
- Modify: `holler_ml/beats/__main__.py`
- Modify: `holler_ml/beats/test_beats.py`

Make the main clustering path always emit `registers.json`, `register_profiles.ron`, fit-state metadata, and a manifest. Add a converter that emits the exact Rust `PacingProfile` shape. Make beat extraction fail closed on unacknowledged work failures and make beat-template materialization a distinct required stage. Record chosen PCA/UMAP dimensions, seeds, thread count, and model defaults rather than relying on prose in `SPEC.md`.

**TDD cases:** Python artifacts parse with Rust types, one failed beat extraction blocks the summary, missing register profiles block runtime export, and two seeded fixture runs are structurally equivalent.

**Commit:** `git commit -m "fix(hoot): align analysis artifacts with runtime types"`

## Phase B — Synthetic mirrored training data

### Task 9: Export provenance-complete corpus records without touching acquisition

**Files:**

- Modify: `holler-common/src/types/corpus.rs`
- Modify: `holler-corpus/src/main.rs`
- Modify: `holler-corpus/src/store.rs`
- Modify: `holler-corpus/src/ingest/mod.rs`
- Modify: `holler-corpus/src/ingest/directory.rs`
- Create: `tests/fixtures/hoot/corpus-export-v1.json`
- Modify: corpus tests in `holler-corpus/src/`

Add a versioned manifest export while retaining the legacy `[{id,text}]` export for compatibility:

```rust
pub struct CorpusExportRow {
    pub schema_version: u32,
    pub paragraph_id: CorpusParagraphId,
    pub text: String,
    pub text_sha256: String,
    pub author: String,
    pub work: String,
    pub work_id: String,
    pub index: usize,
    pub preceding_id: Option<CorpusParagraphId>,
    pub following_id: Option<CorpusParagraphId>,
    pub source: CorpusSource,
    pub rights: RightsMetadata,
}
```

Use author + work + source identity in stable IDs, detect collisions before writes, call content deduplication during ingest, sort directory traversal, and make entry/paragraph/index writes atomic. Normalize the existing free-form license into `RightsBasis::{PublicDomain,Licensed,UserOwned,StatutoryException,Unknown}` only through explicit config mapping; never infer a grant from a label. Do not edit any protected acquisition file.

**TDD cases:** same-title works by different authors cannot collide, re-ingest is idempotent, duplicate text is reported, neighbors never cross work boundaries, export retains source/license/hash, and unknown rights remain unknown.

**Commit:** `git commit -m "feat(corpus): export durable provenance-rich records"`

### Task 10: Split by work before any learned fitting

**Files:**

- Create: `holler_ml/training/__init__.py`
- Create: `holler_ml/training/split.py`
- Create: `holler_ml/training/test_split.py`
- Create: `holler_ml/clustering/assignment.py`
- Modify: `holler_ml/clustering/engine.py`
- Modify: `holler_ml/hoot/stages.py`

Create `split-manifest.jsonl` before scaler, UMAP, HDBSCAN, register-profile, prompt-threshold, or adapter fitting. Group by complete work, then union work groups connected by exact or near-duplicate passages. Use a stable keyed hash of `(split_seed, component_id)` to assign train/validation/test. Keep all paragraphs, true neighbors, and future mirror variants in that source group. Fit clusters on training only; assign held-out paragraphs to training-derived register centroids with the transform parameters recorded in the manifest.

```python
bucket = int.from_bytes(
    hashlib.sha256(f"{seed}:{component_id}".encode()).digest()[:8], "big"
) % 10_000
split = "train" if bucket < 8_000 else "validation" if bucket < 9_000 else "test"
```

**TDD cases:** stable split assignment, duplicate components cannot cross splits, every work appears in one split, every variant inherits its source split, no held-out row reaches any `fit` call, and each retained register has configured minimum coverage or the run fails with a coverage report.

**Commit:** `git commit -m "feat(training): add leakage-resistant grouped splits"`

### Task 11: Share the revision envelope between training and runtime

**Files:**

- Create: `holler-common/src/revision_contract.rs`
- Modify: `holler-common/src/lib.rs`
- Modify: `holler-core/src/prompts/revision.rs`
- Modify: `holler-core/src/revision/routing.rs`
- Modify: `holler-synth/src/jsonl.rs`
- Create: `holler-synth/tests/mirror_contract.rs`

Define one versioned builder:

```rust
pub const REVISION_CONTRACT_VERSION: &str = "revision-v1";

pub fn revision_messages(
    register: &str,
    description: &str,
    input: &str,
    runtime_constraints: Option<&str>,
) -> Vec<TrainingMessage>;
```

The fixed base system prompt and focal user message are common. Runtime may append a clearly delimited per-story constraint section through `runtime_constraints`; training passes `None`. Tests assert exact equality for the no-scaffold runtime path and exact base-prefix/user-message parity for scaffolded runtime. V1 provider rows contain `system`, focal `user`, and human `assistant`; no unlabeled flanks.

**Red/green test:** First encode the current mismatch as a failing test. Then move the shared text/roles into `holler-common` and make both call sites pass.

**Commit:** `git commit -m "fix(training): share revision message contract"`

### Task 12: Make canonical mirror records the source of truth

**Files:**

- Modify: `holler-common/src/types/training.rs`
- Modify: `holler-common/src/types/mod.rs`
- Create: `schemas/hoot/mirror-record-v1.schema.json`
- Create: `holler-synth/src/config.rs`
- Create: `holler-synth/src/manifest.rs`
- Create: `holler-synth/src/pair_store.rs`
- Modify: `holler-synth/src/lib.rs`
- Modify: `holler-synth/src/main.rs`
- Replace authority of: `holler-synth/src/progress.rs`

**Canonical schema:**

```rust
pub struct MirrorRecord {
    pub schema_version: u32,
    pub pair_id: String,
    pub source: SourceRef,
    pub register: RegisterRef,
    pub split: DatasetSplit,
    pub variant: u16,
    pub content_mirror: ContentMirror,
    pub input_text: String,
    pub input_sha256: String,
    pub target_text: String,
    pub target_sha256: String,
    pub generation: GenerationProvenance,
    pub quality: PairQuality,
    pub disposition: PairDisposition,
    pub reviews: Vec<HumanReview>,
}
```

`pair_id = sha256(target_sha256 + register_id + generator_contract_sha256 + variant + schema_version)`. Write `runs/<run-id>/pairs/<pair-id>.json` atomically. Preserve attempts separately under `attempts/<pair-id>/<attempt>.json`. Derive status from records; never maintain an independent completed-ID truth. A changed corpus/register/prompt/model/config digest refuses resume into the existing run.

**TDD cases:** crash before rename, crash after rename, duplicate concurrent completion, missing corpus ID, config drift, prompt drift, deterministic pair ID, and a resumed run containing exactly one accepted record.

**Commit:** `git commit -m "feat(synth): add atomic provenance-rich mirror store"`

### Task 13: Correct and harden synthetic mirror generation

**Files:**

- Create: `holler-synth/src/content_mirror.rs`
- Create: `holler-synth/src/prompts.rs`
- Create: `holler-synth/prompts/content_mirror_v1.txt`
- Create: `holler-synth/prompts/drafter_render_v1.txt`
- Modify: `holler-synth/src/claude.rs`
- Modify: `holler-synth/src/pipeline.rs`
- Modify: `holler-synth/src/main.rs`
- Create: `holler-synth/tests/claude_backend.rs`

Replace the target-style rewrite with two explicit operations:

1. `extract_content(original, true_neighbors) -> ContentMirror` containing facts, actions, POV, tense, entities, exact dialogue, numerals, sensory details, and approximate length.
2. `render_drafter(content_mirror, drafter_contract) -> input_text` without author, title, register name, target profile, or original phrasing.

True neighbors may help extraction but are not copied into training input. Default to one variant; additional variants are an explicit bounded config. Keep the old one-pass path only behind `--compat-one-pass` for capped comparison and never mix it into a production run manifest.

For CLI mode, build an isolated invocation from a neutral temporary cwd. Use structured JSON, exact model/config, one turn, no session persistence, disabled tools/MCP/slash commands, timeout, process-group cleanup, and classified transient retries. Read secrets from environment, never `--api-key` argv. Persist Claude CLI version, resolved model, request ID, token usage, cost, prompt hashes, attempt, response hash, and error class.

**TDD cases:** fake backend proves no register/author/title leakage, JSON schema parsing, refusal/preamble detection, timeout kill, auth error not retried, transient failure retried within budget, and unordered completion yields the same set of records.

**Commit:** `git commit -m "fix(synth): generate neutral drafter mirrors safely"`

### Task 14: Add calibrated mirror quality and contamination gates

**Files:**

- Create: `holler_ml/training/schema.py`
- Create: `holler_ml/training/quality.py`
- Create: `holler_ml/training/test_quality.py`
- Create: `tests/fixtures/hoot/mirror-quality-cases.jsonl`
- Modify: `holler_ml/hoot/stages.py`

Run cheap structural validation in Rust before pair persistence and deeper deterministic evaluation in Python using the pinned embedding and existing stylometry pipeline. Record every metric and rejection reason.

Required gates:

- valid Unicode, nonempty text, no fences/preamble/refusal/instruction leakage;
- configured token count and input/target length ratio;
- preservation of dialogue, numerals, proper nouns, POV/tense, and negation-sensitive facts;
- semantic-equivalence floor with the pinned MiniLM model;
- lexical-copy ceiling as a diagnostic/gate only after calibration;
- target closer than input to its training-derived register profile;
- exact/near duplicate checks for targets and inputs;
- front matter, chapter heading, OCR, bibliography, and nonfiction anomaly filters;
- post-assembly cross-split n-gram/MinHash contamination scan;
- retention reports by register, work, author, length decile, and rare-feature bucket.

Do not hardcode the current `0.92`/`0.95` as truth. Create a small, deterministic, human-labeled calibration fixture, select thresholds from the chosen operating point, store that calibration digest, and fail if thresholds change without a new calibration record.

**TDD cases:** copying, hallucinated name/number, dropped quotation, truncation, preamble, semantic drift, target anomaly, near-duplicate split leak, rare-stratum over-filtering, and a known-good pair.

**Commit:** `git commit -m "feat(training): validate mirrored data with calibrated gates"`

### Task 15: Add human review and deterministic provider assembly

**Files:**

- Create: `holler_ml/training/review.py`
- Create: `holler_ml/training/compiler.py`
- Create: `holler_ml/training/__main__.py`
- Create: `holler_ml/training/test_compiler.py`
- Modify: `holler-synth/src/jsonl.rs`
- Modify: `holler-synth/src/main.rs`

Expose through HOOT:

```text
hoot synth prepare --run RUN
hoot synth generate --run RUN --resume
hoot synth validate --run RUN --strict
hoot synth review-sample --run RUN --output review.csv
hoot synth apply-review --run RUN --input review.csv
hoot synth assemble --run RUN
```

Select a deterministic stratified human-review sample covering every register/work, random accepted rows, and worst-scoring rows. Store reviewer, timestamp, rubric version, decision, and issue codes. Assembly reads accepted canonical pair records, sorts by `pair_id`, enforces rights policy, split integrity, minimum coverage, configured review completion, and exact revision-envelope rendering, then atomically emits:

```text
runs/<run-id>/datasets/<register>/train.jsonl
runs/<run-id>/datasets/<register>/validation.jsonl
runs/<run-id>/datasets/<register>/test.jsonl
runs/<run-id>/datasets/<register>/manifest.json
```

Provider JSONL contains only `messages`; provenance stays in the manifest. Set training to `train_on_inputs=false` later so only the human assistant/target tokens contribute loss.

**TDD cases:** unordered pair files produce byte-identical JSONL, all variants share a split, disallowed/unknown rights fail closed, missing review blocks assembly when required, duplicate pair IDs fail, and provider JSONL exactly matches the runtime contract.

**Commit:** `git commit -m "feat(training): review and assemble mirrored datasets"`

## Phase C — Training, validation, runtime handoff, and documentation

### Task 16: Make Together training validated, current, and idempotent

**Files:**

- Modify: `holler-lora/src/types.rs`
- Modify: `holler-lora/src/client.rs`
- Modify: `holler-lora/src/store.rs`
- Modify: `holler-lora/src/main.rs`
- Create: `holler-lora/tests/provider_contract.rs`

Add `validation_file`, `n_evals`, `random_seed`, `train_on_inputs=false`, dataset manifest hash, training-config hash, provider API version, and all LoRA hyperparameters. Upload train and validation files, poll each file until preprocessing is `COMPLETED`, then submit. Refuse a duplicate submission when `(dataset_sha256, config_sha256)` already exists unless `--force-resubmit` is explicit. Persist submitted/running/completed/failed/cancelled states and provider diagnostics.

Treat `registers.json`/`hoot.toml` as authoritative. Use Qwen 3.5 27B, rank 32, alpha 64, epochs 3, and learning rate `2e-4` only after the initial configuration audit confirms those values; reject the shell's former 9B/rank 16 values as drift rather than silently mixing them.

**Provider-contract tests:** mock upload redirect/S3/preprocess/file-ready flow, validation file serialization, `n_evals`, seed, masking, terminal failure, timeout, idempotent retry, and redacted authentication. No live API in default CI.

**Verification:**

```bash
cargo test -p holler-lora
cargo test -p holler-lora --test provider_contract
```

**Commit:** `git commit -m "fix(lora): validate and deduplicate training submissions"`

### Task 17: Evaluate on frozen held-out works and export the runtime bundle

**Files:**

- Modify: `holler-validate/src/types.rs`
- Modify: `holler-validate/src/runner.rs`
- Modify: `holler-validate/src/main.rs`
- Create: `holler-validate/src/mirrors.rs`
- Create: `holler-lora/src/runtime_export.rs`
- Modify: `holler-lora/src/lib.rs`
- Modify: `holler-lora/src/main.rs`
- Add tests in both crates

Compare base versus LoRA on untouched work-level test pairs for semantic preservation, target-register distance, length/structure, and blind shuffled A/B samples. Keep Pangram/GPTZero diagnostic; never make detector scores the sole quality oracle. Freeze test manifest hashes before the first adapter evaluation.

`holler-lora export-runtime` must produce:

```text
runtime-bundle/
  registers.ron
  register_profiles.ron
  pacing_profiles.ron
  beat_templates.ron
  adapters.ron
  bundle-manifest.json
```

Parse every RON file back through the runtime types, verify all referenced adapters/endpoints/registers exist, include every input hash and tool version, and install only through an explicit destination argument. Do not mutate an active story project implicitly.

**TDD cases:** missing adapter, mismatched base model, incomplete validation, malformed RON, bundle hash mismatch, and successful fixture load through `holler-core`.

**Commit:** `git commit -m "feat(hoot): evaluate adapters and export runtime bundle"`

### Task 18: Wire the complete stage graph and migrate non-acquisition legacy tools

**Files:**

- Modify: `holler_ml/hoot/runner.py`
- Modify: `holler_ml/hoot/__main__.py`
- Modify: `scripts/run_pipeline.sh`
- Modify or mark compatibility-only: `scripts/run_synth_v2.sh`
- Modify or mark compatibility-only: `scripts/restructure_v2_to_v3.py`
- Modify or mark compatibility-only: `scripts/train_loras.py`
- Modify or mark compatibility-only: `scripts/train_loras_v2.py`
- Modify or mark compatibility-only: `scripts/poll_training.py`
- Modify or mark compatibility-only: `scripts/poll_training_v2.py`
- Modify or mark compatibility-only: `scripts/manage_endpoints_v2.py`
- Modify or mark compatibility-only: `scripts/manage_endpoints_v3.py`

The supported graph is:

```text
corpus-export -> split -> stylometry + embedding
              -> training-only cluster fit -> held-out assignment
              -> pacing + beats -> mirror prepare/generate/validate/review/assemble
              -> explicit training submit/wait -> validate -> runtime bundle
```

Make old non-acquisition scripts print a migration command and delegate when parity exists; do not delete them in the first pass. The six protected acquisition paths remain untouched. Ensure every stage distinguishes `planned`, `running`, `complete`, `stale`, `failed`, `submitted`, `trained`, `validated`, and `bundled`; never print “Pipeline complete” after mere job submission.

**End-to-end fixture:** run a tiny public-domain corpus with a fake Claude backend and mock Together server through runtime-bundle export. Run with two worker completion orders and compare all assembled dataset and bundle hashes.

**Commit:** `git commit -m "feat(hoot): connect corpus-to-runtime pipeline"`

### Task 19: Write the HOOT operator and design documentation

**Files:**

- Create: `docs/hoot.md`
- Create: `docs/hoot/voice-synthesis.md`
- Create: `docs/hoot/mirrored-data.md`
- Create: `docs/hoot/model-assets.md`
- Create: `docs/hoot/evaluation.md`
- Create: `docs/hoot/rights-and-provenance.md`
- Create: `docs/hoot/data-card-template.md`
- Modify: `README.md`
- Modify: `SPEC.md`
- Modify: `docs/architecture.md`
- Modify: `docs/development.md`
- Modify: `docs/debugging.md`
- Modify: `docs/code-review-2026-08-07.md`
- Modify: `docs/code-review-2026-08-17-hoot.md`

Document:

- HOOT versus HOLLER naming and the authoritative commands;
- install/doctor/first offline run;
- the pinned MiniLM revision, 256-word-piece truncation, LFS materialization, license caveat, verification, and recovery fetch;
- every stage input/output/schema/fingerprint and a Mermaid DAG;
- resume, stale-cache, lock, crash-recovery, and partial-failure behavior;
- the one-way synthetic mirror definition, two-step generation, prompt/model versioning, data layout, splits, quality thresholds, human review, and assistant-only loss;
- external cost and credential boundaries;
- held-out evaluation and runtime-bundle installation;
- rights/provenance policy at export/assembly boundaries, while explicitly stating acquisition review is deferred and leaving acquisition files/docs unchanged;
- migration status of non-acquisition legacy scripts;
- each review finding's closing commit and verification evidence.

Update SPEC claims to match actual names, supported inputs, clustering dimensions/threading, beat model, base model, and outputs. If a product decision remains unsettled, label it as an open decision rather than presenting aspiration as implementation.

**Documentation checks:** run every offline quickstart command against the fixture, verify internal links, render Mermaid in the repository's docs viewer, and search for stale 9B/manual-Colab/full-pipeline claims.

**Commit:** `git commit -m "docs(hoot): document automation mirrored data and operations"`

### Task 20: Add CI gates and close the review

**Files:**

- Create: `.github/workflows/ci.yml`
- Create: `.github/workflows/hoot-smoke.yml`
- Modify: `docs/code-review-2026-08-17-hoot.md`

Default CI must be network-free and cost-free. It verifies model lock metadata but does not require downloading the 90.9 MB LFS object for every job; the dedicated HOOT smoke job materializes it with caching and runs only on manual dispatch or relevant model/embedding changes. Live Claude/Together/detector tests remain manual, secret-gated, sample-capped, and spend-capped.

**Full verification:**

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets --all-features -- -D warnings

.venv/bin/python -m pytest -q holler_ml tests
.venv/bin/python -m compileall -q holler_ml scripts
uvx ruff check holler_ml scripts --select E9,F63,F7,F82

npm --prefix ui run lint
npm --prefix ui run build
bash -n scripts/run_pipeline.sh

.venv/bin/python -m holler_ml.hoot doctor --config tests/fixtures/hoot/hoot-test.toml
.venv/bin/python -m holler_ml.hoot run \
  --config tests/fixtures/hoot/hoot-test.toml \
  --offline --through runtime-bundle
.venv/bin/python -m holler_ml.hoot verify \
  --run tests/fixtures/hoot/run-output

git diff --check
git status --short
```

Expected: all local suites pass; the offline fixture reaches a parseable runtime bundle; repeated assembly is byte-identical; no live external call occurs; every protected acquisition path has the exact mode/content fingerprint recorded at plan time. Pre-existing acquisition diffs remain untouched. Update every review finding with `closed`, closing commit, and test evidence. Record any deferred item explicitly rather than claiming a complete review.

**Commit:** `git commit -m "ci(hoot): verify offline corpus-to-runtime workflow"`

## Final acceptance criteria

- `hoot plan/run/status/verify` is the one supported operator surface and never pauses for Colab or prompts during noninteractive execution.
- The pinned MiniLM snapshot is locally resolvable, hash-verified, offline-capable, and distributed through Git LFS subject to owner license/quota review; no duplicate framework weights enter the repository.
- Every reusable artifact has a verified input/config/code/output manifest; stale or partial artifacts fail closed.
- Synthetic generation produces neutral/current-drafter inputs, never target-style or reverse-direction examples.
- Canonical mirror records preserve provenance, generation metadata, quality results, reviews, and source split; provider JSONL is deterministic derived output.
- Splits are made by work/duplicate component before fitting, and test works never influence learned transforms, profiles, thresholds, or adapters.
- Training and runtime share the revision contract, with focal-only v1 inputs and explicitly documented runtime-only constraints.
- Dataset assembly enforces rights policy without changing any protected acquisition path.
- Together submissions are validated, assistant-only, seeded, separately evaluated, idempotent, and explicit paid actions.
- HOOT produces a validated runtime bundle rather than stopping at submitted jobs.
- Review, architecture, operations, recovery, model assets, mirrored data, evaluation, and provenance are documented and verified from a clean checkout.
