#!/usr/bin/env bash
# Full HOOT pipeline: stylometry -> embedding -> clustering -> synth -> train
#
# Prerequisites:
#   - scripts/download_corpus.sh completed
#   - Python packages installed (spacy, sentence-transformers, umap-learn, hdbscan, etc.)
#   - claude CLI available (for synth step)
#   - TOGETHER_API_KEY set (for train step)
#
# Usage:
#   ./scripts/run_pipeline.sh              # run all steps
#   ./scripts/run_pipeline.sh --from synth # resume from synth step
#   ./scripts/run_pipeline.sh --only train # run only the train step

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="/c/Program Files/Python313/python.exe"
CORPUS_DIR="./test_corpus"
CORPUS_EXPORT="${CORPUS_DIR}/corpus_export.json"
STYLOMETRY_OUT="${CORPUS_DIR}/stylometry.json"
EMBEDDING_DIR="${CORPUS_DIR}/embeddings"
CLUSTERING_DIR="${CORPUS_DIR}/clustering"
TRAINING_DIR="${CORPUS_DIR}/training_data"
SYNTH_BIN="./target/release/holler-synth.exe"
LORA_BIN="./target/release/holler-lora.exe"
REGISTER_MAP="${CLUSTERING_DIR}/register_map.json"

# --- Arg parsing ---

FROM_STEP=""
ONLY_STEP=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from) FROM_STEP="$2"; shift 2 ;;
        --only) ONLY_STEP="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

STEPS=("stylometry" "embedding" "clustering" "beats" "synth" "train")

should_run() {
    local step="$1"
    if [ -n "$ONLY_STEP" ]; then
        [ "$step" = "$ONLY_STEP" ] && return 0 || return 1
    fi
    if [ -n "$FROM_STEP" ]; then
        local found=0
        for s in "${STEPS[@]}"; do
            [ "$s" = "$FROM_STEP" ] && found=1
            [ $found -eq 1 ] && [ "$s" = "$step" ] && return 0
        done
        return 1
    fi
    return 0
}

# --- Preflight ---

if [ ! -f "$CORPUS_EXPORT" ]; then
    echo "ERROR: No corpus export found. Run scripts/download_corpus.sh first."
    exit 1
fi

echo "=== HOOT Pipeline ==="
echo "Corpus: ${CORPUS_EXPORT}"
echo ""

# --- Build Rust binaries ---

echo "=== Building Rust binaries (release) ==="
cargo build --release -p holler-synth -p holler-lora 2>&1 | tail -5
echo ""

# --- Step 1: Stylometry ---

if should_run "stylometry"; then
    echo "=== [1/6] Stylometry ==="
    if [ -f "$STYLOMETRY_OUT" ]; then
        echo "  [skip] ${STYLOMETRY_OUT} exists. Delete to re-run."
    else
        "$PYTHON" -m holler_ml.stylometry analyze "$CORPUS_EXPORT" "$STYLOMETRY_OUT"
        echo "  [done] $(wc -l < "$STYLOMETRY_OUT") lines"
    fi
    echo ""
fi

# --- Step 2: Embedding (Colab) ---

if should_run "embedding"; then
    echo "=== [2/6] Embedding ==="
    if [ -f "${EMBEDDING_DIR}/embeddings.npy" ]; then
        echo "  [skip] ${EMBEDDING_DIR}/embeddings.npy exists. Delete to re-run."
    else
        mkdir -p "$EMBEDDING_DIR"
        echo ""
        echo "  *** MANUAL STEP: Run embedding on Colab ***"
        echo ""
        echo "  1. Open notebooks/holler_embed_corpus.ipynb in Google Colab"
        echo "  2. Set runtime to T4 GPU"
        echo "  3. Upload ${CORPUS_EXPORT}"
        echo "  4. Run all cells"
        echo "  5. Download embeddings.npy and ids.json"
        echo "  6. Place them in ${EMBEDDING_DIR}/"
        echo ""
        echo "  Waiting for embedding files..."
        while [ ! -f "${EMBEDDING_DIR}/embeddings.npy" ] || [ ! -f "${EMBEDDING_DIR}/ids.json" ]; do
            echo "    [waiting] Place files in ${EMBEDDING_DIR}/ and press Enter, or Ctrl+C to abort"
            read -r
        done
        echo "  [done] Embeddings found."
    fi
    echo ""
fi

# --- Step 3: Clustering ---

if should_run "clustering"; then
    echo "=== [3/6] Clustering ==="
    if [ -f "$REGISTER_MAP" ]; then
        echo "  [skip] ${REGISTER_MAP} exists. Delete to re-run."
    else
        mkdir -p "$CLUSTERING_DIR"
        "$PYTHON" -m holler_ml.clustering run \
            "$STYLOMETRY_OUT" \
            "$EMBEDDING_DIR" \
            "$CLUSTERING_DIR" \
            --paragraph-texts "$CORPUS_EXPORT" \
            --min-register-size 15
        echo ""
        echo "  Register map: ${REGISTER_MAP}"
    fi
    echo ""

    # Show discovered registers
    if [ -f "$REGISTER_MAP" ]; then
        echo "  Discovered registers:"
        "$PYTHON" -c "
import json, sys
with open('${REGISTER_MAP}', encoding='utf-8') as f:
    rm = json.load(f)
for r in rm.get('registers', []):
    print(f\"    {r['name']}: {len(r['paragraph_ids'])} paragraphs\")
"
        echo ""
    fi
fi

# --- Step 4: Beat Extraction (Claude CLI) ---

if should_run "beats"; then
    echo "=== [4/6] Beat Extraction (Claude CLI) ==="
    BEATS_DIR="${CORPUS_DIR}/beats"
    if [ -f "${BEATS_DIR}/_summary.json" ]; then
        echo "  [skip] ${BEATS_DIR}/_summary.json exists. Delete to re-run."
    else
        mkdir -p "$BEATS_DIR"
        "$PYTHON" -m holler_ml.beats extract "$CORPUS_EXPORT" "$BEATS_DIR" \
            --model opus --workers 2
        echo "  [done] Beats extracted."
    fi
    echo ""
fi

# --- Step 5: Synth (Claude CLI literary rewrites) ---

if should_run "synth"; then
    echo "=== [5/6] Synthesis (Claude CLI, literary Opus rewrites) ==="
    echo "  This step calls claude CLI (Opus) for each paragraph. It will take hours."
    echo "  Progress is saved per-paragraph; safe to interrupt and resume."
    echo ""

    if [ ! -f "$REGISTER_MAP" ]; then
        echo "  ERROR: No register map found. Run clustering first."
        exit 1
    fi

    mkdir -p "$TRAINING_DIR"

    # Get register names from the map
    REGISTERS=$("$PYTHON" -c "
import json
with open('${REGISTER_MAP}', encoding='utf-8') as f:
    rm = json.load(f)
for r in rm.get('registers', []):
    print(r['name'])
")

    CONCURRENCY=${SYNTH_CONCURRENCY:-4}
    echo "  Concurrency: ${CONCURRENCY} parallel Claude CLI calls"
    echo ""

    while IFS= read -r reg; do
        echo "  --- Synthesizing register: ${reg} ---"
        "$SYNTH_BIN" generate \
            --register "$reg" \
            --registers "$REGISTER_MAP" \
            --corpus "$CORPUS_EXPORT" \
            --output "$TRAINING_DIR" \
            --concurrency "$CONCURRENCY"
        echo ""
    done <<< "$REGISTERS"

    echo "  Synthesis status:"
    "$SYNTH_BIN" status --output "$TRAINING_DIR"
    echo ""
fi

# --- Step 5: LoRA Training (Together AI) ---

if should_run "train"; then
    echo "=== [6/6] LoRA Training (Together AI, Qwen3.5-27B) ==="

    if [ -z "${TOGETHER_API_KEY:-}" ]; then
        echo "  ERROR: TOGETHER_API_KEY not set."
        echo "  export TOGETHER_API_KEY=your-key-here"
        exit 1
    fi

    REGISTRY="${CORPUS_DIR}/adapters.ron"
    BASE_MODEL="Qwen/Qwen3.5-9B"

    # Find JSONL files from synth output
    for jsonl in "${TRAINING_DIR}"/*.jsonl; do
        [ -f "$jsonl" ] || continue
        reg=$(basename "$jsonl" .jsonl)
        lines=$(wc -l < "$jsonl")
        echo "  --- Training register: ${reg} (${lines} examples) ---"

        if [ "$lines" -lt 10 ]; then
            echo "    [skip] Too few training examples (min 10)"
            continue
        fi

        "$LORA_BIN" train \
            --register "$reg" \
            --data "$jsonl" \
            --model "$BASE_MODEL" \
            --rank 16 \
            --alpha 32 \
            --epochs 3 \
            --lr 2e-5 \
            --registry "$REGISTRY"

        echo ""
    done

    echo "  Training jobs submitted. Poll status with:"
    echo "    ${LORA_BIN} list"
    echo ""
    echo "  Or poll a specific job:"
    echo "    ${LORA_BIN} status --job-id ft-XXX --poll 60 --registry ${REGISTRY}"
fi

echo ""
echo "=== Pipeline complete ==="
