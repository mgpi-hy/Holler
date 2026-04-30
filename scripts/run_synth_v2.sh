#!/usr/bin/env bash
# Run synth for V2 registers using conservative bounded batches.
# Uses Claude CLI with Max billing (Opus model).
# Supports resumption: safe to re-run if interrupted.

set -euo pipefail
cd "$(dirname "$0")/.."

SYNTH_BIN="./target/release/holler-synth.exe"
REGISTERS="./registers_v2.json"
CORPUS="./corpus_v2_export.json"
OUTPUT="./training_data_v2"

mkdir -p "$OUTPUT"

REGISTERS_TO_RUN="${REGISTERS_TO_RUN:-dialogue rhythmic}"
MAX_ITEMS="${MAX_ITEMS:-25}"
CONCURRENCY="${CONCURRENCY:-1}"
MAX_FAILURES="${MAX_FAILURES:-5}"
MAX_CONSECUTIVE_FAILURES="${MAX_CONSECUTIVE_FAILURES:-3}"
RETRY_FAILED="${RETRY_FAILED:-0}"

for REGISTER in $REGISTERS_TO_RUN; do
    echo ""
    echo "=========================================="
    echo "  Synthesizing: ${REGISTER}"
    echo "=========================================="
    echo ""

    EXTRA_ARGS=()
    if [[ "$RETRY_FAILED" == "1" ]]; then
        EXTRA_ARGS+=(--retry-failed)
    fi

    "$SYNTH_BIN" generate \
        --register "$REGISTER" \
        --registers "$REGISTERS" \
        --corpus "$CORPUS" \
        --output "$OUTPUT" \
        --cli-model opus \
        --claude-cmd claude.cmd \
        --concurrency "$CONCURRENCY" \
        --max-items "$MAX_ITEMS" \
        --max-failures "$MAX_FAILURES" \
        --max-consecutive-failures "$MAX_CONSECUTIVE_FAILURES" \
        --similarity-threshold 0.92 \
        "${EXTRA_ARGS[@]}"

    echo ""
    echo "  Done: ${REGISTER}"
    echo ""
done

echo ""
echo "=========================================="
echo "  All registers complete"
echo "=========================================="
echo ""
echo "Training data in: ${OUTPUT}/"
ls -la "$OUTPUT"/*.jsonl 2>/dev/null
echo ""
echo "Total lines:"
wc -l "$OUTPUT"/*.jsonl 2>/dev/null
