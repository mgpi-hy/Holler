#!/usr/bin/env bash
# Compatibility entry point for the retired V2 mirror generator.

set -euo pipefail

usage() {
    cat <<'EOF'
run_synth_v2.sh is a retired compatibility entry point.

The V2 generator cannot safely delegate because its ad-hoc JSONL inputs do not
carry the canonical HOOT split, provenance, generation-contract, or pair-state
manifests. Use the current pipeline instead:

  python -m holler_ml.hoot plan --config hoot.example.toml --from mirror-prepare
  python -m holler_ml.hoot run --config hoot.example.toml --through mirror-assemble

The second command reaches provider-backed mirror generation and can incur
charges when that stage is not already verified. Review the plan first.

To reproduce the historical V2 behavior exactly, with its weaker provenance
contract, pass both:

  scripts/run_synth_v2.sh --legacy-execute --acknowledge-provider-costs

The legacy path is retained only for reproducibility and is not a supported way
to produce new training data.
EOF
}

if [[ "${1:-}" != "--legacy-execute" || "${2:-}" != "--acknowledge-provider-costs" || "$#" -ne 2 ]]; then
    usage
    exit 0
fi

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

echo "WARNING: running the retired V2 generator; provider charges may apply." >&2

for REGISTER in $REGISTERS_TO_RUN; do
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
done

echo "Legacy training data written under: ${OUTPUT}/"
