#!/usr/bin/env bash
# Compatibility entrypoint for the unified, noninteractive HOOT CLI.

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"

if [[ $# -eq 0 ]]; then
    set -- run --config "${HOOT_CONFIG:-hoot.toml}"
fi

exec "$PYTHON" -m holler_ml.hoot "$@"
