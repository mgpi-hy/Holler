#!/usr/bin/env bash
# Download selected Project Gutenberg texts and ingest into HOLLER corpus.
#
# Register map (intentional synthetic style):
#   interiority  — Woolf, Mrs Dalloway
#   social       — Wharton, The Age of Innocence
#   physical     — Conrad, Heart of Darkness + Lord Jim
#   dialogue     — Joyce, Dubliners

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="/c/Program Files/Python313/python.exe"
CORPUS_DIR="./test_corpus"
RAW_DIR="./test_corpus/raw"
CORPUS_BIN="./target/release/holler-corpus.exe"

mkdir -p "$RAW_DIR"

# --- Download ---

echo "=== Downloading from Project Gutenberg ==="

download() {
    local id="$1" name="$2"
    local url="https://www.gutenberg.org/cache/epub/${id}/pg${id}.txt"
    local dest="${RAW_DIR}/${name}.txt"
    if [ -f "$dest" ]; then
        echo "  [skip] ${name} already exists"
    else
        echo "  [download] ${name} (ID: ${id})"
        curl -sL "$url" -o "$dest"
        echo "  [done] $(wc -c < "$dest") bytes"
    fi
}

download 71865 "mrs_dalloway"
download 541   "age_of_innocence"
download 219   "heart_of_darkness"
download 5658  "lord_jim"
download 2814  "dubliners"

echo ""

# --- Build corpus binary if needed ---

if [ ! -f "$CORPUS_BIN" ]; then
    echo "=== Building holler-corpus (release) ==="
    cargo build --release -p holler-corpus
    echo ""
fi

# --- Ingest ---

echo "=== Ingesting into corpus ==="

ingest() {
    local file="$1" author="$2" work="$3"
    local path="${RAW_DIR}/${file}.txt"
    echo "  [ingest] ${work} by ${author}"
    "$CORPUS_BIN" ingest "$path" \
        --author "$author" \
        --work "$work" \
        --format gutenberg \
        --license "public-domain" \
        --corpus-dir "$CORPUS_DIR"
}

# Check if already ingested by looking at entry count
EXISTING=$("$CORPUS_BIN" list --corpus-dir "$CORPUS_DIR" 2>/dev/null | head -1 || echo "0")
if [[ "$EXISTING" == *"5 entries"* ]]; then
    echo "  [skip] Corpus already has 5 entries, skipping ingest"
else
    ingest "mrs_dalloway"      "Virginia Woolf"  "Mrs Dalloway"
    ingest "age_of_innocence"  "Edith Wharton"   "The Age of Innocence"
    ingest "heart_of_darkness" "Joseph Conrad"    "Heart of Darkness"
    ingest "lord_jim"          "Joseph Conrad"    "Lord Jim"
    ingest "dubliners"         "James Joyce"     "Dubliners"
fi

echo ""

# --- Export ---

echo "=== Exporting corpus to JSON ==="
EXPORT_PATH="${CORPUS_DIR}/corpus_export.json"
"$CORPUS_BIN" export "$EXPORT_PATH" --corpus-dir "$CORPUS_DIR"

echo ""
echo "=== Corpus ready ==="
"$CORPUS_BIN" list --corpus-dir "$CORPUS_DIR"
echo ""
echo "Export: ${EXPORT_PATH}"
echo "Next step: run scripts/run_pipeline.sh"
