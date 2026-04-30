#!/usr/bin/env bash
# Ingest all acquired corpus texts into holler-corpus and export to JSON.
#
# 7-author corpus for GHPC synthetic voice training.
# See CORPUS_SELECTION.md for rationale.

set -euo pipefail
cd "$(dirname "$0")/.."

CORPUS_BIN="./target/release/holler-corpus.exe"
CORPUS_DIR="./corpus_v2"
TXT_DIR="./corpus_txt"
EXPORT_PATH="./corpus_v2_export.json"

# Build if needed
if [ ! -f "$CORPUS_BIN" ]; then
    echo "=== Building holler-corpus (release) ==="
    cargo build --release -p holler-corpus
    echo ""
fi

# Clean previous corpus if exists
if [ -d "$CORPUS_DIR" ]; then
    echo "=== Removing previous corpus_v2 ==="
    rm -rf "$CORPUS_DIR"
fi

mkdir -p "$CORPUS_DIR"

echo "=== Ingesting 7-author corpus ==="
echo ""

ingest() {
    local file="$1" author="$2" work="$3" max_words="${4:-300}"
    local path="${TXT_DIR}/${file}.txt"
    if [ ! -f "$path" ]; then
        echo "  [SKIP] ${work} - file not found: ${path}"
        return
    fi
    echo "  [ingest] ${work} by ${author}"
    "$CORPUS_BIN" ingest "$path" \
        --author "$author" \
        --work "$work" \
        --format plain \
        --license "fair-use-research" \
        --max-words "$max_words" \
        --min-words 15 \
        --corpus-dir "$CORPUS_DIR"
}

# --- Le Guin ---
echo "--- Ursula K. Le Guin ---"
ingest "le_guin_left_hand"       "Ursula K. Le Guin"  "The Left Hand of Darkness"       300
ingest "le_guin_dispossessed"    "Ursula K. Le Guin"  "The Dispossessed"                300
ingest "le_guin_word_for_world"  "Ursula K. Le Guin"  "The Word for World Is Forest"    300
echo ""

# --- Chiang ---
echo "--- Ted Chiang ---"
ingest "chiang_stories_life"     "Ted Chiang"         "Stories of Your Life and Others"  300
ingest "chiang_exhalation"       "Ted Chiang"         "Exhalation"                       300
echo ""

# --- Wolfe ---
echo "--- Gene Wolfe ---"
ingest "wolfe_shadow_torturer"   "Gene Wolfe"         "The Shadow of the Torturer"       300
ingest "wolfe_claw_conciliator"  "Gene Wolfe"         "The Claw of the Conciliator"      300
ingest "wolfe_sword_lictor"      "Gene Wolfe"         "The Sword of the Lictor"          300
ingest "wolfe_citadel_autarch"   "Gene Wolfe"         "The Citadel of the Autarch"       300
ingest "wolfe_fifth_head"        "Gene Wolfe"         "The Fifth Head of Cerberus"       300
echo ""

# --- Jackson ---
echo "--- Shirley Jackson ---"
ingest "jackson_castle"          "Shirley Jackson"    "We Have Always Lived in the Castle" 300
ingest "jackson_lottery"         "Shirley Jackson"    "The Lottery and Other Stories"       300
echo ""

# --- Butler ---
echo "--- Octavia Butler ---"
ingest "butler_kindred"          "Octavia Butler"     "Kindred"                          300
ingest "butler_dawn"             "Octavia Butler"     "Dawn"                             300
ingest "butler_bloodchild"       "Octavia Butler"     "Bloodchild and Other Stories"     300
echo ""

# --- O'Connor ---
echo "--- Flannery O'Connor ---"
ingest "oconnor_good_man"        "Flannery O'Connor"  "A Good Man Is Hard to Find"       300
ingest "oconnor_everything_rises" "Flannery O'Connor" "Everything That Rises Must Converge" 300
ingest "oconnor_wise_blood"      "Flannery O'Connor"  "Wise Blood"                       300
echo ""

# --- Tiptree ---
echo "--- James Tiptree Jr. ---"
ingest "tiptree_smoke_rose"      "James Tiptree Jr."  "Her Smoke Rose Up Forever"        300
echo ""

# --- Export ---
echo "=== Exporting corpus to JSON ==="
"$CORPUS_BIN" export "$EXPORT_PATH" --corpus-dir "$CORPUS_DIR"

echo ""
echo "=== Corpus summary ==="
"$CORPUS_BIN" list --corpus-dir "$CORPUS_DIR"
echo ""
echo "Export: ${EXPORT_PATH}"
echo ""
echo "Next: run stylometry + embedding + clustering on ${EXPORT_PATH}"
