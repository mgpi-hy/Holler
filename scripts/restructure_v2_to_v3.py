"""Retired V2-to-V3 restructuring tool kept for reproducibility.

Changes vs v2:
- Adds inference-matching system prompt as message[0]
- User content = single focal paragraph (drops preceding/following context)
- Assistant content = canonical (with manually-audited chapter-heading strips)
- Drops 18 manually-identified duplicate records (one per group, keeping the
  record with lower user-vs-assistant cosine = more learning signal)
- Drops records where focal-vs-assistant cosine > 0.9 (no signal)

Importing or invoking this module without ``--legacy-execute`` is read-only.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "training_data_v2"
DST = ROOT / "training_data_v3"

COSINE_FILTER = 0.90

MIGRATION = """\
restructure_v2_to_v3.py is a retired compatibility entry point.

Its hand-curated line-number edits and lexical-only filters cannot be translated
into canonical HOOT records without losing provenance. Generate and validate a
manifest-bound mirror run instead:

  python -m holler_ml.hoot plan --config hoot.example.toml --from mirror-prepare
  python -m holler_ml.hoot run --config hoot.example.toml --through mirror-assemble

For a prepared run, the equivalent quality/assembly boundaries are:

  python -m holler_ml.training validate --run <run-dir> --register-profiles <run-dir>/artifacts/clustering/register_profiles.json --strict
  python -m holler_ml.training assemble --run <run-dir> --strict

To reproduce the historical local conversion, run:

  python scripts/restructure_v2_to_v3.py --legacy-execute

Legacy output is not canonical HOOT training data.
"""

# Inference-time system prompt (verbatim from test_loras_on_drafted.py).
SYS_TEMPLATE = (
    'You are a prose stylist specializing in the "{register}" register. '
    "Rewrite the following paragraph to match this register. "
    "Preserve all meaning, plot content, and character actions. "
    "Change only the prose style. Output ONLY the rewritten paragraph."
)

# Manual truncation strips (assistant tail). Each entry: (file, 1-indexed line) -> suffix.
# Audited individually; spare:549's all-caps tail is intentional body text and is NOT here.
TRUNCATIONS = {
    ("complex.jsonl", 30): " Chapter 5",
    ("complex.jsonl", 150): " Chapter 17 THE CHALLENGE",
    ("complex.jsonl", 413): " XXIX Autarch of the Commonwealth",
    ("complex.jsonl", 467): " XXV Typhon and Piaton",
    ("complex.jsonl", 562): " Part IV The Battle with the Ogre",
    ("exclamatory.jsonl", 499): " 13",
    ("exclamatory.jsonl", 586): " Chapter 8 THE CULTELLARII",
    ("exclamatory.jsonl", 743): " I Master of the House of Chains",
    ("exclamatory.jsonl", 757): " Part IV The Plowing of the Fish",
    ("exclamatory.jsonl", 759): " XXIV The Corpse",
    ("rhythmic.jsonl", 1): " VI The Library of the Citadel",
    ("rhythmic.jsonl", 57): " Chapter 19 THE BOTANIC GARDENS",
    ("rhythmic.jsonl", 87): " XXXI The Sand Garden",
    ("rhythmic.jsonl", 411): " Chapter 32 THE PLAY",
    ("rhythmic.jsonl", 506): " STORY NOTES",
    ("rhythmic.jsonl", 556): " XXVII On High Paths",
    ("rhythmic.jsonl", 774): " Chapter 4",
    ("spare.jsonl", 36): " XX The Circle of the Sorcerers",
    ("spare.jsonl", 240): " Part I The Redoubt of the Magicians",
    ("spare.jsonl", 445): " Part I Early Summer and Her Son",
    ("spare.jsonl", 521): " XXVI The Eyes of the World",
    ("spare.jsonl", 726): " II The Living Soldier",
    ("spare.jsonl", 761): " XX Patrol",
}

# Manually audited duplicate groups. Keep one per group (chosen below by cosine).
DEDUPE_GROUPS = {
    "complex.jsonl": [
        [36, 37],
        [80, 81],
        [94, 95],
        [136, 160],
        [186, 187],
        [189, 291],
        [215, 216],
        [268, 269],
        [279, 280],
        [295, 296],
        [383, 586],
        [425, 426],
        [447, 448],
        [606, 607],
        [611, 612],
    ],
    "exclamatory.jsonl": [[678, 679]],
    "rhythmic.jsonl": [[144, 145]],
    "spare.jsonl": [[77, 78]],
}

WORD_RE = re.compile(r"[A-Za-z0-9'-]+")
PARA_SPLIT = re.compile(r"\n\s*\n")


def words_of(s: str) -> list[str]:
    return WORD_RE.findall((s or "").lower())


def cosine(a: str, b: str) -> float:
    ca, cb = Counter(words_of(a)), Counter(words_of(b))
    keys = set(ca) | set(cb)
    if not keys:
        return 1.0
    dot = sum(ca[k] * cb[k] for k in keys)
    na = sum(v * v for v in ca.values()) ** 0.5
    nb = sum(v * v for v in cb.values()) ** 0.5
    return dot / (na * nb) if na * nb else 0.0


def restructure(src_file: Path, dst_file: Path) -> dict:
    register = src_file.stem
    sys_prompt = SYS_TEMPLATE.format(register=register)

    # Load all records with original line numbers.
    records = []
    with src_file.open() as fh:
        for line_no, line in enumerate(fh, 1):
            r = json.loads(line)
            records.append(
                {
                    "line": line_no,
                    "user": r["messages"][0]["content"],
                    "asst": r["messages"][1]["content"],
                }
            )
    n_in = len(records)

    # Apply truncation strips. Fail loud if expected suffix doesn't match.
    n_truncated = 0
    for r in records:
        key = (src_file.name, r["line"])
        suffix = TRUNCATIONS.get(key)
        if suffix is None:
            continue
        if not r["asst"].endswith(suffix):
            raise ValueError(
                f"{key}: expected suffix {suffix!r} but assistant ends with "
                f"...{r['asst'][-len(suffix) - 20 :]!r}"
            )
        r["asst"] = r["asst"][: -len(suffix)].rstrip()
        n_truncated += 1

    # Compute focal paragraph (max-cosine to assistant) and its cosine.
    for r in records:
        paras = [p.strip() for p in PARA_SPLIT.split(r["user"].strip()) if p.strip()]
        if not paras:
            r["focal"] = r["user"].strip()
        else:
            r["focal"] = max(paras, key=lambda p: cosine(p, r["asst"]))
        r["cos"] = cosine(r["focal"], r["asst"])

    # Dedupe: for each group, keep the record with lowest user-vs-assistant cosine.
    drop_lines: set[int] = set()
    by_line = {r["line"]: r for r in records}
    for group in DEDUPE_GROUPS.get(src_file.name, []):
        group_recs = [by_line[ln] for ln in group if ln in by_line]
        keep = min(group_recs, key=lambda r: r["cos"])
        for r in group_recs:
            if r["line"] != keep["line"]:
                drop_lines.add(r["line"])

    # Build output.
    out = []
    n_dup_dropped = 0
    n_cos_dropped = 0
    for r in records:
        if r["line"] in drop_lines:
            n_dup_dropped += 1
            continue
        if r["cos"] > COSINE_FILTER:
            n_cos_dropped += 1
            continue
        out.append(
            {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": r["focal"]},
                    {"role": "assistant", "content": r["asst"]},
                ]
            }
        )

    dst_file.parent.mkdir(parents=True, exist_ok=True)
    with dst_file.open("w") as fh:
        for rec in out:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "register": register,
        "in": n_in,
        "out": len(out),
        "truncated": n_truncated,
        "dedupe_dropped": n_dup_dropped,
        "cosine_dropped": n_cos_dropped,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compatibility entry point for retired V2-to-V3 restructuring"
    )
    parser.add_argument(
        "--legacy-execute",
        action="store_true",
        help="run the historical local rewrite (writes training_data_v3)",
    )
    args = parser.parse_args(argv)
    if not args.legacy_execute:
        print(MIGRATION)
        return 0

    print("WARNING: producing legacy V3 data without canonical HOOT provenance.")
    print(f"Reading from:  {SRC}")
    print(f"Writing to:    {DST}")
    print(f"Cosine filter: > {COSINE_FILTER}")
    print()

    rows = []
    for src in sorted(SRC.glob("*.jsonl")):
        rows.append(restructure(src, DST / src.name))

    hdr = f"{'register':<14}{'in':>6}{'truncated':>11}{'dup-drop':>10}{'cos-drop':>10}{'out':>6}"
    print(hdr)
    print("-" * len(hdr))
    totals = Counter()
    for r in rows:
        print(
            f"{r['register']:<14}{r['in']:>6}{r['truncated']:>11}"
            f"{r['dedupe_dropped']:>10}{r['cosine_dropped']:>10}{r['out']:>6}"
        )
        for k, v in r.items():
            if isinstance(v, int):
                totals[k] += v
    print("-" * len(hdr))
    print(
        f"{'TOTAL':<14}{totals['in']:>6}{totals['truncated']:>11}"
        f"{totals['dedupe_dropped']:>10}{totals['cosine_dropped']:>10}{totals['out']:>6}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
