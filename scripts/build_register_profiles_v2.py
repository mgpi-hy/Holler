"""Generate register_profiles.ron for the v2 corpus.

Uses registers_v2.json (paragraph_ids per register) + stylometry_v2_output.json
(32 features per paragraph) to produce per-register feature bounds
(mean +/- 1 sigma) in the RON shape the Rust RegisterProfiles expects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
REGISTERS = ROOT / "registers_v2.json"
STYLOMETRY = ROOT / "stylometry_v2_output.json"
OUTPUT = ROOT / "register_profiles.ron"
SIGMA = 1.0


def main() -> None:
    with REGISTERS.open() as fh:
        registers = json.load(fh)["registers"]

    with STYLOMETRY.open() as fh:
        records = json.load(fh)

    if not records:
        sys.exit("empty stylometry output")

    feature_names: list[str] = records[0]["feature_names"]
    features_by_id: dict[str, list[float]] = {r["id"]: r["features"] for r in records}

    lines: list[str] = ["RegisterProfiles(", "    profiles: {"]

    for reg in registers:
        name = reg["name"]
        para_ids = reg["paragraph_ids"]
        rows = [features_by_id[pid] for pid in para_ids if pid in features_by_id]
        if not rows:
            print(f"skipping {name}: no matching paragraphs", file=sys.stderr)
            continue

        arr = np.asarray(rows, dtype=np.float64)
        means = arr.mean(axis=0)
        stds = arr.std(axis=0)

        print(f"{name}: {len(rows)} paragraphs", file=sys.stderr)

        lines.append(f'        "{name}": RegisterProfile(')
        lines.append(f'            name: "{name}",')
        lines.append("            targets: {")
        for idx, feat in enumerate(feature_names):
            mean = float(means[idx])
            std = float(stds[idx])
            lo = max(mean - SIGMA * std, 0.0)
            hi = mean + SIGMA * std
            lines.append(
                f'                "{feat}": FeatureTarget('
                f"min: {lo:.6}, max: {hi:.6}),"
            )
        lines.append("            },")
        lines.append("        ),")

    lines.append("    },")
    lines.append(")")
    lines.append("")

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUTPUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
