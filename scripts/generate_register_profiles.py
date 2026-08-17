#!/usr/bin/env python3
"""Generate register_profiles.ron from corpus stylometry data.

For each marked register (those with non-empty distinguishing features in
register_report.txt), compute per-feature mean ± 1 stdev across the register's
member paragraphs. Output as RON in the schema the drafter expects:

    RegisterProfiles(profiles: { "<name>": RegisterProfile(name: ..., targets: { "<feature>": FeatureTarget(min: ..., max: ...) }) })
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLLER_ROOT = Path(__file__).resolve().parent.parent
CLUSTERS = HOLLER_ROOT / "clustering_v2_output_sweep" / "cluster_assignments.json"
REPORT = HOLLER_ROOT / "clustering_v2_output_sweep" / "register_report.txt"
STYLOMETRY = HOLLER_ROOT / "stylometry_v2_output.json"
OUT = HOLLER_ROOT / "register_profiles.ron"

# The 12 features the drafter surfaces in append_stylometric_targets().
# Other features are still written so future drafters can use them.
DRAFTER_FEATURES = {
    "sentence_length_mean",
    "sentence_length_variance",
    "sentence_length_min",
    "sentence_length_max",
    "commas_per_sentence",
    "semicolons_per_sentence",
    "dashes_per_sentence",
    "subordination_ratio",
    "clause_count_per_sentence",
    "mean_syllables_per_word",
    "ttr",
    "lexical_density",
}


def parse_marked_registers(report_path: Path) -> set[str]:
    """Return the set of register names that have non-empty distinguishing features."""
    text = report_path.read_text()
    blocks = re.split(r"\n(?=Register: )", text)
    marked: set[str] = set()
    for block in blocks:
        m = re.match(r"Register:\s*(\S+)", block)
        if not m:
            continue
        name = m.group(1)
        feat_block = re.search(r"Distinguishing Features:\n((?:    .+\n)+)", block)
        if not feat_block:
            continue
        for line in feat_block.group(1).splitlines():
            line = line.strip()
            if line and line != "No strongly distinguishing features":
                marked.add(name)
                break
    return marked


def main() -> None:
    print(f"[gen] loading {CLUSTERS}", file=sys.stderr)
    assignments = json.loads(CLUSTERS.read_text())

    print(f"[gen] loading {STYLOMETRY}", file=sys.stderr)
    stylometry = json.loads(STYLOMETRY.read_text())
    feature_names = stylometry[0]["feature_names"]
    style_by_id: dict[str, list[float]] = {entry["id"]: entry["features"] for entry in stylometry}

    print(f"[gen] parsing {REPORT}", file=sys.stderr)
    marked = parse_marked_registers(REPORT)
    print(f"[gen] {len(marked)} marked registers", file=sys.stderr)

    # Group corpus paragraph features by register
    by_register: dict[str, list[list[float]]] = defaultdict(list)
    for entry in assignments:
        reg = entry.get("register_label")
        pid = entry["paragraph_id"]
        if not reg:
            continue
        if reg.startswith("reg-"):
            reg = reg[4:]
        if reg not in marked:
            continue
        feats = style_by_id.get(pid)
        if feats is None:
            continue
        by_register[reg].append(feats)

    # Compute mean ± 1 stdev per feature per register
    profiles_out: list[tuple[str, dict[str, tuple[float, float]]]] = []
    for reg in sorted(by_register.keys()):
        member_feats = np.array(by_register[reg], dtype=np.float64)
        if len(member_feats) < 3:
            continue  # too few samples to be meaningful
        means = member_feats.mean(axis=0)
        stds = member_feats.std(axis=0, ddof=1) if len(member_feats) > 1 else np.zeros_like(means)
        targets: dict[str, tuple[float, float]] = {}
        for i, fname in enumerate(feature_names):
            mean = float(means[i])
            std = float(stds[i])
            # Min/max as mean ± 1 stdev. Clamp negatives to 0 for non-negative features.
            lo = mean - std
            hi = mean + std
            if fname in {
                "sentence_count",
                "sentence_length_mean",
                "sentence_length_min",
                "sentence_length_max",
                "ttr",
                "mtld",
                "yulesK",
                "hapax_ratio",
                "mattr",
                "hdd",
                "lexical_density",
                "mean_syllables_per_word",
            }:
                lo = max(lo, 0.0)
            targets[fname] = (lo, hi)
        profiles_out.append((reg, targets))

    print(f"[gen] writing {len(profiles_out)} profiles to {OUT}", file=sys.stderr)

    # Hand-format RON. Rust's ron crate parses both:
    #   {"key": value}
    # and
    #   (field: value)
    # so we use the explicit `RegisterProfiles(profiles: {...})` form to match the schema.
    lines: list[str] = []
    lines.append("RegisterProfiles(")
    lines.append("    profiles: {")
    for name, targets in profiles_out:
        lines.append(f'        "{name}": RegisterProfile(')
        lines.append(f'            name: "{name}",')
        lines.append("            targets: {")
        for fname, (lo, hi) in targets.items():
            lines.append(f'                "{fname}": FeatureTarget(min: {lo:.6f}, max: {hi:.6f}),')
        lines.append("            },")
        lines.append("        ),")
    lines.append("    },")
    lines.append(")")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"[gen] done: {len(profiles_out)} marked registers", file=sys.stderr)


if __name__ == "__main__":
    main()
