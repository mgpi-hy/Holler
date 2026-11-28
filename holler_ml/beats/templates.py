"""Compute beat templates from extracted beat data.

Groups works by pacing cluster and/or desire type, then computes
mean beat positions per group. These templates tell the outliner
where to place narrative beats for a given structural mode.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from holler_ml.beats.extractor import ALL_BEAT_TYPES, KINETIC_BEATS, STATIC_BEATS
from holler_ml.schema import HOLLER_ML_SCHEMA_VERSION


def load_beat_extractions(beats_dir: str | Path) -> list[dict]:
    """Load all per-work beat JSONs from a directory."""
    beats_dir = Path(beats_dir)
    results = []
    for path in sorted(beats_dir.glob("*_beats.json")):
        with open(path, "r", encoding="utf-8") as f:
            results.append(json.load(f))
    return results


def compute_templates_by_desire_type(
    extractions: list[dict],
) -> dict[str, dict]:
    """Compute beat templates grouped by desire type.

    For each desire type, computes:
    - Mean normalized position for each beat type
    - Stdev of position
    - Frequency (fraction of works containing this beat)

    Returns:
        Dict mapping desire_type to template dict.
    """
    by_type: dict[str, list[dict]] = defaultdict(list)
    for ext in extractions:
        dt = ext.get("desire_type", "")
        if dt:
            by_type[dt].append(ext)

    templates = {}
    for desire_type, works in by_type.items():
        n_works = len(works)
        beat_stats: dict[str, dict] = {}

        for bt in ALL_BEAT_TYPES:
            positions = []
            works_with_beat = 0
            for work in works:
                found = False
                for beat in work.get("beats", []):
                    if beat["beat_type"] == bt:
                        positions.append(beat["normalized_position"])
                        found = True
                works_with_beat += int(found)

            if positions:
                beat_stats[bt] = {
                    "mean_position": round(float(np.mean(positions)), 4),
                    "std_position": round(float(np.std(positions)), 4),
                    "frequency": round(works_with_beat / n_works, 4),
                    "count": len(positions),
                }

        templates[desire_type] = {
            "desire_type": desire_type,
            "n_works": n_works,
            "beats": beat_stats,
        }

    return templates


def compute_templates_by_pacing_cluster(
    extractions: list[dict],
    pacing_clusters: dict[str, int],
) -> dict[str, dict]:
    """Compute beat templates grouped by pacing cluster.

    Args:
        extractions: Per-work beat data.
        pacing_clusters: Dict mapping work_name to cluster_id.

    Returns:
        Dict mapping cluster_id (str) to template dict.
    """
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for ext in extractions:
        work = ext.get("work", "")
        cluster = pacing_clusters.get(work)
        if cluster is not None:
            by_cluster[str(cluster)].append(ext)

    templates = {}
    for cluster_id, works in by_cluster.items():
        n_works = len(works)
        beat_stats: dict[str, dict] = {}

        for bt in ALL_BEAT_TYPES:
            positions = []
            works_with_beat = 0
            for work in works:
                found = False
                for beat in work.get("beats", []):
                    if beat["beat_type"] == bt:
                        positions.append(beat["normalized_position"])
                        found = True
                works_with_beat += int(found)

            if positions:
                beat_stats[bt] = {
                    "mean_position": round(float(np.mean(positions)), 4),
                    "std_position": round(float(np.std(positions)), 4),
                    "frequency": round(works_with_beat / n_works, 4),
                    "count": len(positions),
                }

        templates[cluster_id] = {
            "cluster": cluster_id,
            "n_works": n_works,
            "beats": beat_stats,
        }

    return templates


def select_template_beats(
    template: dict,
    min_frequency: float = 0.3,
    max_beats: int = 8,
) -> list[dict]:
    """Select the most common beats from a template for outliner use.

    Returns a list of beats sorted by position, suitable for
    the BeatTemplate struct in Rust (source_cluster, desire_type, beats).
    """
    beats = []
    for bt, stats in template.get("beats", {}).items():
        if stats["frequency"] >= min_frequency:
            beats.append({
                "beat_type": bt,
                "normalized_position": stats["mean_position"],
                "description": f"Typical at {stats['mean_position']:.0%} "
                               f"(seen in {stats['frequency']:.0%} of works)",
                "layer": "Surface",
            })

    # Sort by position, take top N by frequency if too many
    beats.sort(key=lambda b: b["normalized_position"])
    if len(beats) > max_beats:
        beats.sort(key=lambda b: -template["beats"][b["beat_type"]]["frequency"])
        beats = beats[:max_beats]
        beats.sort(key=lambda b: b["normalized_position"])

    return beats


def export_for_rust(
    templates_by_desire: dict[str, dict],
    output_path: str | Path,
    min_frequency: float = 0.3,
) -> None:
    """Export beat templates as JSON consumable by the Rust BeatTemplate struct.

    Produces one JSON file per desire type, matching:
    {
        "source_cluster": "desire_type:Acquisition",
        "desire_type": "Acquisition",
        "beats": [
            {"beat_type": "...", "normalized_position": 0.15, "description": "...", "layer": "surface"}
        ]
    }
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    for desire_type, template in templates_by_desire.items():
        beats = select_template_beats(template, min_frequency=min_frequency)
        if not beats:
            continue

        rust_template = {
            "schema_version": HOLLER_ML_SCHEMA_VERSION,
            "source_cluster": f"desire_type:{desire_type}",
            "desire_type": desire_type,
            "beats": beats,
        }

        path = output_path / f"beat_template_{desire_type.lower()}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rust_template, f, indent=2)
        print(
            f"Wrote {path.name}: {len(beats)} beats for {desire_type} "
            f"({template['n_works']} works)",
            file=sys.stderr,
        )
