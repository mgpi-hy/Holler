"""Compute beat templates from extracted beat data.

Groups works by pacing cluster and/or desire type, then computes
mean beat positions per group. These templates tell the outliner
where to place narrative beats for a given structural mode.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from holler_ml.beats.extractor import ALL_BEAT_TYPES
from holler_ml.schema import HOLLER_ML_SCHEMA_VERSION

DESIRE_TYPES = {"Acquisition", "Relief", "Knowledge", "Being"}


def load_beat_extractions(beats_dir: str | Path) -> list[dict]:
    """Load all per-work beat JSONs from a directory."""
    beats_dir = Path(beats_dir)
    results = []
    for path in sorted(beats_dir.glob("*_beats.json")):
        with open(path, "r", encoding="utf-8") as f:
            results.append(json.load(f))
    return results


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def _load_complete_extraction(beats_dir: Path) -> tuple[dict, list[dict], list[Path]]:
    """Load a complete beat-extraction stage or fail before materialization."""
    summary_path = beats_dir / "_summary.json"
    if not summary_path.exists():
        raise ValueError(f"complete extraction summary required: missing {summary_path}")
    with open(summary_path, "r", encoding="utf-8") as fh:
        summary = json.load(fh)
    if summary.get("schema_version") != HOLLER_ML_SCHEMA_VERSION:
        raise ValueError("complete extraction summary has an unsupported schema_version")
    if summary.get("status") != "complete" or summary.get("failures"):
        raise ValueError("complete extraction summary required; partial or failed run supplied")
    if summary.get("works_requested") != summary.get("works_processed"):
        raise ValueError("complete extraction summary has mismatched requested/processed counts")

    extraction_paths = sorted(beats_dir.glob("*_beats.json"))
    extractions = load_beat_extractions(beats_dir)
    failure_path = beats_dir / "_failures.json"
    if failure_path.exists():
        with open(failure_path, "r", encoding="utf-8") as fh:
            failure_report = json.load(fh)
        if (
            failure_report.get("schema_version") != HOLLER_ML_SCHEMA_VERSION
            or failure_report.get("status") != "complete"
            or failure_report.get("failures")
        ):
            raise ValueError("complete extraction summary contradicted by failure report")
    expected_works = sorted(entry["work"] for entry in summary.get("works", []))
    actual_works = sorted(extraction.get("work") for extraction in extractions)
    if expected_works != actual_works:
        raise ValueError(
            "complete extraction summary does not match materialized per-work beat files"
        )
    if len(actual_works) != len(set(actual_works)):
        raise ValueError("duplicate work names in beat extractions")
    if not isinstance(summary.get("model"), str) or not summary["model"]:
        raise ValueError("complete extraction summary must record the source model")
    for extraction in extractions:
        desire_type = extraction.get("desire_type")
        if desire_type not in DESIRE_TYPES:
            raise ValueError(
                f"work {extraction.get('work')!r} has invalid desire_type {desire_type!r}"
            )
        beats = extraction.get("beats")
        if not isinstance(beats, list):
            raise ValueError(f"work {extraction.get('work')!r} beats must be a list")
        for beat in beats:
            if beat.get("beat_type") not in ALL_BEAT_TYPES:
                raise ValueError(
                    f"work {extraction.get('work')!r} has invalid beat_type "
                    f"{beat.get('beat_type')!r}"
                )
            position = beat.get("normalized_position")
            if (
                not isinstance(position, (int, float))
                or not np.isfinite(position)
                or not 0.0 <= position <= 1.0
            ):
                raise ValueError(
                    f"work {extraction.get('work')!r} has invalid normalized beat position"
                )
    return summary, extractions, extraction_paths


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
                work_positions = [
                    beat["normalized_position"]
                    for beat in work.get("beats", [])
                    if beat["beat_type"] == bt
                ]
                if work_positions:
                    works_with_beat += 1
                    positions.extend(work_positions)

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
                work_positions = [
                    beat["normalized_position"]
                    for beat in work.get("beats", [])
                    if beat["beat_type"] == bt
                ]
                if work_positions:
                    works_with_beat += 1
                    positions.extend(work_positions)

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
            beats.append(
                {
                    "beat_type": bt,
                    "normalized_position": stats["mean_position"],
                    "description": f"Typical at {stats['mean_position']:.0%} "
                    f"(seen in {stats['frequency']:.0%} of works)",
                    "layer": "Surface",
                }
            )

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
) -> list[Path]:
    """Export beat templates as JSON consumable by the Rust BeatTemplate struct.

    Produces one JSON file per desire type, matching:
    {
        "source_cluster": "desire_type:Acquisition",
        "desire_type": "Acquisition",
        "beats": [
            {"beat_type": "...", "normalized_position": 0.15, "description": "...", "layer": "Surface"}
        ]
    }
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for desire_type in sorted(templates_by_desire):
        template = templates_by_desire[desire_type]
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
        _write_json(path, rust_template)
        written.append(path)
        print(
            f"Wrote {path.name}: {len(beats)} beats for {desire_type} "
            f"({template['n_works']} works)",
            file=sys.stderr,
        )
    return written


def materialize_templates(
    beats_dir: str | Path,
    output_path: str | Path,
    min_frequency: float = 0.3,
    pacing_clusters_path: str | Path | None = None,
    source_corpus_path: str | Path | None = None,
) -> dict:
    """Materialize runtime beat templates from a verified complete extraction stage."""
    beats_dir = Path(beats_dir)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    # The manifest is the success signal. A failed retry must not leave a
    # previous success record beside incomplete or incompatible outputs.
    (output_path / "manifest.json").unlink(missing_ok=True)
    if source_corpus_path is not None:
        source_corpus_path = Path(source_corpus_path)
        if not source_corpus_path.is_file():
            raise ValueError(f"source corpus file not found: {source_corpus_path}")
    summary, extractions, extraction_paths = _load_complete_extraction(beats_dir)
    if source_corpus_path is not None:
        source_corpus_sha256 = _sha256_file(source_corpus_path)
        if summary.get("source_corpus_sha256") != source_corpus_sha256:
            raise ValueError("complete extraction summary does not match the source corpus")
        for extraction in extractions:
            if extraction.get("source_corpus_sha256") != source_corpus_sha256:
                raise ValueError(
                    f"work {extraction.get('work')!r} does not match the source corpus"
                )
            if extraction.get("model") != summary["model"]:
                raise ValueError(
                    f"work {extraction.get('work')!r} does not match the source model"
                )

    by_desire = compute_templates_by_desire_type(extractions)
    selected = {
        desire_type: select_template_beats(template, min_frequency=min_frequency)
        for desire_type, template in by_desire.items()
    }
    if not any(selected.values()):
        raise ValueError("beat-template materialization produced no runtime beats")

    expected_runtime_names = {
        f"beat_template_{desire_type.lower()}.json"
        for desire_type, beats in selected.items()
        if beats
    }
    stale_runtime_names = {
        path.name for path in output_path.glob("beat_template_*.json")
    } - expected_runtime_names
    if stale_runtime_names:
        raise ValueError(
            "stale runtime beat templates must be removed before materialization: "
            + ", ".join(sorted(stale_runtime_names))
        )
    runtime_paths = export_for_rust(
        by_desire,
        output_path,
        min_frequency=min_frequency,
    )
    _write_json(output_path / "beat_analysis.json", {"by_desire_type": by_desire})

    analysis_outputs = [output_path / "beat_analysis.json"]
    if pacing_clusters_path is not None:
        pacing_clusters_path = Path(pacing_clusters_path)
        with open(pacing_clusters_path, "r", encoding="utf-8") as fh:
            pacing_data = json.load(fh)
        clusters = {
            entry["work"]: entry["cluster"]
            for entry in pacing_data.get("work_assignments", [])
        }
        by_cluster = compute_templates_by_pacing_cluster(extractions, clusters)
        cluster_path = output_path / "beat_templates_by_cluster.json"
        _write_json(cluster_path, by_cluster)
        analysis_outputs.append(cluster_path)

    output_files = sorted(runtime_paths, key=lambda path: path.name) + sorted(
        analysis_outputs, key=lambda path: path.name
    )
    input_files = [beats_dir / "_summary.json", *extraction_paths]
    failure_path = beats_dir / "_failures.json"
    if failure_path.exists():
        input_files.append(failure_path)
    if pacing_clusters_path is not None:
        input_files.append(pacing_clusters_path)
    if source_corpus_path is not None:
        input_files.append(source_corpus_path)
    manifest = {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "artifact": "hoot.beat_templates",
        "source_model": summary["model"],
        "parameters": {"min_frequency": min_frequency},
        "inputs": [
            {"name": path.name, "sha256": _sha256_file(path)}
            for path in sorted(input_files, key=lambda path: path.name)
        ],
        "outputs": [
            {"path": path.name, "sha256": _sha256_file(path)} for path in output_files
        ],
        "runtime_templates": [path.name for path in sorted(runtime_paths)],
    }
    _write_json(output_path / "manifest.json", manifest)
    return manifest
