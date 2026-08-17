"""CLI for HOLLER pacing profile analyzer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def _to_serializable(obj):
    """Recursively convert numpy types to Python-native for JSON serialization."""
    import numpy as np

    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return [_to_serializable(v) for v in obj]
    return obj


def _write_json(path: Path, data) -> None:
    """Write JSON atomically so a failed stage cannot leave a partial artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as fh:
            json.dump(_to_serializable(data), fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Wrote {path}", file=sys.stderr)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_work_name(work_name: str) -> str:
    return work_name.replace("/", "_").replace("\\", "_")


def _load_stylometry(input_path: Path) -> list[dict]:
    if not input_path.exists():
        raise FileNotFoundError(f"input file not found: {input_path}")
    with open(input_path, "r", encoding="utf-8") as fh:
        records = json.load(fh)
    if not isinstance(records, list):
        raise ValueError("input JSON must be an array")
    return records


def _profile_curves(
    input_path: Path,
    output_dir: Path,
    *,
    min_paragraphs: int,
    smoothing: float,
) -> tuple[dict[str, dict], list[Path]]:
    from holler_ml.pacing.profiler import compute_pacing_curves, summarize_curves

    records = _load_stylometry(input_path)
    print(
        f"Computing pacing curves for {len(records)} paragraphs...",
        file=sys.stderr,
    )
    curves = compute_pacing_curves(
        records,
        smoothing_window=smoothing,
        min_paragraphs=min_paragraphs,
    )
    if not curves:
        raise ValueError("pacing profiling produced no eligible works")

    output_dir.mkdir(parents=True, exist_ok=True)
    safe_names = [_safe_work_name(work_name) for work_name in curves]
    if len(safe_names) != len(set(safe_names)):
        raise ValueError("work names collide after filesystem-safe normalization")
    prior_index_path = output_dir / "_index.json"
    if prior_index_path.exists():
        with open(prior_index_path, "r", encoding="utf-8") as fh:
            prior_index = json.load(fh)
        prior_works = prior_index.get("works", [])
        if isinstance(prior_works, list):
            expected_names = {f"{name}.json" for name in safe_names}
            stale_names = {
                f"{_safe_work_name(name)}.json"
                for name in prior_works
                if isinstance(name, str)
            } - expected_names
            existing_stale = sorted(
                name for name in stale_names if (output_dir / name).exists()
            )
            if existing_stale:
                raise ValueError(
                    "stale pacing curve files must be removed before profiling: "
                    + ", ".join(existing_stale)
                )
    curve_paths: list[Path] = []
    for work_name in sorted(curves):
        path = output_dir / f"{_safe_work_name(work_name)}.json"
        _write_json(path, curves[work_name])
        curve_paths.append(path)

    summary_path = output_dir / "_summary.json"
    index_path = output_dir / "_index.json"
    _write_json(summary_path, summarize_curves(curves))
    _write_json(index_path, {"works": sorted(curves), "n_works": len(curves)})
    return curves, [*curve_paths, summary_path, index_path]


def _load_curves(curves_dir: Path) -> tuple[dict[str, dict], list[Path]]:
    if not curves_dir.exists():
        raise FileNotFoundError(f"curves_dir not found: {curves_dir}")
    index_path = curves_dir / "_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"no _index.json in {curves_dir}; run 'profile' first")
    with open(index_path, "r", encoding="utf-8") as fh:
        index = json.load(fh)
    work_names = index.get("works", [])
    if not isinstance(work_names, list) or not work_names:
        raise ValueError("no works found in _index.json")
    if any(not isinstance(name, str) or not name for name in work_names):
        raise ValueError("_index.json works must be non-empty strings")
    if work_names != sorted(set(work_names)):
        raise ValueError("_index.json works must be unique and sorted")

    work_curves: dict[str, dict] = {}
    curve_paths: list[Path] = []
    for work_name in work_names:
        work_path = curves_dir / f"{_safe_work_name(work_name)}.json"
        if not work_path.exists():
            raise FileNotFoundError(f"missing curve file for {work_name!r}: {work_path}")
        with open(work_path, "r", encoding="utf-8") as fh:
            work_curves[work_name] = json.load(fh)
        curve_paths.append(work_path)
    return work_curves, [index_path, *curve_paths]


def _materialize_clusters(
    work_curves: dict[str, dict],
    output_dir: Path,
    *,
    min_cluster_size: int,
    n_components: int,
) -> tuple[dict, list[Path], list[dict]]:
    from holler_ml.pacing.clustering import (
        build_rust_pacing_profile,
        cluster_pacing_shapes,
        compute_cluster_templates,
        resample_curves,
    )

    work_names, feature_matrix = resample_curves(work_curves)
    if not work_names:
        raise ValueError("no works available for clustering")
    result = cluster_pacing_shapes(
        work_names,
        feature_matrix,
        min_cluster_size=min_cluster_size,
        n_components=n_components,
    )
    templates = compute_cluster_templates(work_curves, result["work_assignments"])
    if not templates:
        raise ValueError("pacing clustering produced no runtime templates")
    result["cluster_templates"] = templates

    expected_profile_names = {
        f"pacing_profile_cluster_{cluster_id}.json" for cluster_id in templates
    }
    stale_profile_names = {
        path.name for path in output_dir.glob("pacing_profile_cluster_*.json")
    } - expected_profile_names
    if stale_profile_names:
        raise ValueError(
            "stale runtime pacing profiles must be removed before materialization: "
            + ", ".join(sorted(stale_profile_names))
        )

    runtime_profiles: list[dict] = []
    profile_paths: list[Path] = []
    for cluster_id in sorted(templates, key=lambda value: int(value)):
        profile = build_rust_pacing_profile(cluster_id, templates[cluster_id])
        filename = f"pacing_profile_cluster_{cluster_id}.json"
        path = output_dir / filename
        _write_json(path, profile)
        profile_paths.append(path)
        runtime_profiles.append(
            {
                "cluster": cluster_id,
                "source_cluster": profile["source_cluster"],
                "path": filename,
            }
        )
    result["runtime_profiles"] = runtime_profiles
    clusters_path = output_dir / "pacing_clusters.json"
    _write_json(clusters_path, result)
    return result, [clusters_path, *profile_paths], runtime_profiles


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    min_paragraphs: int = 5,
    smoothing: float = 0.1,
    min_cluster_size: int = 3,
    n_components: int = 5,
) -> dict:
    """Profile, cluster, and materialize runtime pacing JSON in one stage."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.unlink(missing_ok=True)

    curves, profile_outputs = _profile_curves(
        input_path,
        output_dir,
        min_paragraphs=min_paragraphs,
        smoothing=smoothing,
    )
    result, cluster_outputs, runtime_profiles = _materialize_clusters(
        curves,
        output_dir,
        min_cluster_size=min_cluster_size,
        n_components=n_components,
    )

    from holler_ml.schema import HOLLER_ML_SCHEMA_VERSION

    outputs = sorted([*profile_outputs, *cluster_outputs], key=lambda path: path.name)
    manifest = {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "artifact": "hoot.pacing",
        "parameters": {
            "min_paragraphs": min_paragraphs,
            "smoothing": smoothing,
            "min_cluster_size": min_cluster_size,
            "n_components": n_components,
        },
        "inputs": [{"name": input_path.name, "sha256": _sha256_file(input_path)}],
        "outputs": [
            {"path": path.name, "sha256": _sha256_file(path)} for path in outputs
        ],
        "fit": result["fit_state"],
        "runtime_profiles": runtime_profiles,
    }
    _write_json(manifest_path, manifest)
    return manifest


def cluster_pipeline(
    curves_dir: str | Path,
    output_dir: str | Path,
    *,
    min_cluster_size: int = 3,
    n_components: int = 5,
) -> dict:
    """Cluster precomputed curves and materialize individual runtime profiles."""
    curves_dir = Path(curves_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.unlink(missing_ok=True)

    work_curves, input_paths = _load_curves(curves_dir)
    result, output_paths, runtime_profiles = _materialize_clusters(
        work_curves,
        output_dir,
        min_cluster_size=min_cluster_size,
        n_components=n_components,
    )

    from holler_ml.schema import HOLLER_ML_SCHEMA_VERSION

    manifest = {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "artifact": "hoot.pacing",
        "parameters": {
            "min_cluster_size": min_cluster_size,
            "n_components": n_components,
        },
        "inputs": [
            {"name": path.name, "sha256": _sha256_file(path)}
            for path in input_paths
        ],
        "outputs": [
            {"path": path.name, "sha256": _sha256_file(path)}
            for path in sorted(output_paths, key=lambda path: path.name)
        ],
        "fit": result["fit_state"],
        "runtime_profiles": runtime_profiles,
    }
    _write_json(manifest_path, manifest)
    return manifest


def _add_profile_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-paragraphs",
        type=int,
        default=5,
        help="Skip works with fewer valid paragraphs than this (default: 5)",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.1,
        help="Smoothing window as fraction of work length (default: 0.1)",
    )


def _add_cluster_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=3,
        help="HDBSCAN min_cluster_size (default: 3)",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=5,
        help="UMAP output dimensionality (default: 5)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m holler_ml.pacing",
        description="HOLLER pacing profile analyzer",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    profile_parser = subparsers.add_parser(
        "profile",
        help="Compute pacing curves from stylometry JSON",
    )
    profile_parser.add_argument(
        "input",
        help="Path to stylometry JSON (output of python -m holler_ml.stylometry analyze)",
    )
    profile_parser.add_argument(
        "output",
        help="Path to output directory",
    )
    _add_profile_options(profile_parser)

    cluster_parser = subparsers.add_parser(
        "cluster",
        help="Cluster works by pacing shape",
    )
    cluster_parser.add_argument(
        "curves_dir",
        help="Directory containing pacing curve JSONs (output of 'profile')",
    )
    cluster_parser.add_argument(
        "output",
        help="Path to output directory",
    )
    _add_cluster_options(cluster_parser)

    run_parser = subparsers.add_parser(
        "run",
        help="Profile, cluster, and materialize runtime pacing profiles",
    )
    run_parser.add_argument(
        "input",
        help="Path to stylometry JSON (output of python -m holler_ml.stylometry analyze)",
    )
    run_parser.add_argument("output", help="Path to output directory")
    _add_profile_options(run_parser)
    _add_cluster_options(run_parser)

    args = parser.parse_args()
    try:
        if args.command == "profile":
            curves, _outputs = _profile_curves(
                Path(args.input),
                Path(args.output),
                min_paragraphs=args.min_paragraphs,
                smoothing=args.smoothing,
            )
            print(
                f"Done. Pacing curves for {len(curves)} works written to {args.output}",
                file=sys.stderr,
            )
        elif args.command == "cluster":
            manifest = cluster_pipeline(
                args.curves_dir,
                args.output,
                min_cluster_size=args.min_cluster_size,
                n_components=args.n_components,
            )
            print(
                f"Done. {len(manifest['runtime_profiles'])} pacing profiles "
                f"written to {args.output}",
                file=sys.stderr,
            )
        else:
            manifest = run_pipeline(
                args.input,
                args.output,
                min_paragraphs=args.min_paragraphs,
                smoothing=args.smoothing,
                min_cluster_size=args.min_cluster_size,
                n_components=args.n_components,
            )
            print(
                f"Done. {len(manifest['runtime_profiles'])} pacing profiles "
                f"written to {args.output}",
                file=sys.stderr,
            )
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
