"""CLI for HOLLER pacing profile analyzer."""
from __future__ import annotations

import argparse
import json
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_serializable(data), fh, indent=2)
    print(f"Wrote {path}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m holler_ml.pacing",
        description="HOLLER pacing profile analyzer",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- profile ---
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
    profile_parser.add_argument(
        "--min-paragraphs",
        type=int,
        default=5,
        help="Skip works with fewer valid paragraphs than this (default: 5)",
    )
    profile_parser.add_argument(
        "--smoothing",
        type=float,
        default=0.1,
        help="Smoothing window as fraction of work length (default: 0.1)",
    )

    # --- cluster ---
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
    cluster_parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=3,
        help="HDBSCAN min_cluster_size (default: 3)",
    )
    cluster_parser.add_argument(
        "--n-components",
        type=int,
        default=5,
        help="UMAP output dimensionality (default: 5)",
    )

    args = parser.parse_args()

    # -----------------------------------------------------------------------
    if args.command == "profile":
        input_path = Path(args.input)
        output_dir = Path(args.output)

        if not input_path.exists():
            print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
            sys.exit(1)

        try:
            with open(input_path, "r", encoding="utf-8") as fh:
                records = json.load(fh)
        except json.JSONDecodeError as exc:
            print(f"ERROR: Failed to parse input JSON: {exc}", file=sys.stderr)
            sys.exit(1)

        if not isinstance(records, list):
            print("ERROR: Input JSON must be an array.", file=sys.stderr)
            sys.exit(1)

        print(
            f"Computing pacing curves for {len(records)} paragraphs...",
            file=sys.stderr,
        )

        from holler_ml.pacing.profiler import compute_pacing_curves, summarize_curves

        curves = compute_pacing_curves(
            records,
            smoothing_window=args.smoothing,
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        # Write per-work curve files
        for work_name, work_data in curves.items():
            safe_name = work_name.replace("/", "_").replace("\\", "_")
            _write_json(output_dir / f"{safe_name}.json", work_data)

        # Write summary
        summary = summarize_curves(curves)
        _write_json(output_dir / "_summary.json", summary)

        # Write index of all works
        index = {"works": sorted(curves.keys()), "n_works": len(curves)}
        _write_json(output_dir / "_index.json", index)

        print(
            f"Done. Pacing curves for {len(curves)} works written to {output_dir}",
            file=sys.stderr,
        )

    # -----------------------------------------------------------------------
    elif args.command == "cluster":
        curves_dir = Path(args.curves_dir)
        output_dir = Path(args.output)

        if not curves_dir.exists():
            print(f"ERROR: curves_dir not found: {curves_dir}", file=sys.stderr)
            sys.exit(1)

        # Load index
        index_path = curves_dir / "_index.json"
        if not index_path.exists():
            print(
                f"ERROR: No _index.json in {curves_dir}. Run 'profile' first.",
                file=sys.stderr,
            )
            sys.exit(1)

        with open(index_path, "r", encoding="utf-8") as fh:
            index = json.load(fh)

        work_names_in_index = index.get("works", [])
        if not work_names_in_index:
            print("ERROR: No works found in _index.json.", file=sys.stderr)
            sys.exit(1)

        print(
            f"Loading pacing curves for {len(work_names_in_index)} works...",
            file=sys.stderr,
        )

        # Load per-work JSONs
        work_curves: dict = {}
        for work_name in work_names_in_index:
            safe_name = work_name.replace("/", "_").replace("\\", "_")
            work_path = curves_dir / f"{safe_name}.json"
            if not work_path.exists():
                print(f"WARNING: Missing curve file for '{work_name}', skipping.", file=sys.stderr)
                continue
            with open(work_path, "r", encoding="utf-8") as fh:
                work_curves[work_name] = json.load(fh)

        print(f"Loaded {len(work_curves)} works.", file=sys.stderr)

        from holler_ml.pacing.clustering import (
            resample_curves,
            cluster_pacing_shapes,
            compute_cluster_templates,
        )

        work_names_list, feature_matrix = resample_curves(work_curves)

        if len(work_names_list) == 0:
            print("ERROR: No works available for clustering.", file=sys.stderr)
            sys.exit(1)

        result = cluster_pacing_shapes(
            work_names_list,
            feature_matrix,
            min_cluster_size=args.min_cluster_size,
            n_components=args.n_components,
        )

        # Compute cluster templates
        templates = compute_cluster_templates(
            work_curves,
            result["work_assignments"],
        )
        result["cluster_templates"] = templates

        output_dir.mkdir(parents=True, exist_ok=True)

        _write_json(output_dir / "pacing_clusters.json", result)

        print(
            f"Done. {result['n_clusters']} pacing clusters written to {output_dir}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
