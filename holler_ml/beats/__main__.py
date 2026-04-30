"""CLI for beat extraction and template computation.

Usage:
    python -m holler_ml.beats extract <corpus_json> <output_dir> [--model sonnet] [--works w1,w2]
    python -m holler_ml.beats templates <beats_dir> <output_dir> [--min-frequency 0.3]
    python -m holler_ml.beats templates <beats_dir> <output_dir> --pacing-clusters <clusters_json>
"""
from __future__ import annotations

import argparse
import json
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m holler_ml.beats",
        description="HOLLER beat extraction and template computation",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # extract
    extract_p = subparsers.add_parser(
        "extract",
        help="Extract beats from corpus works via Claude CLI",
    )
    extract_p.add_argument("input", help="Path to corpus_export.json")
    extract_p.add_argument("output", help="Output directory for per-work beat JSONs")
    extract_p.add_argument(
        "--model", default="opus",
        help="Claude model to use (default: opus)",
    )
    extract_p.add_argument(
        "--works", default=None,
        help="Comma-separated list of work names to process (default: all)",
    )
    extract_p.add_argument(
        "--workers", type=int, default=4,
        help="Number of parallel Claude calls (default: 4)",
    )

    # templates
    templates_p = subparsers.add_parser(
        "templates",
        help="Compute beat templates from extracted beats",
    )
    templates_p.add_argument("beats_dir", help="Directory with per-work beat JSONs")
    templates_p.add_argument("output", help="Output directory for templates")
    templates_p.add_argument(
        "--min-frequency", type=float, default=0.3,
        help="Minimum beat frequency to include in template (default: 0.3)",
    )
    templates_p.add_argument(
        "--pacing-clusters", default=None,
        help="Path to pacing_clusters.json for cluster-based templates",
    )

    args = parser.parse_args()

    if args.command == "extract":
        from holler_ml.beats.extractor import extract_all_beats

        works = args.works.split(",") if args.works else None
        extract_all_beats(
            args.input, args.output,
            model=args.model, works=works, max_workers=args.workers,
        )

    elif args.command == "templates":
        from holler_ml.beats.templates import (
            compute_templates_by_desire_type,
            compute_templates_by_pacing_cluster,
            export_for_rust,
            load_beat_extractions,
        )

        extractions = load_beat_extractions(args.beats_dir)
        if not extractions:
            print("ERROR: No beat extractions found.", file=sys.stderr)
            sys.exit(1)

        print(f"Loaded {len(extractions)} beat extractions.", file=sys.stderr)

        # Always compute by desire type
        by_desire = compute_templates_by_desire_type(extractions)
        print(f"\nTemplates by desire type:", file=sys.stderr)
        for dt, tmpl in by_desire.items():
            n_beats = len(tmpl["beats"])
            print(f"  {dt}: {tmpl['n_works']} works, {n_beats} beat types", file=sys.stderr)

        export_for_rust(by_desire, args.output, min_frequency=args.min_frequency)

        # Optionally compute by pacing cluster
        if args.pacing_clusters:
            with open(args.pacing_clusters, "r", encoding="utf-8") as f:
                pacing_data = json.load(f)

            # Extract work -> cluster mapping
            clusters = {}
            for entry in pacing_data.get("work_assignments", []):
                clusters[entry["work"]] = entry["cluster"]

            by_cluster = compute_templates_by_pacing_cluster(extractions, clusters)
            print(f"\nTemplates by pacing cluster:", file=sys.stderr)
            for cl, tmpl in by_cluster.items():
                n_beats = len(tmpl["beats"])
                print(
                    f"  Cluster {cl}: {tmpl['n_works']} works, {n_beats} beat types",
                    file=sys.stderr,
                )

            # Save cluster templates
            from pathlib import Path
            out = Path(args.output)
            with open(out / "beat_templates_by_cluster.json", "w") as f:
                json.dump(by_cluster, f, indent=2)
            print(f"Wrote beat_templates_by_cluster.json", file=sys.stderr)

        # Save full analysis
        from pathlib import Path
        out = Path(args.output)
        with open(out / "beat_analysis.json", "w") as f:
            json.dump({"by_desire_type": by_desire}, f, indent=2)
        print(f"Wrote beat_analysis.json", file=sys.stderr)


if __name__ == "__main__":
    main()
