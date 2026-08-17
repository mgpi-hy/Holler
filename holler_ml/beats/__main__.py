"""CLI for beat extraction and template computation.

Usage:
    python -m holler_ml.beats extract <corpus_json> <output_dir> [--model sonnet] [--works w1,w2]
    python -m holler_ml.beats templates <beats_dir> <output_dir> [--min-frequency 0.3]
    python -m holler_ml.beats templates <beats_dir> <output_dir> --pacing-clusters <clusters_json>
    python -m holler_ml.beats run <corpus_json> <output_dir> [--model opus]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from holler_ml.beats.extractor import DEFAULT_BEAT_MODEL


def run_pipeline(
    corpus_path: str | Path,
    output_dir: str | Path,
    *,
    model: str = DEFAULT_BEAT_MODEL,
    works: list[str] | None = None,
    max_workers: int = 1,
    min_frequency: float = 0.3,
    pacing_clusters_path: str | Path | None = None,
) -> dict:
    """Extract beats and materialize runtime templates in one fail-closed stage."""
    corpus_path = Path(corpus_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").unlink(missing_ok=True)

    from holler_ml.beats.extractor import extract_all_beats
    from holler_ml.beats.templates import materialize_templates

    extract_all_beats(
        corpus_path,
        output_dir,
        model=model,
        works=works,
        max_workers=max_workers,
        allow_partial=False,
    )
    return materialize_templates(
        output_dir,
        output_dir,
        min_frequency=min_frequency,
        pacing_clusters_path=pacing_clusters_path,
        source_corpus_path=corpus_path,
    )


def _add_extraction_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=DEFAULT_BEAT_MODEL,
        help=f"Claude model to use (default: {DEFAULT_BEAT_MODEL})",
    )
    parser.add_argument(
        "--works",
        default=None,
        help="Comma-separated list of work names to process (default: all)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel Claude calls (default: 4)",
    )


def _add_template_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-frequency",
        type=float,
        default=0.3,
        help="Minimum beat frequency to include in template (default: 0.3)",
    )
    parser.add_argument(
        "--pacing-clusters",
        default=None,
        help="Path to pacing_clusters.json for cluster-based templates",
    )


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
    _add_extraction_options(extract_p)
    extract_p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Acknowledge extraction failures and write a non-materializable partial summary",
    )

    # templates
    templates_p = subparsers.add_parser(
        "templates",
        help="Compute beat templates from extracted beats",
    )
    templates_p.add_argument("beats_dir", help="Directory with per-work beat JSONs")
    templates_p.add_argument("output", help="Output directory for templates")
    _add_template_options(templates_p)

    run_p = subparsers.add_parser(
        "run",
        help="Extract beats and materialize runtime templates",
    )
    run_p.add_argument("input", help="Path to corpus_export.json")
    run_p.add_argument("output", help="Output directory for extraction and templates")
    _add_extraction_options(run_p)
    _add_template_options(run_p)

    args = parser.parse_args()

    try:
        if args.command == "extract":
            from holler_ml.beats.extractor import extract_all_beats

            works = args.works.split(",") if args.works else None
            extract_all_beats(
                args.input,
                args.output,
                model=args.model,
                works=works,
                max_workers=args.workers,
                allow_partial=args.allow_partial,
            )
        elif args.command == "templates":
            from holler_ml.beats.templates import materialize_templates

            manifest = materialize_templates(
                args.beats_dir,
                args.output,
                min_frequency=args.min_frequency,
                pacing_clusters_path=args.pacing_clusters,
            )
            print(
                f"Materialized {len(manifest['runtime_templates'])} "
                "runtime beat templates.",
                file=sys.stderr,
            )
        else:
            works = args.works.split(",") if args.works else None
            manifest = run_pipeline(
                args.input,
                args.output,
                model=args.model,
                works=works,
                max_workers=args.workers,
                min_frequency=args.min_frequency,
                pacing_clusters_path=args.pacing_clusters,
            )
            print(
                f"Extracted and materialized {len(manifest['runtime_templates'])} "
                "runtime beat templates.",
                file=sys.stderr,
            )
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
