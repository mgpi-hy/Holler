"""CLI for HOLLER AI text detection.

Usage:
    python -m holler_ml.detection detect <input.json> <output.json> [--pangram-key KEY] [--gptzero-key KEY]
    python -m holler_ml.detection summary <detection_results.json>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="AI text detection via Pangram and GPTZero"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- detect ---
    detect_parser = subparsers.add_parser(
        "detect",
        help="Run detection on a JSON array of {id, text} paragraphs",
    )
    detect_parser.add_argument("input", type=Path, help="Input JSON file")
    detect_parser.add_argument("output", type=Path, help="Output JSON file")
    detect_parser.add_argument(
        "--pangram-key",
        default=None,
        help="Pangram API key (or set PANGRAM_API_KEY env var)",
    )
    detect_parser.add_argument(
        "--gptzero-key",
        default=None,
        help="GPTZero API key (or set GPTZERO_API_KEY env var)",
    )

    # --- summary ---
    summary_parser = subparsers.add_parser(
        "summary",
        help="Print aggregate stats from a detection results JSON",
    )
    summary_parser.add_argument("results", type=Path, help="Detection results JSON file")

    args = parser.parse_args()

    if args.command == "detect":
        _run_detect(args)
    elif args.command == "summary":
        _run_summary(args)


def _run_detect(args):
    from holler_ml.detection.detector import (
        GPTZeroDetector,
        MultiDetector,
        PangramDetector,
    )

    if not args.input.exists():
        print(f"Error: {args.input} not found", file=sys.stderr)
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        paragraphs = json.load(f)

    if not isinstance(paragraphs, list):
        print("Error: input must be a JSON array", file=sys.stderr)
        sys.exit(1)

    # Build detector list from available keys
    detectors = []

    pangram_key = args.pangram_key or os.environ.get("PANGRAM_API_KEY")
    if pangram_key:
        detectors.append(PangramDetector(pangram_key))
        print("Using Pangram detector.", file=sys.stderr)
    else:
        print(
            "No Pangram API key; skipping (set PANGRAM_API_KEY or --pangram-key).",
            file=sys.stderr,
        )

    gptzero_key = args.gptzero_key or os.environ.get("GPTZERO_API_KEY")
    if gptzero_key:
        detectors.append(GPTZeroDetector(gptzero_key))
        print("Using GPTZero detector.", file=sys.stderr)
    else:
        print(
            "No GPTZero API key; skipping (set GPTZERO_API_KEY or --gptzero-key).",
            file=sys.stderr,
        )

    if not detectors:
        print(
            "Error: no detectors available. Provide at least one API key.",
            file=sys.stderr,
        )
        sys.exit(1)

    multi = MultiDetector(detectors)
    paragraph_results = multi.detect_paragraphs(paragraphs)
    summary = multi.aggregate_scores(paragraph_results)

    output = {
        "paragraphs": paragraph_results,
        "summary": summary,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nWrote results to {args.output}", file=sys.stderr)
    _print_summary(summary)


def _run_summary(args):
    if not args.results.exists():
        print(f"Error: {args.results} not found", file=sys.stderr)
        sys.exit(1)

    with open(args.results, encoding="utf-8") as f:
        data = json.load(f)

    summary = data.get("summary", {})
    if not summary:
        # Maybe the file is just a list of paragraph results; recompute
        from holler_ml.detection.detector import MultiDetector

        multi = MultiDetector([])
        summary = multi.aggregate_scores(data if isinstance(data, list) else [])

    _print_summary(summary)


def _print_summary(summary: dict):
    if not summary:
        print("No detection results to summarize.")
        return

    print("\nDetection Summary")
    print("-" * 40)
    for detector_name, stats in summary.items():
        print(f"  {detector_name}:")
        print(f"    mean score:       {stats['mean_score']:.3f}")
        print(f"    max score:        {stats['max_score']:.3f}")
        print(f"    AI detection rate: {stats['ai_detection_rate']:.1%}")
        print(f"    total checked:    {stats['total_checked']}")
    print()


if __name__ == "__main__":
    main()
