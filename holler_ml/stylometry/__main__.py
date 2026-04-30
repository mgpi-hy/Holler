from __future__ import annotations

import argparse
import json
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m holler_ml.stylometry",
        description="HOLLER stylometric feature extractor",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analyze paragraphs from input JSON and write feature vectors to output JSON.",
    )
    analyze_parser.add_argument(
        "input",
        help='Path to input JSON file: array of {"id": "...", "text": "..."}',
    )
    analyze_parser.add_argument(
        "output",
        help='Path to output JSON file: array of {"id": "...", "features": [...], "feature_names": [...]}',
    )
    analyze_parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Number of paragraphs to process per batch (default: 50)",
    )

    args = parser.parse_args()

    if args.command == "analyze":
        # Read input
        try:
            with open(args.input, "r", encoding="utf-8") as fh:
                paragraphs = json.load(fh)
        except FileNotFoundError:
            print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
            sys.exit(1)
        except json.JSONDecodeError as exc:
            print(f"ERROR: Failed to parse input JSON: {exc}", file=sys.stderr)
            sys.exit(1)

        if not isinstance(paragraphs, list):
            print("ERROR: Input JSON must be an array.", file=sys.stderr)
            sys.exit(1)

        # Validate each entry has required fields
        for i, para in enumerate(paragraphs):
            if not isinstance(para, dict) or "id" not in para or "text" not in para:
                print(
                    f"ERROR: Entry {i} missing 'id' or 'text' field.",
                    file=sys.stderr,
                )
                sys.exit(1)

        print(
            f"Starting analysis of {len(paragraphs)} paragraphs...",
            file=sys.stderr,
        )

        from holler_ml.stylometry.analyzer import analyze_paragraphs

        results = analyze_paragraphs(paragraphs, batch_size=args.batch_size)

        # Write output
        try:
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=2)
        except OSError as exc:
            print(f"ERROR: Failed to write output: {exc}", file=sys.stderr)
            sys.exit(1)

        print(
            f"Done. {len(results)} paragraphs written to {args.output}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
