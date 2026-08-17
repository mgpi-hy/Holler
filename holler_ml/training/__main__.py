"""Noninteractive CLI for canonical HOOT mirrored data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from holler_ml.training.compiler import CompilerConfig, assemble_run
from holler_ml.training.quality import (
    LocalSemanticScorer,
    QualityConfig,
    validate_run,
)
from holler_ml.training.review import apply_reviews, export_review_sample
from holler_ml.training.split import (
    SplitConfig,
    assign_grouped_splits,
    read_records,
    write_jsonl_atomic,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m holler_ml.training",
        description="Split, validate, review, and assemble canonical HOOT training data",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    split = subparsers.add_parser(
        "split", help="materialize deterministic work-grouped corpus splits"
    )
    split.add_argument("input", type=Path)
    split.add_argument("output", type=Path)
    split.add_argument("--seed", default="hoot-split-v1")
    split.add_argument("--train-fraction", type=float, default=0.8)
    split.add_argument("--validation-fraction", type=float, default=0.1)
    split.add_argument("--near-duplicate-threshold", type=float, default=0.85)
    split.add_argument("--shingle-size", type=int, default=5)
    split.add_argument("--candidate-keys", type=int, default=8)

    validate = subparsers.add_parser("validate", help="apply deterministic quality gates")
    validate.add_argument("--run", type=Path, required=True)
    validate.add_argument("--split-manifest", type=Path)
    validate.add_argument("--strict", action="store_true")
    validate.add_argument("--dry-run", action="store_true")
    validate.add_argument("--require-human-review", action="store_true")
    validate.add_argument("--min-words", type=int, default=5)
    validate.add_argument("--min-length-ratio", type=float, default=0.50)
    validate.add_argument("--max-length-ratio", type=float, default=1.80)
    validate.add_argument("--max-lexical-overlap", type=float, default=0.92)
    validate.add_argument("--near-contamination-threshold", type=float, default=0.85)
    validate.add_argument("--calibration", type=Path)
    semantic = validate.add_mutually_exclusive_group()
    semantic.add_argument("--semantic-min", type=float, default=0.70)
    semantic.add_argument(
        "--no-semantic",
        action="store_true",
        help="explicitly disable the default calibrated local semantic gate",
    )
    validate.add_argument("--model-path", type=Path)
    validate.add_argument("--model-lock", type=Path)
    validate.add_argument("--device")
    validate.add_argument(
        "--register-profiles",
        type=Path,
        help="train-derived register_profiles.json used for the mandatory HOOT style-delta gate",
    )
    validate.add_argument(
        "--minimum-stylometric-delta",
        type=float,
        default=0.0,
        help="required positive reduction in normalized distance to the register profile",
    )

    review_sample = subparsers.add_parser(
        "review-sample", help="export a deterministic pair-ID-keyed review CSV"
    )
    review_sample.add_argument("--run", type=Path, required=True)
    review_sample.add_argument("--output", type=Path, required=True)
    review_sample.add_argument("--split-manifest", type=Path)
    review_sample.add_argument("--sample-size", type=int, default=50)
    review_sample.add_argument("--seed", default="hoot-review-v1")

    apply_review = subparsers.add_parser(
        "apply-review", help="atomically import review decisions by pair_id"
    )
    apply_review.add_argument("--run", type=Path, required=True)
    apply_review.add_argument("--input", type=Path, required=True)

    assemble = subparsers.add_parser(
        "assemble", help="compile accepted human targets to deterministic provider JSONL"
    )
    assemble.add_argument("--run", type=Path, required=True)
    assemble.add_argument("--output", type=Path)
    assemble.add_argument("--split-manifest", type=Path)
    assemble.add_argument("--minimum-examples", type=int, default=10)
    assemble.add_argument("--require-human-review", action="store_true")
    assemble.add_argument("--allow-statutory-exception", action="store_true")
    assemble.add_argument("--strict", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "split":
            config = SplitConfig(
                seed=args.seed,
                train_fraction=args.train_fraction,
                validation_fraction=args.validation_fraction,
                near_duplicate_threshold=args.near_duplicate_threshold,
                shingle_size=args.shingle_size,
                candidate_keys=args.candidate_keys,
            )
            rows = assign_grouped_splits(read_records(args.input), config)
            write_jsonl_atomic(args.output, rows)
            print(f"materialized {len(rows)} split row(s) to {args.output}")
            return 0
        if args.command == "validate":
            config_options = {
                "min_words": args.min_words,
                "min_length_ratio": args.min_length_ratio,
                "max_length_ratio": args.max_length_ratio,
                "max_lexical_overlap": args.max_lexical_overlap,
                "semantic_min_similarity": None if args.no_semantic else args.semantic_min,
                "near_contamination_threshold": args.near_contamination_threshold,
                "disable_semantic": args.no_semantic,
                "require_human_review": args.require_human_review,
                "register_profiles_path": args.register_profiles,
                "minimum_stylometric_delta": (
                    args.minimum_stylometric_delta
                    if args.register_profiles is not None
                    else None
                ),
            }
            if args.calibration is not None:
                config_options["calibration_path"] = args.calibration
            if args.model_lock is not None:
                config_options["model_lock_path"] = args.model_lock
            config = QualityConfig(
                **config_options,
            )
            scorer = None
            if not args.no_semantic:
                scorer = LocalSemanticScorer(
                    model_path=args.model_path,
                    lock_path=args.model_lock,
                    device=args.device,
                )
            summary = validate_run(
                args.run,
                config,
                split_manifest=args.split_manifest,
                semantic_scorer=scorer,
                strict=args.strict,
                write=not args.dry_run,
            )
            print(json.dumps(summary.__dict__, default=str, sort_keys=True))
            return 0
        if args.command == "review-sample":
            count = export_review_sample(
                args.run,
                args.output,
                sample_size=args.sample_size,
                seed=args.seed,
                split_manifest=args.split_manifest,
            )
            print(f"exported {count} pair-ID-keyed review row(s) to {args.output}")
            return 0
        if args.command == "apply-review":
            summary = apply_reviews(args.run, args.input)
            print(json.dumps(summary.__dict__, sort_keys=True))
            return 0
        if args.command == "assemble":
            summary = assemble_run(
                args.run,
                CompilerConfig(
                    minimum_examples_per_register=args.minimum_examples,
                    require_human_review=args.require_human_review,
                    allow_statutory_exception=args.allow_statutory_exception,
                ),
                split_manifest=args.split_manifest,
                output_dir=args.output,
                strict=args.strict,
            )
            print(json.dumps(summary.__dict__, default=str, sort_keys=True))
            return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
