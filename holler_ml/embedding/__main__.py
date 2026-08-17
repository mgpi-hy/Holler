"""CLI for verified, offline HOLLER semantic embedding."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from holler_ml.embedding.embedder import (
    EmbeddingError,
    artifacts_reusable,
    embed_paragraphs,
    save_embedding_artifacts,
)
from holler_ml.embedding.model_store import DEFAULT_LOCK_PATH, ModelStoreError, load_lock


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Embed paragraphs with HOLLER's pinned local SentenceTransformer"
    )
    parser.add_argument("input", type=Path, help="input JSON array of {id, text} objects")
    parser.add_argument("output_dir", type=Path, help="output artifact directory")
    parser.add_argument("--model-path", type=Path, help="explicit verified snapshot path")
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH, help="model lock TOML")
    parser.add_argument("--device", help="SentenceTransformer device, for example cpu or cuda")
    parser.add_argument(
        "--offline",
        action="store_true",
        default=True,
        help="assert local-only operation (the default; downloads use model_store fetch)",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="L2-normalize output embeddings (default: preserve model output)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="encode batch size")
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace stale or incomplete output artifacts",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.input.is_file():
        print(f"Error: {args.input} not found", file=sys.stderr)
        return 1
    try:
        paragraphs = json.loads(args.input.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error: cannot read {args.input}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(paragraphs, list):
        print("Error: embedding input must be a JSON array", file=sys.stderr)
        return 1

    try:
        lock = load_lock(args.lock)
        if not args.force and artifacts_reusable(
            args.output_dir,
            paragraphs,
            lock=lock,
            normalized=args.normalize,
        ):
            print(f"Reusing verified embedding artifacts in {args.output_dir}", file=sys.stderr)
            return 0

        print(f"Loaded {len(paragraphs)} paragraphs from {args.input}", file=sys.stderr)
        result = embed_paragraphs(
            paragraphs,
            batch_size=args.batch_size,
            model_path=args.model_path,
            device=args.device,
            offline=args.offline,
            normalize=args.normalize,
            lock_path=args.lock,
        )
        wrote = save_embedding_artifacts(
            result,
            paragraphs,
            args.output_dir,
            input_path=args.input,
            force=args.force,
        )
    except (EmbeddingError, ModelStoreError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    action = "Wrote" if wrote else "Reused"
    print(f"{action} embedding shape: {result.embeddings.shape}", file=sys.stderr)
    print(f"Truncated inputs: {result.truncation_count}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
