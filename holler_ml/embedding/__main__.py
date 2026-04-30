"""CLI for HOLLER semantic embedding."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Embed paragraphs using sentence-transformers (default: MiniLM)"
    )
    parser.add_argument("input", type=Path, help="Input JSON file")
    parser.add_argument("output_dir", type=Path, help="Output directory")
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size (default: 32)"
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: {args.input} not found", file=sys.stderr)
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        paragraphs = json.load(f)

    print(f"Loaded {len(paragraphs)} paragraphs from {args.input}", file=sys.stderr)

    from holler_ml.embedding.embedder import embed_paragraphs, save_embeddings

    embeddings, ids = embed_paragraphs(paragraphs, batch_size=args.batch_size)
    save_embeddings(embeddings, ids, args.output_dir)

    print(f"\nEmbedding shape: {embeddings.shape}", file=sys.stderr)
    print(f"Dimensions: {embeddings.shape[1]}", file=sys.stderr)


if __name__ == "__main__":
    main()
