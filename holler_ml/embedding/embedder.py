"""Semantic embedding via sentence-transformers.

Supports multiple models:
  - all-MiniLM-L6-v2: 22M params, 384d, fast on CPU
  - nomic-ai/nomic-embed-text-v1.5: 137M params, 768d, higher quality
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


# Model configuration
DEFAULT_MODEL = os.environ.get(
    "HOLLER_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Model name -> output dimension
MODEL_DIMS = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "nomic-ai/nomic-embed-text-v1.5": 768,
}

# Models that need clustering: prefix
PREFIXED_MODELS = {"nomic-ai/nomic-embed-text-v1.5"}

# Lazy model loading
_model = None
_model_name = None

def _get_model(model_name: str | None = None):
    """Load embedding model, cached after first call."""
    global _model, _model_name
    name = model_name or DEFAULT_MODEL
    if _model is not None and _model_name == name:
        return _model
    print(f"Loading {name}...", file=sys.stderr)
    from sentence_transformers import SentenceTransformer
    kwargs = {}
    if "nomic" in name:
        kwargs["trust_remote_code"] = True
    _model = SentenceTransformer(name, **kwargs)
    _model_name = name
    print("Model loaded.", file=sys.stderr)
    return _model


def _get_dim(model_name: str | None = None) -> int:
    name = model_name or DEFAULT_MODEL
    return MODEL_DIMS.get(name, 384)


def embed_paragraphs(
    paragraphs: list[dict[str, str]],
    batch_size: int = 32,
    model_name: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Embed paragraphs using the configured model.

    Args:
        paragraphs: List of {"id": "...", "text": "..."} dicts
        batch_size: Batch size for encoding
        model_name: Override model (default: HOLLER_EMBED_MODEL env or MiniLM)

    Returns:
        Tuple of (embeddings array [N, dim], list of IDs)
    """
    name = model_name or DEFAULT_MODEL
    dim = _get_dim(name)

    if not paragraphs:
        return np.empty((0, dim), dtype=np.float32), []

    model = _get_model(name)

    ids = [p["id"] for p in paragraphs]
    # Nomic v1.5 uses task-specific prefixes. "clustering: " optimizes
    # embeddings for linear separability in clustering tasks.
    if name in PREFIXED_MODELS:
        texts = [f"clustering: {p['text']}" for p in paragraphs]
    else:
        texts = [p["text"] for p in paragraphs]

    print(f"Embedding {len(texts)} paragraphs...", file=sys.stderr)
    start = time.time()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    elapsed = time.time() - start
    print(f"Done. {len(texts)} paragraphs in {elapsed:.1f}s", file=sys.stderr)

    return embeddings.astype(np.float32), ids


def save_embeddings(
    embeddings: np.ndarray,
    ids: list[str],
    output_dir: str | Path,
) -> None:
    """Save embeddings and IDs to output directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    emb_path = output_dir / "embeddings.npy"
    ids_path = output_dir / "ids.json"

    np.save(emb_path, embeddings)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(ids, f)

    size_mb = emb_path.stat().st_size / (1024 * 1024)
    print(f"Saved: {emb_path} ({size_mb:.1f} MB)", file=sys.stderr)
    print(f"Saved: {ids_path} ({len(ids)} IDs)", file=sys.stderr)
