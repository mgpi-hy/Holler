"""Verified, offline semantic embedding for the HOOT pipeline."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from holler_ml.embedding.model_store import (
    DEFAULT_LOCK_PATH,
    ModelLock,
    ModelStoreError,
    load_lock,
    resolve,
)


class EmbeddingError(RuntimeError):
    """Embedding input, model, or output violates the locked contract."""


@dataclass(frozen=True)
class EmbeddingResult:
    """Vectors plus the provenance needed to write a self-describing run."""

    embeddings: np.ndarray
    ids: list[str]
    truncation_count: int
    model_path: Path
    model_lock: ModelLock
    normalized: bool
    device: str
    batch_size: int

    def __iter__(self) -> Iterator[np.ndarray | list[str]]:
        """Retain two-value unpacking compatibility with the original API."""
        yield self.embeddings
        yield self.ids


_model: Any | None = None
_model_cache_key: tuple[str, str | None, str] | None = None


def _get_model(
    model_path: str | Path | None = None,
    *,
    device: str | None = None,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
):
    """Load only a verified local SentenceTransformer snapshot."""
    global _model, _model_cache_key
    snapshot = resolve(model_path, lock_path=lock_path)
    lock = load_lock(lock_path)
    cache_key = (str(snapshot), device, lock.digest)
    if _model is not None and _model_cache_key == cache_key:
        return _model, snapshot, lock

    print(
        f"Loading verified {lock.model_id}@{lock.revision} from {snapshot}...",
        file=sys.stderr,
    )
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(snapshot),
        device=device,
        local_files_only=True,
        trust_remote_code=False,
    )
    _model = model
    _model_cache_key = cache_key
    print("Model loaded.", file=sys.stderr)
    return model, snapshot, lock


def _validated_paragraphs(paragraphs: list[dict[str, str]]) -> list[dict[str, str]]:
    """Validate and order records independently of input container ordering."""
    validated: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, paragraph in enumerate(paragraphs):
        if not isinstance(paragraph, dict):
            raise EmbeddingError(f"paragraph {index} must be an object")
        paragraph_id = paragraph.get("id")
        text = paragraph.get("text")
        if not isinstance(paragraph_id, str) or not paragraph_id:
            raise EmbeddingError(f"paragraph {index} must have a non-empty string id")
        if not isinstance(text, str):
            raise EmbeddingError(f"paragraph {paragraph_id!r} must have string text")
        if paragraph_id in seen:
            raise EmbeddingError(f"duplicate paragraph id: {paragraph_id}")
        seen.add(paragraph_id)
        validated.append({"id": paragraph_id, "text": text})
    return sorted(validated, key=lambda paragraph: paragraph["id"])


def ordered_corpus_sha256(paragraphs: list[dict[str, str]]) -> str:
    """Hash the validated ID/text sequence embedded by this module."""
    ordered = _validated_paragraphs(paragraphs)
    canonical = json.dumps(
        ordered,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _count_truncated(model: Any, texts: list[str], max_wordpieces: int) -> int:
    """Count inputs whose untruncated tokenization exceeds the locked limit."""
    if not texts:
        return 0
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None or not callable(tokenizer):
        raise EmbeddingError("loaded model does not expose a tokenizer for truncation auditing")
    tokenized = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        return_length=True,
    )
    lengths = tokenized.get("length")
    if lengths is None:
        input_ids = tokenized.get("input_ids")
        if input_ids is None:
            raise EmbeddingError("model tokenizer did not return token lengths or input_ids")
        lengths = [len(tokens) for tokens in input_ids]
    return sum(int(length) > max_wordpieces for length in lengths)


def embed_paragraphs(
    paragraphs: list[dict[str, str]],
    batch_size: int = 32,
    *,
    model_path: str | Path | None = None,
    device: str | None = None,
    offline: bool = True,
    normalize: bool = False,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    show_progress: bool = True,
) -> EmbeddingResult:
    """Embed paragraphs with the exact repository lock.

    ``offline`` is retained as an explicit pipeline assertion.  Loading is
    local-only in either case; downloads are available solely through
    ``model_store.fetch(..., allow_download=True)``.
    """
    if batch_size <= 0:
        raise EmbeddingError("batch_size must be positive")
    if not offline:
        print(
            "Note: embedding remains local-only; use model_store fetch for explicit downloads.",
            file=sys.stderr,
        )

    ordered = _validated_paragraphs(paragraphs)
    try:
        model, snapshot, lock = _get_model(
            model_path,
            device=device,
            lock_path=lock_path,
        )
    except ModelStoreError as exc:
        raise EmbeddingError(str(exc)) from exc

    dimension_getter = getattr(model, "get_embedding_dimension", None)
    if not callable(dimension_getter):
        dimension_getter = model.get_sentence_embedding_dimension
    dimension = dimension_getter()
    if dimension is None or int(dimension) != lock.dimension:
        raise EmbeddingError(
            f"embedding dimension mismatch: lock requires {lock.dimension}, model reports {dimension}"
        )
    model_max = getattr(model, "max_seq_length", None)
    if model_max is not None and int(model_max) != lock.max_wordpieces:
        raise EmbeddingError(
            f"model max sequence mismatch: lock requires {lock.max_wordpieces}, "
            f"model reports {model_max}"
        )

    ids = [paragraph["id"] for paragraph in ordered]
    texts = [paragraph["text"] for paragraph in ordered]
    truncation_count = _count_truncated(model, texts, lock.max_wordpieces)

    if texts:
        print(f"Embedding {len(texts)} paragraphs...", file=sys.stderr)
        start = time.monotonic()
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        elapsed = time.monotonic() - start
        print(f"Done. {len(texts)} paragraphs in {elapsed:.1f}s", file=sys.stderr)
        embeddings = np.asarray(embeddings, dtype=np.float32)
    else:
        embeddings = np.empty((0, lock.dimension), dtype=np.float32)

    expected_shape = (len(texts), lock.dimension)
    if embeddings.shape != expected_shape:
        raise EmbeddingError(
            f"embedding output shape mismatch: expected {expected_shape}, got {embeddings.shape}"
        )
    if not np.isfinite(embeddings).all():
        raise EmbeddingError("embedding output contains NaN or infinity")

    actual_device = str(getattr(model, "device", device or "auto"))
    return EmbeddingResult(
        embeddings=embeddings,
        ids=ids,
        truncation_count=truncation_count,
        model_path=snapshot,
        model_lock=lock,
        normalized=normalize,
        device=actual_device,
        batch_size=batch_size,
    )


def _package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for distribution in ("sentence-transformers", "transformers", "torch"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "unavailable"
    return versions


def _locked_files(lock: ModelLock) -> list[dict[str, int | str]]:
    return [
        {"path": entry.path, "size": entry.size, "sha256": entry.sha256} for entry in lock.files
    ]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def artifacts_reusable(
    output_dir: str | Path,
    paragraphs: list[dict[str, str]],
    *,
    lock: ModelLock,
    normalized: bool,
) -> bool:
    """Return true only when all three output artifacts match current inputs."""
    directory = Path(output_dir)
    manifest_path = directory / "manifest.json"
    embeddings_path = directory / "embeddings.npy"
    ids_path = directory / "ids.json"
    if not (manifest_path.is_file() and embeddings_path.is_file() and ids_path.is_file()):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["corpus"]["ordered_sha256"] != ordered_corpus_sha256(paragraphs):
            return False
        if manifest["model"]["lock_sha256"] != lock.digest:
            return False
        if manifest["model"]["revision"] != lock.revision:
            return False
        if bool(manifest["embedding"]["normalized"]) != normalized:
            return False
        outputs = manifest["outputs"]
        for name, path in (("embeddings.npy", embeddings_path), ("ids.json", ids_path)):
            if path.stat().st_size != int(outputs[name]["size"]):
                return False
            if hashlib.sha256(path.read_bytes()).hexdigest() != outputs[name]["sha256"]:
                return False
        expected_ids = [row["id"] for row in _validated_paragraphs(paragraphs)]
        if json.loads(ids_path.read_text(encoding="utf-8")) != expected_ids:
            return False
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return True


def _write_and_fsync(path: Path, data: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def save_embedding_artifacts(
    result: EmbeddingResult,
    paragraphs: list[dict[str, str]],
    output_dir: str | Path,
    *,
    input_path: str | Path | None = None,
    force: bool = False,
) -> bool:
    """Write vectors, IDs, and provenance, publishing the manifest last.

    The manifest is the validity marker.  A killed write can leave temporary or
    replaced data files, but it cannot make a partial set appear reusable.
    Returns false when an already verified artifact set is reused.
    """
    directory = Path(output_dir)
    if artifacts_reusable(
        directory,
        paragraphs,
        lock=result.model_lock,
        normalized=result.normalized,
    ):
        return False
    existing = [directory / name for name in ("embeddings.npy", "ids.json", "manifest.json")]
    if not force and any(path.exists() for path in existing):
        raise EmbeddingError(
            f"stale or incomplete embedding artifacts exist in {directory}; rerun with --force"
        )

    directory.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    temp_embeddings = directory / f".embeddings.npy.{token}.tmp"
    temp_ids = directory / f".ids.json.{token}.tmp"
    temp_manifest = directory / f".manifest.json.{token}.tmp"
    try:
        with temp_embeddings.open("wb") as handle:
            np.save(handle, result.embeddings, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        ids_bytes = (
            json.dumps(result.ids, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        _write_and_fsync(temp_ids, ids_bytes)

        embedding_size = temp_embeddings.stat().st_size
        embedding_hash = hashlib.sha256(temp_embeddings.read_bytes()).hexdigest()
        ids_hash = _sha256_bytes(ids_bytes)
        manifest = {
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(),
            "corpus": {
                "source": str(Path(input_path).resolve()) if input_path is not None else None,
                "paragraph_count": len(result.ids),
                "ordered_sha256": ordered_corpus_sha256(paragraphs),
            },
            "model": {
                "id": result.model_lock.model_id,
                "revision": result.model_lock.revision,
                "path": str(result.model_path),
                "lock_sha256": result.model_lock.digest,
                "files": _locked_files(result.model_lock),
                "max_wordpieces": result.model_lock.max_wordpieces,
            },
            "embedding": {
                "dtype": str(result.embeddings.dtype),
                "shape": list(result.embeddings.shape),
                "dimension": result.model_lock.dimension,
                "normalized": result.normalized,
                "device": result.device,
                "batch_size": result.batch_size,
                "truncation_count": result.truncation_count,
                "package_versions": _package_versions(),
            },
            "outputs": {
                "embeddings.npy": {"size": embedding_size, "sha256": embedding_hash},
                "ids.json": {"size": len(ids_bytes), "sha256": ids_hash},
            },
        }
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        _write_and_fsync(temp_manifest, manifest_bytes)

        os.replace(temp_embeddings, directory / "embeddings.npy")
        os.replace(temp_ids, directory / "ids.json")
        os.replace(temp_manifest, directory / "manifest.json")
    finally:
        for temporary in (temp_embeddings, temp_ids, temp_manifest):
            temporary.unlink(missing_ok=True)

    size_mb = (directory / "embeddings.npy").stat().st_size / (1024 * 1024)
    print(f"Saved: {directory / 'embeddings.npy'} ({size_mb:.1f} MB)", file=sys.stderr)
    print(f"Saved: {directory / 'ids.json'} ({len(result.ids)} IDs)", file=sys.stderr)
    print(f"Saved: {directory / 'manifest.json'}", file=sys.stderr)
    return True
