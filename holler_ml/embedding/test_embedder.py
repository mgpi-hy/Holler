"""Behavior tests for verified embedding and its three-artifact contract."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from holler_ml.embedding import embedder
from holler_ml.embedding.embedder import (
    EmbeddingError,
    EmbeddingResult,
    artifacts_reusable,
    embed_paragraphs,
    save_embedding_artifacts,
)
from holler_ml.embedding.model_store import DEFAULT_MODEL_PATH, load_lock


def _make_model(*, dimension: int = 384, lengths: list[int] | None = None) -> MagicMock:
    model = MagicMock()
    model.get_embedding_dimension.return_value = dimension
    model.get_sentence_embedding_dimension.return_value = dimension
    model.max_seq_length = 256
    model.device = "cpu"

    def tokenize(texts, **_kwargs):
        return {"length": lengths or [len(text.split()) + 2 for text in texts]}

    def encode(texts, **_kwargs):
        values = np.arange(len(texts) * dimension, dtype=np.float32)
        return values.reshape(len(texts), dimension)

    model.tokenizer = tokenize
    model.encode.side_effect = encode
    return model


def _embed_with_model(
    paragraphs: list[dict[str, str]], model: MagicMock, **kwargs
) -> EmbeddingResult:
    lock = load_lock()
    with patch(
        "holler_ml.embedding.embedder._get_model",
        return_value=(model, DEFAULT_MODEL_PATH, lock),
    ):
        return embed_paragraphs(paragraphs, show_progress=False, **kwargs)


def test_model_constructor_is_verified_local_only(tmp_path: Path) -> None:
    lock = load_lock()
    model = _make_model()
    embedder._model = None
    embedder._model_cache_key = None

    with (
        patch("holler_ml.embedding.embedder.resolve", return_value=tmp_path),
        patch("holler_ml.embedding.embedder.load_lock", return_value=lock),
        patch("sentence_transformers.SentenceTransformer", return_value=model) as constructor,
    ):
        loaded, snapshot, loaded_lock = embedder._get_model(tmp_path, device="cpu")

    assert loaded is model
    assert snapshot == tmp_path
    assert loaded_lock == lock
    constructor.assert_called_once_with(
        str(tmp_path),
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
    )


def test_dimension_mismatch_fails_before_encoding() -> None:
    model = _make_model(dimension=768)

    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        _embed_with_model([{"id": "p1", "text": "Text"}], model)

    model.encode.assert_not_called()


def test_ids_and_texts_are_sorted_deterministically() -> None:
    model = _make_model()
    paragraphs = [
        {"id": "p2", "text": "second"},
        {"id": "p1", "text": "first"},
    ]

    result = _embed_with_model(paragraphs, model)

    assert result.ids == ["p1", "p2"]
    assert result.embeddings.shape == (2, 384)
    assert result.embeddings.dtype == np.float32
    assert model.encode.call_args.args[0] == ["first", "second"]


def test_normalization_and_batch_size_reach_real_encode_boundary() -> None:
    model = _make_model()

    _embed_with_model(
        [{"id": "p1", "text": "Text"}],
        model,
        batch_size=7,
        normalize=True,
    )

    assert model.encode.call_args.kwargs["batch_size"] == 7
    assert model.encode.call_args.kwargs["normalize_embeddings"] is True
    assert model.encode.call_args.kwargs["convert_to_numpy"] is True


def test_long_paragraph_increments_truncation_metric() -> None:
    model = _make_model(lengths=[10, 257])
    paragraphs = [
        {"id": "short", "text": "short text"},
        {"id": "too-long", "text": "long text"},
    ]

    result = _embed_with_model(paragraphs, model)

    assert result.truncation_count == 1
    assert model.tokenizer is not None


def test_empty_input_uses_model_dimension_without_fallback() -> None:
    model = _make_model()

    result = _embed_with_model([], model)

    assert result.embeddings.shape == (0, 384)
    assert result.ids == []
    model.encode.assert_not_called()


def test_duplicate_id_is_rejected() -> None:
    paragraphs = [
        {"id": "same", "text": "one"},
        {"id": "same", "text": "two"},
    ]

    with pytest.raises(EmbeddingError, match="duplicate paragraph id"):
        embed_paragraphs(paragraphs)


def test_three_artifacts_include_verified_hashes_and_provenance(tmp_path: Path) -> None:
    paragraphs = [
        {"id": "p2", "text": "second"},
        {"id": "p1", "text": "first"},
    ]
    result = _embed_with_model(paragraphs, _make_model())

    wrote = save_embedding_artifacts(
        result,
        paragraphs,
        tmp_path,
        input_path="corpus.json",
    )

    assert wrote is True
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "embeddings.npy",
        "ids.json",
        "manifest.json",
    ]
    assert json.loads((tmp_path / "ids.json").read_text()) == ["p1", "p2"]
    saved = np.load(tmp_path / "embeddings.npy", allow_pickle=False)
    np.testing.assert_array_equal(saved, result.embeddings)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["model"]["revision"] == result.model_lock.revision
    assert manifest["model"]["lock_sha256"] == result.model_lock.digest
    assert manifest["embedding"]["dimension"] == 384
    assert manifest["embedding"]["truncation_count"] == 0
    assert artifacts_reusable(
        tmp_path,
        paragraphs,
        lock=result.model_lock,
        normalized=False,
    )


def test_changed_corpus_is_stale_and_requires_force(tmp_path: Path) -> None:
    original = [{"id": "p1", "text": "original"}]
    changed = [{"id": "p1", "text": "changed"}]
    original_result = _embed_with_model(original, _make_model())
    changed_result = _embed_with_model(changed, _make_model())
    save_embedding_artifacts(original_result, original, tmp_path)

    assert not artifacts_reusable(
        tmp_path,
        changed,
        lock=changed_result.model_lock,
        normalized=False,
    )
    with pytest.raises(EmbeddingError, match="stale or incomplete"):
        save_embedding_artifacts(changed_result, changed, tmp_path)

    assert save_embedding_artifacts(changed_result, changed, tmp_path, force=True)
    assert json.loads((tmp_path / "ids.json").read_text()) == ["p1"]


def test_output_hash_corruption_prevents_reuse(tmp_path: Path) -> None:
    paragraphs = [{"id": "p1", "text": "text"}]
    result = _embed_with_model(paragraphs, _make_model())
    save_embedding_artifacts(result, paragraphs, tmp_path)
    (tmp_path / "ids.json").write_text('["different"]\n', encoding="utf-8")

    assert not artifacts_reusable(
        tmp_path,
        paragraphs,
        lock=result.model_lock,
        normalized=False,
    )


@pytest.mark.skipif(
    os.environ.get("HOLLER_RUN_MODEL_SMOKE") != "1",
    reason="set HOLLER_RUN_MODEL_SMOKE=1 for the opt-in local weight smoke test",
)
def test_real_local_model_smoke_is_finite() -> None:
    paragraphs = [
        {"id": "a", "text": "The archive smelled of smoke."},
        {"id": "b", "text": "She opened the door and walked in."},
    ]

    result = embed_paragraphs(paragraphs, device="cpu", show_progress=False)

    assert result.embeddings.shape == (2, 384)
    assert result.embeddings.dtype == np.float32
    assert np.isfinite(result.embeddings).all()
