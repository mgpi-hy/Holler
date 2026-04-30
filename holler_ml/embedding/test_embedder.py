"""Tests for the semantic embedder."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest


def _make_mock_model():
    """Create a mock SentenceTransformer that returns fake embeddings."""
    mock = MagicMock()
    def fake_encode(texts, **kwargs):
        return np.random.randn(len(texts), 384).astype(np.float32)
    mock.encode = MagicMock(side_effect=fake_encode)
    return mock


class TestEmbedParagraphs:
    def test_basic_embedding(self):
        """Test that embedding produces correct shape."""
        from holler_ml.embedding.embedder import embed_paragraphs

        paragraphs = [
            {"id": "p1", "text": "The archive smelled of smoke."},
            {"id": "p2", "text": "She opened the door and walked in."},
            {"id": "p3", "text": "Nothing had changed. Everything had."},
        ]

        with patch("holler_ml.embedding.embedder._get_model", return_value=_make_mock_model()):
            embeddings, ids = embed_paragraphs(paragraphs)

        assert embeddings.shape == (3, 384)
        assert ids == ["p1", "p2", "p3"]
        assert embeddings.dtype == np.float32

    def test_clustering_prefix(self):
        """Test that clustering: prefix is prepended to texts."""
        from holler_ml.embedding.embedder import embed_paragraphs

        paragraphs = [{"id": "p1", "text": "Test paragraph."}]
        mock_model = _make_mock_model()

        with patch("holler_ml.embedding.embedder._get_model", return_value=mock_model):
            embed_paragraphs(paragraphs, model_name="nomic-ai/nomic-embed-text-v1.5")

        # Check the texts passed to encode
        call_args = mock_model.encode.call_args
        texts = call_args[0][0]
        assert texts[0] == "clustering: Test paragraph."

    def test_save_and_load(self):
        """Test save/load round-trip."""
        from holler_ml.embedding.embedder import save_embeddings

        embeddings = np.random.randn(5, 384).astype(np.float32)
        ids = ["p1", "p2", "p3", "p4", "p5"]

        with tempfile.TemporaryDirectory() as tmpdir:
            save_embeddings(embeddings, ids, tmpdir)

            loaded_emb = np.load(Path(tmpdir) / "embeddings.npy")
            with open(Path(tmpdir) / "ids.json") as f:
                loaded_ids = json.load(f)

            np.testing.assert_array_equal(loaded_emb, embeddings)
            assert loaded_ids == ids

    def test_empty_input(self):
        """Test with empty paragraph list."""
        from holler_ml.embedding.embedder import embed_paragraphs

        with patch("holler_ml.embedding.embedder._get_model", return_value=_make_mock_model()):
            embeddings, ids = embed_paragraphs([])

        assert embeddings.shape == (0, 384)
        assert ids == []
