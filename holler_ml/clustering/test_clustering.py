"""Tests for the clustering engine and labeler."""
from __future__ import annotations

import json
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_stylometry_json(tmp_path: Path, ids: list[str], n_features: int = 32) -> Path:
    """Write a stylometry JSON file with synthetic features."""
    feature_names = list(FEATURE_NAMES[:n_features])
    records = [
        {
            "id": id_,
            "features": (np.random.default_rng(i).random(n_features) * 2).tolist(),
            "feature_names": feature_names,
        }
        for i, id_ in enumerate(ids)
    ]
    path = tmp_path / "stylometry.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def _make_embeddings(tmp_path: Path, ids: list[str], emb_dim: int = 768) -> Path:
    """Write embeddings.npy and ids.json to tmp_path."""
    rng = np.random.default_rng(0)
    emb = rng.random((len(ids), emb_dim)).astype(np.float32)
    np.save(tmp_path / "embeddings.npy", emb)
    (tmp_path / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    return tmp_path


# 32 real feature names that appear in FEATURE_ADJECTIVES / COMPLEXITY_FEATURES
FEATURE_NAMES = [
    "sentence_length_mean",
    "sentence_length_variance",
    "subordination_ratio",
    "mean_dependency_distance",
    "clause_count_per_sentence",
    "commas_per_sentence",
    "semicolons_per_sentence",
    "colons_per_sentence",
    "dashes_per_sentence",
    "question_marks_per_sentence",
    "exclamation_marks_per_sentence",
    "mean_syllables_per_word",
    "sentence_rhythm_variance",
    "ttr",
    "mtld",
    "hapax_ratio",
    "lexical_density",
    "readability_flesch_kincaid",
    "pos_noun_ratio",
    "pos_verb_ratio",
    "pos_adj_ratio",
    "pos_adv_ratio",
    "parentheses_per_sentence",
    "sentence_count",
    "sentence_length_min",
    "sentence_length_max",
    "sentence_length_median",
    "yulesK",
    "mattr",
    "hdd",
    "max_parse_tree_depth",
    "readability_coleman_liau",
]


# ---------------------------------------------------------------------------
# 1. load_inputs alignment
# ---------------------------------------------------------------------------

class TestLoadInputs:
    def test_aligned_output(self, tmp_path):
        """Rows in returned arrays correspond to the same ID."""
        from holler_ml.clustering.engine import load_inputs

        ids = ["para-b", "para-a", "para-c"]
        styl_path = _make_stylometry_json(tmp_path, ids)

        # Write embeddings in a different order
        emb_dir = tmp_path / "emb"
        emb_dir.mkdir()
        shuffled = ["para-c", "para-a", "para-b"]
        _make_embeddings(emb_dir, shuffled, emb_dim=4)

        out_ids, sem_emb, styl_feat, feat_names = load_inputs(styl_path, emb_dir)

        # Returned IDs must be sorted (deterministic order)
        assert out_ids == sorted(ids)
        assert sem_emb.shape == (3, 4)
        assert styl_feat.shape == (3, 32)

        # Spot-check: the embedding for "para-a" must match what was saved for it
        raw_emb = np.load(emb_dir / "embeddings.npy")
        emb_ids = json.loads((emb_dir / "ids.json").read_text())
        para_a_emb_raw = raw_emb[emb_ids.index("para-a")]
        para_a_idx = out_ids.index("para-a")
        np.testing.assert_array_equal(sem_emb[para_a_idx], para_a_emb_raw)

    def test_mismatched_ids_raises(self, tmp_path):
        """ValueError when ID sets differ between stylometry and embeddings."""
        from holler_ml.clustering.engine import load_inputs

        styl_ids = ["para-1", "para-2", "para-3"]
        emb_ids  = ["para-1", "para-2", "para-X"]  # mismatch

        styl_path = _make_stylometry_json(tmp_path, styl_ids)
        emb_dir = tmp_path / "emb"
        emb_dir.mkdir()
        _make_embeddings(emb_dir, emb_ids, emb_dim=4)

        with pytest.raises(ValueError, match="ID mismatch"):
            load_inputs(styl_path, emb_dir)


# ---------------------------------------------------------------------------
# 2. assign_noise
# ---------------------------------------------------------------------------

class TestAssignNoise:
    def test_noise_points_reassigned(self):
        """All -1 labels are replaced with valid cluster labels."""
        from holler_ml.clustering.engine import assign_noise

        # Clusters sit at well-separated positions in 2D
        labels = np.array([0, 0, 1, -1, 1, -1, 0], dtype=np.int64)
        reduced = np.array([
            [0.0, 0.0],   # cluster 0
            [0.1, 0.1],   # cluster 0
            [5.0, 5.0],   # cluster 1
            [0.2, 0.2],   # noise -> should go to cluster 0 (centroid ~[0.05, 0.05])
            [5.1, 5.1],   # cluster 1
            [4.9, 4.9],   # noise -> should go to cluster 1 (centroid ~[5.05, 5.05])
            [0.0, 0.1],   # cluster 0
        ], dtype=np.float32)

        result = assign_noise(labels, reduced)

        assert -1 not in result
        assert result[3] == 0   # was close to cluster 0 centroid
        assert result[5] == 1   # was close to cluster 1 centroid

    def test_all_noise_edge_case(self):
        """When every label is -1, everything becomes cluster 0."""
        from holler_ml.clustering.engine import assign_noise

        labels = np.array([-1, -1, -1], dtype=np.int64)
        reduced = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = assign_noise(labels, reduced)
            assert len(w) == 1

        assert (result == 0).all()

    def test_no_noise_unchanged(self):
        """If no -1 labels are present the array is returned as-is."""
        from holler_ml.clustering.engine import assign_noise

        labels = np.array([0, 1, 2, 0, 1], dtype=np.int64)
        reduced = np.random.default_rng(0).random((5, 2)).astype(np.float32)

        result = assign_noise(labels, reduced)
        np.testing.assert_array_equal(result, labels)


# ---------------------------------------------------------------------------
# 3. cross_reference
# ---------------------------------------------------------------------------

class TestCrossReference:
    # sem:  [0, 0, 0, 1, 1, 1, 0, 1]
    # styl: [0, 0, 1, 1, 1, 0, 0, 1]
    # Overlap in cell (sem=0, styl=0): ids 0,1,6  -> 3 paragraphs
    # Overlap in cell (sem=1, styl=1): ids 3,4,7  -> 3 paragraphs
    # etc.

    SEM  = np.array([0, 0, 0, 1, 1, 1, 0, 1], dtype=np.int64)
    STYL = np.array([0, 0, 1, 1, 1, 0, 0, 1], dtype=np.int64)
    IDS  = [f"p{i}" for i in range(8)]

    def test_contingency_matrix_shape_and_values(self):
        from holler_ml.clustering.engine import cross_reference

        result = cross_reference(self.SEM, self.STYL, self.IDS,
                                 jaccard_threshold=0.0, min_register_size=0)
        mat = result["contingency_matrix"]

        # 2 semantic clusters x 2 stylometric clusters
        assert len(mat) == 2
        assert len(mat[0]) == 2

        # cell (sem=0, styl=0): paragraphs 0,1,6 -> count 3
        assert mat[0][0] == 3
        # cell (sem=1, styl=1): paragraphs 3,4,7 -> count 3
        assert mat[1][1] == 3

    def test_jaccard_threshold_filters_candidates(self):
        from holler_ml.clustering.engine import cross_reference

        # Very high threshold: no candidates
        result_high = cross_reference(self.SEM, self.STYL, self.IDS,
                                      jaccard_threshold=0.99, min_register_size=0)
        assert result_high["register_candidates"] == []

        # No threshold: candidates exist
        result_low = cross_reference(self.SEM, self.STYL, self.IDS,
                                     jaccard_threshold=0.0, min_register_size=0)
        assert len(result_low["register_candidates"]) > 0

    def test_min_register_size_filters_small_clusters(self):
        from holler_ml.clustering.engine import cross_reference

        # All cells have <= 3 members; require 10 -> nothing
        result = cross_reference(self.SEM, self.STYL, self.IDS,
                                 jaccard_threshold=0.0, min_register_size=10)
        assert result["register_candidates"] == []

        result2 = cross_reference(self.SEM, self.STYL, self.IDS,
                                  jaccard_threshold=0.0, min_register_size=1)
        assert len(result2["register_candidates"]) > 0

    def test_cluster_id_strings(self):
        from holler_ml.clustering.engine import cross_reference

        result = cross_reference(self.SEM, self.STYL, self.IDS,
                                 jaccard_threshold=0.0, min_register_size=0)
        assert "sc-0" in result["semantic_cluster_ids"]
        assert "st-0" in result["stylometric_cluster_ids"]


# ---------------------------------------------------------------------------
# 4. name_register determinism
# ---------------------------------------------------------------------------

class TestNameRegister:
    def _make_global_stats(self, n_features: int = 32):
        rng = np.random.default_rng(7)
        mean = rng.random(n_features).astype(np.float32)
        std  = (rng.random(n_features) + 0.1).astype(np.float32)
        return mean, std

    def test_deterministic(self):
        """Same inputs produce the same name every time."""
        from holler_ml.clustering.labeler import name_register

        n = len(FEATURE_NAMES)
        rng = np.random.default_rng(42)
        centroid = rng.random(n).astype(np.float32) * 3  # values up to 3

        mean, std = self._make_global_stats(n)

        name1 = name_register(centroid, FEATURE_NAMES, mean, std)
        name2 = name_register(centroid, FEATURE_NAMES, mean, std)
        assert name1 == name2

    def test_neutral_when_all_z_within_one(self):
        """Returns 'neutral' when no feature exceeds |z| > 1."""
        from holler_ml.clustering.labeler import name_register

        n = len(FEATURE_NAMES)
        mean = np.ones(n, dtype=np.float32)
        std  = np.ones(n, dtype=np.float32) * 10.0  # big std -> small z-scores
        centroid = np.ones(n, dtype=np.float32)  # z = 0 everywhere

        assert name_register(centroid, FEATURE_NAMES, mean, std) == "neutral"

    def test_single_qualifying_feature_returns_single_word(self):
        """When only one feature qualifies, the name has no hyphen."""
        from holler_ml.clustering.labeler import name_register

        n = len(FEATURE_NAMES)
        mean = np.zeros(n, dtype=np.float32)
        std  = np.ones(n, dtype=np.float32)

        # Drive only "sentence_length_mean" (index 0) high
        centroid = np.zeros(n, dtype=np.float32)
        centroid[0] = 5.0  # z = 5 for feature 0 -> "extended"

        name = name_register(centroid, FEATURE_NAMES, mean, std)
        assert "-" not in name
        assert name == "extended"


# ---------------------------------------------------------------------------
# 5. assign_base_model (production always returns unified 27B)
# ---------------------------------------------------------------------------

class TestAssignBaseModel:
    def test_always_returns_27b(self):
        from holler_ml.clustering.labeler import assign_base_model, PRODUCTION_BASE_MODEL
        assert assign_base_model() == PRODUCTION_BASE_MODEL
        assert "27B" in PRODUCTION_BASE_MODEL

    def test_accepts_legacy_args(self):
        from holler_ml.clustering.labeler import assign_base_model, PRODUCTION_BASE_MODEL
        mean = np.zeros(32, dtype=np.float32)
        std  = np.ones(32, dtype=np.float32)
        c    = np.zeros(32, dtype=np.float32)
        assert assign_base_model(c, FEATURE_NAMES, mean, std, [c]) == PRODUCTION_BASE_MODEL


# ---------------------------------------------------------------------------
# 6. default_lora_params (single production configuration)
# ---------------------------------------------------------------------------

class TestDefaultLoraParams:
    def test_production_hyperparams(self):
        from holler_ml.clustering.labeler import default_lora_params
        p = default_lora_params()
        assert p["lora_rank"]     == 32
        assert p["lora_alpha"]    == 64
        assert p["epochs"]        == 3
        assert p["learning_rate"] == pytest.approx(2e-4)

    def test_ignores_legacy_model_size_arg(self):
        from holler_ml.clustering.labeler import default_lora_params
        p = default_lora_params("Qwen3.5-9B")
        assert p["learning_rate"] == pytest.approx(2e-4)


# ---------------------------------------------------------------------------
# 7. generate_registers output format
# ---------------------------------------------------------------------------

class TestGenerateRegisters:
    def _make_cross_ref_with_candidates(self, ids: list[str], n_candidates: int = 2) -> dict:
        """Minimal cross_reference dict with n_candidates."""
        chunk = max(1, len(ids) // n_candidates)
        candidates = []
        for i in range(n_candidates):
            para_ids = ids[i * chunk : (i + 1) * chunk]
            if not para_ids:
                continue
            candidates.append({
                "semantic_cluster": f"sc-{i}",
                "stylometric_cluster": f"st-{i}",
                "paragraph_count": len(para_ids),
                "jaccard_index": 0.5,
                "paragraph_ids": para_ids,
            })
        return {"register_candidates": candidates}

    def test_output_schema(self):
        from holler_ml.clustering.labeler import generate_registers

        n = 40
        rng = np.random.default_rng(1)
        ids = [f"p{i}" for i in range(n)]
        features = rng.random((n, len(FEATURE_NAMES))).astype(np.float32)
        xref = self._make_cross_ref_with_candidates(ids, n_candidates=2)

        register_map, backfill_pairs = generate_registers(xref, features, FEATURE_NAMES, ids)

        assert "registers" in register_map
        required_fields = {
            "id", "name", "description", "base_model",
            "lora_rank", "lora_alpha", "epochs", "learning_rate", "paragraph_ids",
        }
        for reg in register_map["registers"]:
            assert required_fields <= set(reg.keys()), (
                f"Register missing fields: {required_fields - set(reg.keys())}"
            )

    def test_backfill_pairs_returned(self):
        from holler_ml.clustering.labeler import generate_registers

        n = 40
        rng = np.random.default_rng(2)
        ids = [f"p{i}" for i in range(n)]
        features = rng.random((n, len(FEATURE_NAMES))).astype(np.float32)
        xref = self._make_cross_ref_with_candidates(ids, n_candidates=2)

        register_map, backfill_pairs = generate_registers(xref, features, FEATURE_NAMES, ids)

        assert isinstance(backfill_pairs, list)
        assert len(backfill_pairs) == len(register_map["registers"])
        for reg_id, para_ids in backfill_pairs:
            assert isinstance(reg_id, str)
            assert isinstance(para_ids, list)

    def test_empty_candidates_returns_empty_registers(self):
        from holler_ml.clustering.labeler import generate_registers

        n = 10
        ids = [f"p{i}" for i in range(n)]
        features = np.ones((n, len(FEATURE_NAMES)), dtype=np.float32)
        xref = {"register_candidates": []}

        register_map, backfill_pairs = generate_registers(xref, features, FEATURE_NAMES, ids)
        assert register_map == {"registers": []}
        assert backfill_pairs == []


# ---------------------------------------------------------------------------
# 8. Full pipeline integration test (UMAP + HDBSCAN + sklearn mocked)
# ---------------------------------------------------------------------------

class TestRunPipeline:
    N       = 50
    EMB_DIM = 768
    N_FEAT  = len(FEATURE_NAMES)

    def _setup_files(self, tmp_path: Path):
        ids = [f"para-{i:03d}" for i in range(self.N)]
        rng = np.random.default_rng(99)

        styl_path = _make_stylometry_json(tmp_path, ids, n_features=self.N_FEAT)

        emb_dir = tmp_path / "emb"
        emb_dir.mkdir()
        emb = rng.random((self.N, self.EMB_DIM)).astype(np.float32)
        np.save(emb_dir / "embeddings.npy", emb)
        (emb_dir / "ids.json").write_text(json.dumps(ids), encoding="utf-8")

        return ids, styl_path, emb_dir

    def _mock_clusterer(self, labels: np.ndarray):
        """Return a mock HDBSCAN-like object whose .fit sets .labels_."""
        mock = MagicMock()
        mock.fit.side_effect = lambda x: setattr(mock, "labels_", labels) or mock
        mock.labels_ = labels
        return mock

    def test_output_files_exist(self, tmp_path):
        from holler_ml.clustering.engine import run_pipeline

        ids, styl_path, emb_dir = self._setup_files(tmp_path)
        output_dir = tmp_path / "out"

        rng = np.random.default_rng(55)
        n = self.N

        # Build a non-trivial label pattern: clusters 0,1,2 with a few -1
        raw_labels = np.array(
            [0] * 15 + [1] * 15 + [2] * 15 + [-1] * 5,
            dtype=np.int64,
        )
        # Reduced arrays: UMAP returns (N, n_components)
        sem_reduced  = rng.random((n, 30)).astype(np.float32)
        styl_reduced = rng.random((n, 15)).astype(np.float32)

        mock_umap_instance = MagicMock()
        # First call -> semantic (30d), second call -> stylometric (15d)
        mock_umap_instance.fit_transform.side_effect = [sem_reduced, styl_reduced]

        mock_hdbscan_instance = MagicMock()
        mock_hdbscan_instance.fit.return_value = mock_hdbscan_instance
        mock_hdbscan_instance.labels_ = raw_labels

        mock_umap_mod    = MagicMock()
        mock_hdbscan_mod = MagicMock()
        mock_sklearn     = MagicMock()

        mock_umap_mod.UMAP.return_value    = mock_umap_instance
        mock_hdbscan_mod.HDBSCAN.return_value = mock_hdbscan_instance
        mock_sklearn.preprocessing.StandardScaler.return_value.fit_transform.return_value = (
            rng.random((n, self.N_FEAT)).astype(np.float32)
        )

        with patch.dict("sys.modules", {
            "umap":                          mock_umap_mod,
            "hdbscan":                       mock_hdbscan_mod,
            "sklearn":                       mock_sklearn,
            "sklearn.preprocessing":         mock_sklearn.preprocessing,
        }):
            run_pipeline(
                stylometry_path=styl_path,
                embeddings_dir=emb_dir,
                output_dir=output_dir,
                semantic_min_cluster=5,
                stylometric_min_cluster=5,
                jaccard_threshold=0.0,
                min_register_size=1,
                skip_viz=True,
            )

        expected_files = [
            "cluster_assignments.json",
            "cross_reference.json",
            "variance_bounds.json",
            "pipeline_params.json",
            "registers.json",
        ]
        for fname in expected_files:
            assert (output_dir / fname).exists(), f"Missing output file: {fname}"

    def test_cluster_assignments_valid_json_list(self, tmp_path):
        from holler_ml.clustering.engine import run_pipeline

        ids, styl_path, emb_dir = self._setup_files(tmp_path)
        output_dir = tmp_path / "out"

        rng = np.random.default_rng(66)
        n = self.N

        raw_labels   = np.array([0] * 25 + [1] * 25, dtype=np.int64)
        sem_reduced  = rng.random((n, 30)).astype(np.float32)
        styl_reduced = rng.random((n, 15)).astype(np.float32)

        mock_umap_instance = MagicMock()
        mock_umap_instance.fit_transform.side_effect = [sem_reduced, styl_reduced]

        mock_hdbscan_instance = MagicMock()
        mock_hdbscan_instance.fit.return_value = mock_hdbscan_instance
        mock_hdbscan_instance.labels_ = raw_labels

        mock_umap_mod    = MagicMock()
        mock_hdbscan_mod = MagicMock()
        mock_sklearn     = MagicMock()

        mock_umap_mod.UMAP.return_value       = mock_umap_instance
        mock_hdbscan_mod.HDBSCAN.return_value = mock_hdbscan_instance
        mock_sklearn.preprocessing.StandardScaler.return_value.fit_transform.return_value = (
            rng.random((n, self.N_FEAT)).astype(np.float32)
        )

        with patch.dict("sys.modules", {
            "umap":              mock_umap_mod,
            "hdbscan":           mock_hdbscan_mod,
            "sklearn":           mock_sklearn,
            "sklearn.preprocessing": mock_sklearn.preprocessing,
        }):
            run_pipeline(
                stylometry_path=styl_path,
                embeddings_dir=emb_dir,
                output_dir=output_dir,
                semantic_min_cluster=5,
                stylometric_min_cluster=5,
                jaccard_threshold=0.0,
                min_register_size=1,
                skip_viz=True,
            )

        raw = (output_dir / "cluster_assignments.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        assert isinstance(data, list)
        assert len(data) == self.N
        for entry in data:
            assert "paragraph_id" in entry
            assert "semantic_cluster" in entry
            assert "stylometric_cluster" in entry
