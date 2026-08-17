"""Tests for the pacing profiler and clustering modules."""

from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import pytest

from holler_ml.pacing.__main__ import main as pacing_main
from holler_ml.pacing.__main__ import run_pipeline as run_pacing_pipeline
from holler_ml.pacing.clustering import (
    build_rust_pacing_profile,
    cluster_pacing_shapes,
    compute_cluster_templates,
    resample_curves,
)
from holler_ml.pacing.profiler import (
    PACING_FEATURES,
    compute_pacing_curves,
    parse_work_name,
    summarize_curves,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(work_name: str, index: int, features: list[float]) -> dict:
    """Build a synthetic stylometry record."""
    return {
        "id": f"{work_name}_{index:04d}",
        "features": features,
        "feature_names": [f"feat_{i}" for i in range(len(features))],
    }


def _zero_features(n: int = 32) -> list[float]:
    return [0.0] * n


def _make_features(
    sentence_length: float = 10.0,
    ttr: float = 0.5,
    clause_count: float = 1.0,
    commas: float = 2.0,
    n: int = 32,
) -> list[float]:
    """Build a 32-element feature vector with controlled pacing features."""
    feats = [1.0] * n
    feats[PACING_FEATURES["sentence_length"]] = sentence_length
    feats[PACING_FEATURES["vocabulary_richness"]] = ttr
    feats[PACING_FEATURES["syntactic_complexity"]] = clause_count
    feats[PACING_FEATURES["clause_density"]] = commas
    return feats


def _make_work_records(
    work_name: str,
    n_paragraphs: int,
    sentence_lengths: list[float] | None = None,
) -> list[dict]:
    """Build synthetic records for a single work."""
    records = []
    for i in range(n_paragraphs):
        sl = sentence_lengths[i] if sentence_lengths else 10.0
        records.append(_make_record(work_name, i, _make_features(sentence_length=sl)))
    return records


# ---------------------------------------------------------------------------
# TestParseWorkName
# ---------------------------------------------------------------------------


class TestParseWorkName:
    def test_standard_id(self):
        assert parse_work_name("a_tale_of_two_cities_0042") == ("a_tale_of_two_cities", 42)

    def test_single_word_work(self):
        assert parse_work_name("dracula_0001") == ("dracula", 1)

    def test_zero_index(self):
        assert parse_work_name("moby_dick_0000") == ("moby_dick", 0)

    def test_large_index(self):
        work, idx = parse_work_name("war_and_peace_1234")
        assert work == "war_and_peace"
        assert idx == 1234

    def test_no_underscore_raises(self):
        with pytest.raises(ValueError):
            parse_work_name("nodivider")

    def test_non_digit_suffix_raises(self):
        with pytest.raises(ValueError):
            parse_work_name("some_work_abc")

    def test_index_not_padded(self):
        # Single digits fine too
        work, idx = parse_work_name("hamlet_5")
        assert work == "hamlet"
        assert idx == 5


# ---------------------------------------------------------------------------
# TestComputePacingCurves
# ---------------------------------------------------------------------------


class TestComputePacingCurves:
    def test_basic_curve_shape(self):
        """Synthetic records with linearly increasing sentence_length produce
        a curve that is monotonically non-decreasing after smoothing."""
        n = 20
        sentence_lengths = [float(i + 1) * 5 for i in range(n)]
        records = _make_work_records("hamlet", n, sentence_lengths=sentence_lengths)

        curves = compute_pacing_curves(records, smoothing_window=0.1)
        assert "hamlet" in curves

        sl_curve = curves["hamlet"]["curves"]["sentence_length"]
        values = [v for _, v in sl_curve]

        # The curve should be broadly increasing (allow small non-monotone steps
        # at the edges due to rolling mean edge behaviour)
        assert values[-1] > values[0], (
            f"Expected ascending curve, got start={values[0]:.2f} end={values[-1]:.2f}"
        )

    def test_short_work_skipped(self):
        """Works with fewer than 5 valid paragraphs are excluded."""
        records = _make_work_records("tiny", 3)
        curves = compute_pacing_curves(records)
        assert "tiny" not in curves

    def test_all_zero_paragraphs_filtered(self):
        """Paragraphs with all-zero features are counted as invalid and skipped."""
        records = []
        # 3 valid + 10 all-zero -> only 3 valid -> skipped
        for i in range(3):
            records.append(_make_record("zero_test", i, _make_features()))
        for i in range(3, 13):
            records.append(_make_record("zero_test", i, _zero_features()))

        curves = compute_pacing_curves(records)
        assert "zero_test" not in curves

    def test_all_zero_paragraphs_mixed_enough_valid(self):
        """If enough valid paragraphs remain after filtering zeros, include the work."""
        records = []
        for i in range(10):
            records.append(_make_record("mixed_work", i, _make_features()))
        for i in range(10, 15):
            records.append(_make_record("mixed_work", i, _zero_features()))

        curves = compute_pacing_curves(records)
        assert "mixed_work" in curves
        assert curves["mixed_work"]["paragraph_count"] == 10

    def test_velocity_computed(self):
        """Velocity (first derivative) is present and has correct length."""
        n = 20
        records = _make_work_records("velocitytest", n)
        curves = compute_pacing_curves(records)

        assert "velocitytest" in curves
        vel = curves["velocitytest"]["velocity"]["sentence_length"]
        # Velocity has one fewer point than the curve
        n_curve = len(curves["velocitytest"]["curves"]["sentence_length"])
        assert len(vel) == n_curve - 1

    def test_velocity_finite(self):
        """All velocity values are finite floats."""
        records = _make_work_records("finitetest", 20)
        curves = compute_pacing_curves(records)
        for feat_name in PACING_FEATURES:
            for pos, val in curves["finitetest"]["velocity"][feat_name]:
                assert math.isfinite(pos), "Non-finite position in velocity"
                assert math.isfinite(val), "Non-finite value in velocity"

    def test_multiple_works_separated(self):
        """Different works produce separate curve entries."""
        records = _make_work_records("frankenstein", 10) + _make_work_records("dracula", 10)
        curves = compute_pacing_curves(records)
        assert "frankenstein" in curves
        assert "dracula" in curves

    def test_normalized_positions_range(self):
        """Curve positions always span 0.0 to 1.0."""
        records = _make_work_records("ranges", 15)
        curves = compute_pacing_curves(records)
        for feat_name in PACING_FEATURES:
            positions = [p for p, _ in curves["ranges"]["curves"][feat_name]]
            assert positions[0] == pytest.approx(0.0, abs=1e-9)
            assert positions[-1] == pytest.approx(1.0, abs=1e-9)

    def test_paragraph_count_excludes_zeros(self):
        """paragraph_count reflects only non-zero paragraphs."""
        records = _make_work_records("counttest", 12)
        # Append some zeros
        for i in range(12, 17):
            records.append(_make_record("counttest", i, _zero_features()))

        curves = compute_pacing_curves(records)
        assert curves["counttest"]["paragraph_count"] == 12

    def test_output_json_serializable(self):
        """The output is fully JSON-serializable."""
        records = _make_work_records("serial", 10)
        curves = compute_pacing_curves(records)
        # Should not raise
        dumped = json.dumps(curves)
        reloaded = json.loads(dumped)
        assert "serial" in reloaded

    def test_empty_input(self):
        """Empty input returns empty dict."""
        curves = compute_pacing_curves([])
        assert curves == {}


# ---------------------------------------------------------------------------
# TestSummarizeCurves
# ---------------------------------------------------------------------------


class TestSummarizeCurves:
    def _make_curves_for_works(self, n_works: int, n_paragraphs: int = 20) -> dict:
        all_records: list[dict] = []
        for w in range(n_works):
            all_records.extend(_make_work_records(f"work_{w}", n_paragraphs))
        return compute_pacing_curves(all_records)

    def test_summary_keys(self):
        curves = self._make_curves_for_works(3)
        summary = summarize_curves(curves)
        for feat_name in PACING_FEATURES:
            assert feat_name in summary

    def test_summary_stats_shape(self):
        curves = self._make_curves_for_works(3)
        summary = summarize_curves(curves)
        for feat_name, stats in summary.items():
            assert len(stats["positions"]) == 100
            assert len(stats["mean"]) == 100
            assert len(stats["std"]) == 100
            assert len(stats["min"]) == 100
            assert len(stats["max"]) == 100

    def test_empty_input(self):
        assert summarize_curves({}) == {}


# ---------------------------------------------------------------------------
# TestResampleCurves
# ---------------------------------------------------------------------------


class TestResampleCurves:
    def _make_curves(self, n_works: int = 5, n_paragraphs: int = 20) -> dict:
        all_records: list[dict] = []
        for w in range(n_works):
            all_records.extend(_make_work_records(f"work_{w}", n_paragraphs))
        return compute_pacing_curves(all_records)

    def test_output_shape(self):
        """Resampled matrix has correct dimensions."""
        n_works = 5
        n_points = 20
        curves = self._make_curves(n_works=n_works)

        work_names, matrix = resample_curves(curves, n_points=n_points)

        n_feat = len(PACING_FEATURES)
        # 4 features * n_points (curve) + 4 features * (n_points - 1) (velocity)
        expected_dims = n_feat * n_points + n_feat * (n_points - 1)

        assert len(work_names) == n_works
        assert matrix.shape == (n_works, expected_dims), (
            f"Expected ({n_works}, {expected_dims}), got {matrix.shape}"
        )

    def test_deterministic(self):
        """Same input produces same output."""
        curves = self._make_curves()
        names1, mat1 = resample_curves(curves)
        names2, mat2 = resample_curves(curves)

        assert names1 == names2
        np.testing.assert_array_equal(mat1, mat2)

    def test_empty_input(self):
        names, matrix = resample_curves({})
        assert names == []
        assert matrix.shape[0] == 0

    def test_all_values_finite(self):
        """Matrix contains only finite values."""
        curves = self._make_curves()
        _, matrix = resample_curves(curves)
        assert np.all(np.isfinite(matrix)), "Non-finite values in resampled matrix"


# ---------------------------------------------------------------------------
# TestClusterPacingShapes
# ---------------------------------------------------------------------------


class TestClusterPacingShapes:
    def _ascending_work(self, name: str, n: int = 30) -> dict:
        """Work with strongly ascending sentence length."""
        lengths = [float(i + 1) * 3 for i in range(n)]
        return _make_work_records(name, n, sentence_lengths=lengths)

    def _flat_work(self, name: str, n: int = 30) -> dict:
        """Work with flat sentence length."""
        return _make_work_records(name, n, sentence_lengths=[10.0] * n)

    def _descending_work(self, name: str, n: int = 30) -> dict:
        """Work with strongly descending sentence length."""
        lengths = [float(n - i) * 3 for i in range(n)]
        return _make_work_records(name, n, sentence_lengths=lengths)

    def test_basic_clustering_runs(self):
        """cluster_pacing_shapes runs without error and returns expected keys."""
        curves = compute_pacing_curves(
            self._ascending_work("asc_1")
            + self._flat_work("flat_1")
            + self._flat_work("flat_2")
            + self._descending_work("desc_1")
        )
        work_names, matrix = resample_curves(curves)
        result = cluster_pacing_shapes(work_names, matrix, min_cluster_size=2)

        assert "work_assignments" in result
        assert "n_clusters" in result
        assert "cluster_templates" in result
        assert len(result["work_assignments"]) == len(work_names)

    def test_single_work_forms_one_cluster(self):
        result = cluster_pacing_shapes(["only"], np.zeros((1, 4), dtype=np.float32))
        assert result["work_assignments"] == [{"work": "only", "cluster": 0}]
        assert result["n_clusters"] == 1

    def test_work_assignments_cover_all_works(self):
        """Every work in the input appears in work_assignments."""
        records = (
            self._ascending_work("a1")
            + self._ascending_work("a2")
            + self._flat_work("f1")
            + self._flat_work("f2")
            + self._descending_work("d1")
        )
        curves = compute_pacing_curves(records)
        work_names, matrix = resample_curves(curves)
        result = cluster_pacing_shapes(work_names, matrix, min_cluster_size=2)

        assigned_works = {e["work"] for e in result["work_assignments"]}
        assert assigned_works == set(work_names)

    def test_cluster_labels_are_ints(self):
        """All cluster assignments are plain Python ints."""
        records = (
            self._flat_work("f1")
            + self._flat_work("f2")
            + self._ascending_work("a1")
            + self._ascending_work("a2")
            + self._descending_work("d1")
        )
        curves = compute_pacing_curves(records)
        work_names, matrix = resample_curves(curves)
        result = cluster_pacing_shapes(work_names, matrix, min_cluster_size=2)

        for entry in result["work_assignments"]:
            assert isinstance(entry["cluster"], int)

    def test_no_noise_in_output(self):
        """No work should be assigned to cluster -1 (noise is reassigned)."""
        records = (
            self._flat_work("f1")
            + self._flat_work("f2")
            + self._ascending_work("a1")
            + self._ascending_work("a2")
            + self._descending_work("d1")
            + self._descending_work("d2")
        )
        curves = compute_pacing_curves(records)
        work_names, matrix = resample_curves(curves)
        result = cluster_pacing_shapes(work_names, matrix, min_cluster_size=2)

        for entry in result["work_assignments"]:
            assert entry["cluster"] != -1, "Found noise point (-1) in assignments"


# ---------------------------------------------------------------------------
# TestComputeClusterTemplates
# ---------------------------------------------------------------------------


class TestComputeClusterTemplates:
    def test_templates_have_mean_curves(self):
        """Each template contains mean_curves and mean_velocity for all features."""
        records = []
        for i in range(3):
            records.extend(_make_work_records(f"group0_work{i}", 20))
        for i in range(3):
            records.extend(_make_work_records(f"group1_work{i}", 20))

        curves = compute_pacing_curves(records)
        assignments = [{"work": f"group0_work{i}", "cluster": 0} for i in range(3)] + [
            {"work": f"group1_work{i}", "cluster": 1} for i in range(3)
        ]
        templates = compute_cluster_templates(curves, assignments, n_points=20)

        assert "0" in templates
        assert "1" in templates
        for cl_key in ("0", "1"):
            t = templates[cl_key]
            assert "works" in t
            assert "mean_curves" in t
            assert "mean_velocity" in t
            for feat_name in PACING_FEATURES:
                assert feat_name in t["mean_curves"]
                assert feat_name in t["mean_velocity"]

    def test_template_curve_length(self):
        """Mean curves have exactly n_points entries."""
        records = []
        for i in range(4):
            records.extend(_make_work_records(f"wk{i}", 20))

        curves = compute_pacing_curves(records)
        assignments = [{"work": f"wk{i}", "cluster": 0} for i in range(4)]
        templates = compute_cluster_templates(curves, assignments, n_points=15)

        for feat_name in PACING_FEATURES:
            assert len(templates["0"]["mean_curves"][feat_name]) == 15
            assert len(templates["0"]["mean_velocity"][feat_name]) == 14

    def test_empty_assignments(self):
        """Empty assignments produce empty templates."""
        templates = compute_cluster_templates({}, [], n_points=20)
        assert templates == {}


class TestRustPacingProfile:
    def test_exact_rust_shape_uses_only_runtime_features(self):
        template = {
            "mean_curves": {
                "sentence_length": [(0.0, 10.0), (1.0, 20.0)],
                "vocabulary_richness": [(0.0, 0.4), (1.0, 0.6)],
                "syntactic_complexity": [(0.0, 1.0), (1.0, 2.0)],
                "clause_density": [(0.0, 99.0), (1.0, 99.0)],
            }
        }

        profile = build_rust_pacing_profile("7", template)

        assert profile == {
            "schema_version": 1,
            "source_cluster": "pacing_cluster:7",
            "targets": [
                {
                    "normalized_position": 0.0,
                    "sentence_length": 10.0,
                    "vocabulary_richness": 0.4,
                    "syntactic_complexity": 1.0,
                },
                {
                    "normalized_position": 1.0,
                    "sentence_length": 20.0,
                    "vocabulary_richness": 0.6,
                    "syntactic_complexity": 2.0,
                },
            ],
        }

    def test_rejects_misaligned_runtime_curves(self):
        template = {
            "mean_curves": {
                "sentence_length": [(0.0, 10.0), (1.0, 20.0)],
                "vocabulary_richness": [(0.0, 0.4)],
                "syntactic_complexity": [(0.0, 1.0), (1.0, 2.0)],
            }
        }

        with pytest.raises(ValueError, match="same positions"):
            build_rust_pacing_profile("7", template)

    def test_fit_metadata_and_assignments_are_seeded(self):
        matrix = np.array(
            [
                [0.0, 0.0],
                [0.1, 0.0],
                [9.9, 10.0],
                [10.0, 10.0],
            ],
            dtype=np.float32,
        )
        names = ["a", "b", "c", "d"]

        first = cluster_pacing_shapes(names, matrix, random_state=17)
        second = cluster_pacing_shapes(names, matrix, random_state=17)

        assert first == second
        assert first["fit_state"]["random_seed"] == 17
        assert first["fit_state"]["n_jobs"] == 1


class TestPacingRunStage:
    @staticmethod
    def _write_input(path):
        records = _make_work_records("alpha", 5) + _make_work_records("beta", 5)
        path.write_text(json.dumps(records), encoding="utf-8")

    @staticmethod
    def _one_cluster(work_names, _matrix, **_kwargs):
        return {
            "work_assignments": [
                {"work": work_name, "cluster": 0} for work_name in work_names
            ],
            "cluster_templates": {},
            "n_clusters": 1,
            "fit_state": {
                "algorithm": "test_one_cluster",
                "random_seed": 42,
                "n_jobs": 1,
            },
        }

    def test_run_cli_profiles_clusters_and_materializes_deterministically(
        self, tmp_path, monkeypatch
    ):
        input_path = tmp_path / "stylometry.json"
        output_dir = tmp_path / "pacing"
        self._write_input(input_path)
        monkeypatch.setattr(
            "holler_ml.pacing.clustering.cluster_pacing_shapes",
            self._one_cluster,
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "holler_ml.pacing",
                "run",
                str(input_path),
                str(output_dir),
                "--min-paragraphs",
                "5",
            ],
        )

        pacing_main()
        first_manifest_bytes = (output_dir / "manifest.json").read_bytes()
        manifest = json.loads(first_manifest_bytes)

        assert manifest["artifact"] == "hoot.pacing"
        assert manifest["inputs"] == [
            {
                "name": "stylometry.json",
                "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            }
        ]
        assert manifest["runtime_profiles"] == [
            {
                "cluster": "0",
                "source_cluster": "pacing_cluster:0",
                "path": "pacing_profile_cluster_0.json",
            }
        ]
        declared = {entry["path"] for entry in manifest["outputs"]}
        assert declared == {
            "_index.json",
            "_summary.json",
            "alpha.json",
            "beta.json",
            "pacing_clusters.json",
            "pacing_profile_cluster_0.json",
        }
        assert all((output_dir / path).is_file() for path in declared)
        runtime = json.loads(
            (output_dir / "pacing_profile_cluster_0.json").read_text(encoding="utf-8")
        )
        assert set(runtime) == {"schema_version", "source_cluster", "targets"}
        assert runtime["targets"]

        pacing_main()
        assert (output_dir / "manifest.json").read_bytes() == first_manifest_bytes

    def test_run_removes_stale_success_manifest_before_cluster_failure(
        self, tmp_path, monkeypatch
    ):
        input_path = tmp_path / "stylometry.json"
        output_dir = tmp_path / "pacing"
        output_dir.mkdir()
        (output_dir / "manifest.json").write_text('{"status":"complete"}', encoding="utf-8")
        self._write_input(input_path)

        def fail_cluster(*_args, **_kwargs):
            raise ValueError("cluster fit failed")

        monkeypatch.setattr(
            "holler_ml.pacing.clustering.cluster_pacing_shapes",
            fail_cluster,
        )

        with pytest.raises(ValueError, match="cluster fit failed"):
            run_pacing_pipeline(input_path, output_dir)

        assert not (output_dir / "manifest.json").exists()
