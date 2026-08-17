"""Tests for beat extraction and template computation."""

from __future__ import annotations

import json
import sys

import pytest

from holler_ml.beats.__main__ import main as beats_main
from holler_ml.beats.__main__ import run_pipeline as run_beats_pipeline
from holler_ml.beats.extractor import (
    ALL_BEAT_TYPES,
    KINETIC_BEATS,
    STATIC_BEATS,
    extract_all_beats,
    extract_json_from_response,
    format_work_text,
    reassemble_work,
    sample_long_work,
)
from holler_ml.beats.templates import (
    compute_templates_by_desire_type,
    materialize_templates,
    select_template_beats,
)

# ---------------------------------------------------------------------------
# reassemble_work
# ---------------------------------------------------------------------------


class TestReassembleWork:
    def test_extracts_correct_work(self):
        corpus = [
            {"id": "moby_dick_0000", "text": "Call me Ishmael."},
            {"id": "moby_dick_0001", "text": "Some years ago."},
            {"id": "dracula_0000", "text": "3 May. Bistritz."},
        ]
        result = reassemble_work(corpus, "moby_dick")
        assert len(result) == 2
        assert result[0]["index"] == 0
        assert result[1]["index"] == 1

    def test_sorted_by_index(self):
        corpus = [
            {"id": "test_0002", "text": "Third."},
            {"id": "test_0000", "text": "First."},
            {"id": "test_0001", "text": "Second."},
        ]
        result = reassemble_work(corpus, "test")
        assert [r["index"] for r in result] == [0, 1, 2]

    def test_no_match_returns_empty(self):
        corpus = [{"id": "other_0000", "text": "Nope."}]
        assert reassemble_work(corpus, "test") == []


# ---------------------------------------------------------------------------
# sample_long_work
# ---------------------------------------------------------------------------


class TestSampleLongWork:
    def test_short_work_unchanged(self):
        paras = [{"text": f"p{i}"} for i in range(100)]
        sampled, indices = sample_long_work(paras, max_paragraphs=500)
        assert len(sampled) == 100
        assert indices == list(range(100))

    def test_long_work_sampled(self):
        paras = [{"text": f"p{i}"} for i in range(1000)]
        sampled, indices = sample_long_work(paras, max_paragraphs=100)
        assert len(sampled) == 100
        assert len(indices) == 100
        # First element should be paragraph 0
        assert indices[0] == 0
        # Last element should be paragraph 999
        assert indices[-1] == 999

    def test_preserves_start_and_end(self):
        paras = [{"text": f"p{i}"} for i in range(2000)]
        sampled, indices = sample_long_work(paras, max_paragraphs=500)
        # Start paragraphs present
        assert 0 in indices
        assert 1 in indices
        # End paragraphs present
        assert 1999 in indices
        assert 1998 in indices


# ---------------------------------------------------------------------------
# format_work_text
# ---------------------------------------------------------------------------


class TestFormatWorkText:
    def test_numbered_paragraphs(self):
        paras = [
            {"text": "First paragraph."},
            {"text": "Second paragraph."},
        ]
        result = format_work_text(paras)
        assert "[0] First paragraph." in result
        assert "[1] Second paragraph." in result
        assert "\n\n" in result


# ---------------------------------------------------------------------------
# extract_json_from_response
# ---------------------------------------------------------------------------


class TestExtractJson:
    def test_direct_json(self):
        text = '{"beats": [], "desire_type": "Knowledge"}'
        result = extract_json_from_response(text)
        assert result["desire_type"] == "Knowledge"

    def test_markdown_fence(self):
        text = 'Here is the result:\n```json\n{"beats": []}\n```'
        result = extract_json_from_response(text)
        assert "beats" in result

    def test_embedded_json(self):
        text = 'The analysis shows: {"beats": [{"beat_type": "Climax"}]} which is interesting.'
        result = extract_json_from_response(text)
        assert result["beats"][0]["beat_type"] == "Climax"

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="Could not extract JSON"):
            extract_json_from_response("no json here at all")


# ---------------------------------------------------------------------------
# Beat type constants
# ---------------------------------------------------------------------------


class TestBeatTypes:
    def test_kinetic_count(self):
        assert len(KINETIC_BEATS) == 8

    def test_static_count(self):
        assert len(STATIC_BEATS) == 5

    def test_all_combined(self):
        assert len(ALL_BEAT_TYPES) == 13
        assert set(ALL_BEAT_TYPES) == set(KINETIC_BEATS) | set(STATIC_BEATS)

    def test_no_duplicates(self):
        assert len(ALL_BEAT_TYPES) == len(set(ALL_BEAT_TYPES))


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------


class TestComputeTemplates:
    def _make_extractions(self):
        return [
            {
                "work": "work_a",
                "desire_type": "Acquisition",
                "beats": [
                    {"beat_type": "DesireEstablished", "normalized_position": 0.1},
                    {"beat_type": "Climax", "normalized_position": 0.8},
                ],
            },
            {
                "work": "work_b",
                "desire_type": "Acquisition",
                "beats": [
                    {"beat_type": "DesireEstablished", "normalized_position": 0.15},
                    {"beat_type": "Climax", "normalized_position": 0.85},
                    {"beat_type": "Aftermath", "normalized_position": 0.95},
                ],
            },
            {
                "work": "work_c",
                "desire_type": "Being",
                "beats": [
                    {"beat_type": "Recognition", "normalized_position": 0.2},
                    {"beat_type": "Deepening", "normalized_position": 0.5},
                ],
            },
        ]

    def test_groups_by_desire_type(self):
        templates = compute_templates_by_desire_type(self._make_extractions())
        assert "Acquisition" in templates
        assert "Being" in templates
        assert templates["Acquisition"]["n_works"] == 2
        assert templates["Being"]["n_works"] == 1

    def test_mean_positions(self):
        templates = compute_templates_by_desire_type(self._make_extractions())
        acq = templates["Acquisition"]
        # DesireEstablished: mean of 0.1 and 0.15 = 0.125
        assert acq["beats"]["DesireEstablished"]["mean_position"] == pytest.approx(0.125, abs=0.001)
        # Climax: mean of 0.8 and 0.85 = 0.825
        assert acq["beats"]["Climax"]["mean_position"] == pytest.approx(0.825, abs=0.001)

    def test_frequency(self):
        templates = compute_templates_by_desire_type(self._make_extractions())
        acq = templates["Acquisition"]
        # DesireEstablished appears in 2/2 works
        assert acq["beats"]["DesireEstablished"]["frequency"] == 1.0
        # Aftermath appears in 1/2 works
        assert acq["beats"]["Aftermath"]["frequency"] == 0.5

    def test_frequency_counts_distinct_works_not_repeated_occurrences(self):
        extractions = [
            {
                "work": "one",
                "desire_type": "Being",
                "beats": [
                    {"beat_type": "Recognition", "normalized_position": 0.1},
                    {"beat_type": "Recognition", "normalized_position": 0.2},
                ],
            }
        ]
        stats = compute_templates_by_desire_type(extractions)["Being"]["beats"]["Recognition"]
        assert stats["frequency"] == 1.0
        assert stats["count"] == 2

    def test_empty_desire_type_excluded(self):
        extractions = [{"work": "w", "desire_type": "", "beats": []}]
        templates = compute_templates_by_desire_type(extractions)
        assert len(templates) == 0


class TestSelectTemplateBeats:
    def test_filters_by_frequency(self):
        template = {
            "beats": {
                "Climax": {"mean_position": 0.8, "frequency": 0.9, "count": 9},
                "Aftermath": {"mean_position": 0.95, "frequency": 0.1, "count": 1},
            }
        }
        beats = select_template_beats(template, min_frequency=0.3)
        assert len(beats) == 1
        assert beats[0]["beat_type"] == "Climax"

    def test_sorted_by_position(self):
        template = {
            "beats": {
                "Climax": {"mean_position": 0.8, "frequency": 0.9, "count": 9},
                "DesireEstablished": {"mean_position": 0.1, "frequency": 0.8, "count": 8},
            }
        }
        beats = select_template_beats(template, min_frequency=0.3)
        assert beats[0]["beat_type"] == "DesireEstablished"
        assert beats[1]["beat_type"] == "Climax"

    def test_max_beats_limit(self):
        template = {
            "beats": {
                f"beat_{i}": {"mean_position": i * 0.1, "frequency": 0.9, "count": 9}
                for i in range(12)
            }
        }
        beats = select_template_beats(template, min_frequency=0.0, max_beats=5)
        assert len(beats) == 5


class TestExtractionCompleteness:
    def test_one_failed_work_blocks_summary(self, tmp_path, monkeypatch):
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(
            json.dumps(
                [
                    {"id": "good_0000", "text": "one"},
                    {"id": "bad_0000", "text": "two"},
                ]
            ),
            encoding="utf-8",
        )
        output_dir = tmp_path / "beats"
        output_dir.mkdir()
        (output_dir / "_summary.json").write_text(
            json.dumps({"status": "complete", "works_processed": 99}),
            encoding="utf-8",
        )

        def fake_process(_corpus, work_name, *_args):
            if work_name == "bad":
                raise RuntimeError("provider failed")
            return {"work": work_name, "beats": [], "desire_type": "Being"}

        monkeypatch.setattr("holler_ml.beats.extractor._process_single_work", fake_process)

        with pytest.raises(RuntimeError, match="bad"):
            extract_all_beats(corpus_path, output_dir)

        assert not (output_dir / "_summary.json").exists()
        failures = json.loads((output_dir / "_failures.json").read_text(encoding="utf-8"))
        assert failures == {
            "schema_version": 1,
            "status": "failed",
            "failures": [{"work": "bad", "error": "provider failed"}],
        }

    def test_acknowledged_partial_run_records_failures(self, tmp_path, monkeypatch):
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(
            json.dumps(
                [
                    {"id": "good_0000", "text": "one"},
                    {"id": "bad_0000", "text": "two"},
                ]
            ),
            encoding="utf-8",
        )
        output_dir = tmp_path / "beats"

        def fake_process(_corpus, work_name, *_args):
            if work_name == "bad":
                raise RuntimeError("provider failed")
            return {"work": work_name, "beats": [], "desire_type": "Being"}

        monkeypatch.setattr("holler_ml.beats.extractor._process_single_work", fake_process)

        result = extract_all_beats(corpus_path, output_dir, allow_partial=True)

        assert [entry["work"] for entry in result] == ["good"]
        summary = json.loads((output_dir / "_summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "partial"
        assert summary["works_requested"] == 2
        assert summary["failures"] == [{"work": "bad", "error": "provider failed"}]


class TestTemplateMaterialization:
    def test_requires_complete_extraction_summary(self, tmp_path):
        beats_dir = tmp_path / "beats"
        beats_dir.mkdir()
        (beats_dir / "work_beats.json").write_text(
            json.dumps({"work": "work", "desire_type": "Being", "beats": []}),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="complete extraction summary"):
            materialize_templates(beats_dir, tmp_path / "templates")

    def test_materializes_rust_templates_and_manifest(self, tmp_path):
        beats_dir = tmp_path / "beats"
        beats_dir.mkdir()
        extraction = {
            "work": "work",
            "desire_type": "Being",
            "beats": [
                {"beat_type": "Recognition", "normalized_position": 0.25},
                {"beat_type": "Dissolution", "normalized_position": 0.9},
            ],
        }
        (beats_dir / "work_beats.json").write_text(json.dumps(extraction), encoding="utf-8")
        (beats_dir / "_summary.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "complete",
                    "works_requested": 1,
                    "works_processed": 1,
                    "failures": [],
                    "model": "claude-opus-test",
                    "works": [{"work": "work", "beats": 2, "desire_type": "Being"}],
                }
            ),
            encoding="utf-8",
        )

        manifest = materialize_templates(beats_dir, tmp_path / "templates")

        runtime_path = tmp_path / "templates" / "beat_template_being.json"
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        assert set(runtime) == {"schema_version", "source_cluster", "desire_type", "beats"}
        assert runtime["schema_version"] == 1
        assert runtime["source_cluster"] == "desire_type:Being"
        assert runtime["desire_type"] == "Being"
        assert [beat["beat_type"] for beat in runtime["beats"]] == [
            "Recognition",
            "Dissolution",
        ]
        assert {beat["layer"] for beat in runtime["beats"]} == {"Surface"}
        assert manifest["artifact"] == "hoot.beat_templates"
        assert manifest["source_model"] == "claude-opus-test"
        assert manifest["outputs"][0]["path"] == "beat_template_being.json"
        assert (tmp_path / "templates" / "manifest.json").exists()


class TestBeatsRunStage:
    @staticmethod
    def _write_corpus(path):
        path.write_text(
            json.dumps([{"id": "work_0000", "text": "A single turning point."}]),
            encoding="utf-8",
        )

    @staticmethod
    def _fake_extract(paragraphs, work_name, model):
        assert model == "claude-test"
        return {
            "work": work_name,
            "total_paragraphs": len(paragraphs),
            "sampled": False,
            "desire_type": "Being",
            "desire": "To understand.",
            "obstacle": "Uncertainty.",
            "beats": [
                {
                    "beat_type": "Recognition",
                    "paragraph_index": 0,
                    "normalized_position": 0.5,
                    "description": "Understanding shifts.",
                    "layer": "epistemic",
                }
            ],
        }

    def test_run_cli_extracts_and_materializes_deterministically(
        self, tmp_path, monkeypatch
    ):
        corpus_path = tmp_path / "corpus.json"
        output_dir = tmp_path / "beats"
        self._write_corpus(corpus_path)
        monkeypatch.setattr(
            "holler_ml.beats.extractor.extract_beats_for_work",
            self._fake_extract,
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "holler_ml.beats",
                "run",
                str(corpus_path),
                str(output_dir),
                "--model",
                "claude-test",
                "--workers",
                "1",
            ],
        )

        beats_main()
        first_manifest_bytes = (output_dir / "manifest.json").read_bytes()
        manifest = json.loads(first_manifest_bytes)

        assert manifest["artifact"] == "hoot.beat_templates"
        assert manifest["source_model"] == "claude-test"
        assert manifest["runtime_templates"] == ["beat_template_being.json"]
        assert {entry["name"] for entry in manifest["inputs"]} == {
            "_failures.json",
            "_summary.json",
            "corpus.json",
            "work_beats.json",
        }
        declared = {entry["path"] for entry in manifest["outputs"]}
        assert declared == {"beat_analysis.json", "beat_template_being.json"}
        assert all((output_dir / path).is_file() for path in declared)
        runtime = json.loads(
            (output_dir / "beat_template_being.json").read_text(encoding="utf-8")
        )
        assert set(runtime) == {
            "schema_version",
            "source_cluster",
            "desire_type",
            "beats",
        }

        beats_main()
        assert (output_dir / "manifest.json").read_bytes() == first_manifest_bytes

    def test_run_removes_stale_success_manifest_before_extraction_failure(
        self, tmp_path, monkeypatch
    ):
        corpus_path = tmp_path / "corpus.json"
        output_dir = tmp_path / "beats"
        output_dir.mkdir()
        (output_dir / "manifest.json").write_text('{"status":"complete"}', encoding="utf-8")
        self._write_corpus(corpus_path)

        def fail_extract(*_args, **_kwargs):
            raise RuntimeError("provider failed")

        monkeypatch.setattr(
            "holler_ml.beats.extractor.extract_beats_for_work",
            fail_extract,
        )

        with pytest.raises(RuntimeError, match="work"):
            run_beats_pipeline(
                corpus_path,
                output_dir,
                model="claude-test",
                max_workers=1,
            )

        assert not (output_dir / "manifest.json").exists()
        assert not (output_dir / "beat_analysis.json").exists()

    def test_run_rejects_cached_extraction_from_changed_corpus(
        self, tmp_path, monkeypatch
    ):
        corpus_path = tmp_path / "corpus.json"
        output_dir = tmp_path / "beats"
        self._write_corpus(corpus_path)
        monkeypatch.setattr(
            "holler_ml.beats.extractor.extract_beats_for_work",
            self._fake_extract,
        )
        run_beats_pipeline(
            corpus_path,
            output_dir,
            model="claude-test",
            max_workers=1,
        )

        corpus_path.write_text(
            json.dumps([{"id": "work_0000", "text": "The source changed."}]),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="work"):
            run_beats_pipeline(
                corpus_path,
                output_dir,
                model="claude-test",
                max_workers=1,
            )

        assert not (output_dir / "manifest.json").exists()

    def test_work_identifier_cannot_escape_stage_output(self, tmp_path, monkeypatch):
        corpus_path = tmp_path / "corpus.json"
        corpus_path.write_text(
            json.dumps([{"id": "../escape_0000", "text": "Contained."}]),
            encoding="utf-8",
        )
        output_dir = tmp_path / "beats"
        monkeypatch.setattr(
            "holler_ml.beats.extractor.extract_beats_for_work",
            self._fake_extract,
        )

        run_beats_pipeline(
            corpus_path,
            output_dir,
            model="claude-test",
            max_workers=1,
        )

        assert (output_dir / ".._escape_beats.json").is_file()
        assert not (tmp_path / "escape_beats.json").exists()
