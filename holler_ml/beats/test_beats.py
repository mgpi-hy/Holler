"""Tests for beat extraction and template computation."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from holler_ml.beats.extractor import (
    ALL_BEAT_TYPES,
    KINETIC_BEATS,
    STATIC_BEATS,
    reassemble_work,
    sample_long_work,
    format_work_text,
    extract_json_from_response,
)
from holler_ml.beats.templates import (
    compute_templates_by_desire_type,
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
