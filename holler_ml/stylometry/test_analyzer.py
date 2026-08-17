from __future__ import annotations

import json
import math

import pytest

from holler_ml.stylometry.analyzer import (
    FEATURE_NAMES,
    _syllable_fallback,
    analyze_paragraph,
    analyze_paragraphs,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MULTI_SENTENCE_PARAGRAPH = (
    "The old lighthouse stood at the edge of the cliff, its beam cutting through "
    "the fog in slow, measured arcs. Below, the sea churned against the rocks with "
    "a sound like distant thunder, indifferent to the ships that passed in the night. "
    "She had climbed these stairs a hundred times, and each time the view at the top "
    "surprised her with its particular loneliness. There was nothing out there except "
    "water and more water, stretching to a horizon that kept retreating as you approached it."
)

SINGLE_SENTENCE = "The cat sat on the mat near the window."

SHORT_TEXT_UNDER_5 = "Hello world."

SHORT_BUT_VALID = "The quick brown fox jumped over the lazy dog yesterday morning."


# ---------------------------------------------------------------------------
# Feature count and finiteness
# ---------------------------------------------------------------------------


class TestBasicAnalysis:
    def test_feature_count_matches_feature_names(self):
        features = analyze_paragraph(MULTI_SENTENCE_PARAGRAPH)
        assert len(features) == len(FEATURE_NAMES), (
            f"Feature vector length {len(features)} != FEATURE_NAMES length {len(FEATURE_NAMES)}"
        )

    def test_all_features_are_finite_floats(self):
        features = analyze_paragraph(MULTI_SENTENCE_PARAGRAPH)
        for name, val in zip(FEATURE_NAMES, features):
            assert isinstance(val, float), f"{name}: expected float, got {type(val)}"
            assert math.isfinite(val), f"{name}: got non-finite value {val}"

    def test_sentence_count_positive(self):
        features = analyze_paragraph(MULTI_SENTENCE_PARAGRAPH)
        idx = FEATURE_NAMES.index("sentence_count")
        assert features[idx] > 0.0, "sentence_count should be > 0"

    def test_sentence_count_roughly_correct(self):
        features = analyze_paragraph(MULTI_SENTENCE_PARAGRAPH)
        idx = FEATURE_NAMES.index("sentence_count")
        # The paragraph has 4 sentences
        assert features[idx] == pytest.approx(4.0, abs=1.0)


# ---------------------------------------------------------------------------
# Short text: all zeros
# ---------------------------------------------------------------------------


class TestShortText:
    def test_very_short_returns_all_zeros(self):
        features = analyze_paragraph(SHORT_TEXT_UNDER_5)
        assert all(v == 0.0 for v in features), (
            f"Expected all zeros for short text, got: {features}"
        )

    def test_very_short_returns_correct_length(self):
        features = analyze_paragraph(SHORT_TEXT_UNDER_5)
        assert len(features) == len(FEATURE_NAMES)

    def test_single_word_returns_all_zeros(self):
        features = analyze_paragraph("Word.")
        assert all(v == 0.0 for v in features)


# ---------------------------------------------------------------------------
# Single sentence: variance features are 0.0
# ---------------------------------------------------------------------------


class TestSingleSentence:
    def test_sentence_length_variance_is_zero(self):
        features = analyze_paragraph(SINGLE_SENTENCE)
        idx = FEATURE_NAMES.index("sentence_length_variance")
        assert features[idx] == 0.0, (
            f"sentence_length_variance should be 0.0 for single sentence, got {features[idx]}"
        )

    def test_sentence_rhythm_variance_is_zero(self):
        features = analyze_paragraph(SINGLE_SENTENCE)
        idx = FEATURE_NAMES.index("sentence_rhythm_variance")
        assert features[idx] == 0.0, (
            f"sentence_rhythm_variance should be 0.0 for single sentence, got {features[idx]}"
        )

    def test_sentence_count_is_one(self):
        features = analyze_paragraph(SINGLE_SENTENCE)
        idx = FEATURE_NAMES.index("sentence_count")
        assert features[idx] == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------------------
# Syllable fallback
# ---------------------------------------------------------------------------


class TestSyllableFallback:
    def test_simple_words(self):
        # "cat" -> 1 syllable
        assert _syllable_fallback("cat") == 1
        # "hello" -> 2 syllables
        assert _syllable_fallback("hello") == 2
        # "beautiful" -> 3 syllables (b-eau-ti-ful, heuristic: beau-ti-ful -> 3)
        result = _syllable_fallback("beautiful")
        assert result >= 2, f"'beautiful' should have >= 2 syllables, got {result}"

    def test_empty_string(self):
        assert _syllable_fallback("") == 1

    def test_silent_e(self):
        # "make" -> 1 syllable (silent e rule: ma-ke -> 2 - 1 = 1)
        result = _syllable_fallback("make")
        assert result == 1, f"'make' with silent e should be 1, got {result}"

    def test_single_vowel_word(self):
        # "a" -> 1 syllable
        assert _syllable_fallback("a") == 1

    def test_minimum_one(self):
        # Even consonant-only strings get at least 1
        assert _syllable_fallback("xyz") == 1

    def test_multisyllabic(self):
        # "education" -> 4 syllables (e-du-ca-tion)
        result = _syllable_fallback("education")
        assert result >= 3, f"'education' should have >= 3 syllables, got {result}"


# ---------------------------------------------------------------------------
# Output JSON schema
# ---------------------------------------------------------------------------


class TestOutputSchema:
    def test_analyze_paragraphs_output_schema(self):
        paragraphs = [
            {"id": "para_001", "text": MULTI_SENTENCE_PARAGRAPH},
            {"id": "para_002", "text": SHORT_BUT_VALID},
        ]
        results = analyze_paragraphs(paragraphs)

        assert isinstance(results, list)
        assert len(results) == 2

        for entry in results:
            assert "id" in entry, "Missing 'id' key"
            assert "features" in entry, "Missing 'features' key"
            assert "feature_names" in entry, "Missing 'feature_names' key"
            assert isinstance(entry["features"], list)
            assert isinstance(entry["feature_names"], list)
            assert len(entry["features"]) == len(FEATURE_NAMES)
            assert entry["feature_names"] == FEATURE_NAMES

    def test_output_is_json_serializable(self):
        paragraphs = [{"id": "x", "text": MULTI_SENTENCE_PARAGRAPH}]
        results = analyze_paragraphs(paragraphs)
        # Should not raise
        serialized = json.dumps(results)
        reloaded = json.loads(serialized)
        assert reloaded[0]["id"] == "x"
        assert len(reloaded[0]["features"]) == len(FEATURE_NAMES)

    def test_id_passthrough(self):
        uid = "unique-para-id-abc123"
        results = analyze_paragraphs([{"id": uid, "text": MULTI_SENTENCE_PARAGRAPH}])
        assert results[0]["id"] == uid


# ---------------------------------------------------------------------------
# FEATURE_NAMES invariants
# ---------------------------------------------------------------------------


class TestFeatureNames:
    def test_no_duplicates(self):
        assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)), (
            f"Duplicate feature names found: "
            f"{[n for n in FEATURE_NAMES if FEATURE_NAMES.count(n) > 1]}"
        )

    def test_expected_count(self):
        assert len(FEATURE_NAMES) == 32

    def test_all_strings(self):
        for name in FEATURE_NAMES:
            assert isinstance(name, str) and name, f"Invalid feature name: {name!r}"

    def test_known_names_present(self):
        required = [
            "sentence_count",
            "ttr",
            "mtld",
            "mean_dependency_distance",
            "readability_flesch_kincaid",
            "lexical_density",
        ]
        for name in required:
            assert name in FEATURE_NAMES, f"Expected feature '{name}' not in FEATURE_NAMES"
