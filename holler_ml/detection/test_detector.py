"""Tests for the detection module. No real API calls; all requests are mocked."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response(status_code: int, json_data: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status = MagicMock()
    return resp


# ---------------------------------------------------------------------------
# PangramDetector
# ---------------------------------------------------------------------------


class TestPangramDetector:
    def test_detect_ai_text(self):
        from holler_ml.detection.detector import PangramDetector

        api_response = {"ai_likelihood": 0.92, "details": "some_data"}
        mock_resp = _make_response(200, api_response)

        with patch("requests.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = PangramDetector("test-key")
            result = detector.detect("This text was definitely written by an AI.")

        assert result.detector == "pangram"
        assert result.score == pytest.approx(0.92)
        assert result.label == "ai"
        assert result.raw == api_response

    def test_detect_human_text(self):
        from holler_ml.detection.detector import PangramDetector

        api_response = {"ai_likelihood": 0.12}
        mock_resp = _make_response(200, api_response)

        with patch("requests.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = PangramDetector("test-key")
            result = detector.detect("Hand-written prose by a real person.")

        assert result.label == "human"
        assert result.score == pytest.approx(0.12)

    def test_detect_missing_field_defaults_to_zero(self):
        from holler_ml.detection.detector import PangramDetector

        mock_resp = _make_response(200, {})

        with patch("requests.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = PangramDetector("test-key")
            result = detector.detect("Some text.")

        assert result.score == 0.0
        assert result.label == "human"

    def test_sliding_window_chunk_count(self):
        from holler_ml.detection.detector import PangramDetector

        # 200 words at window=100, step=100 -> 2 chunks
        words = ["word"] * 200
        text = " ".join(words)

        mock_resp = _make_response(200, {"ai_likelihood": 0.3})

        with (
            patch("requests.Session") as mock_session_cls,
            patch("time.sleep"),
        ):  # don't actually sleep in tests
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = PangramDetector("test-key")
            results = detector.detect_sliding_window(text, window_size=100, step=100)

        assert len(results) == 2

    def test_sliding_window_skips_short_trailing_chunks(self):
        from holler_ml.detection.detector import PangramDetector

        # 110 words, window=100, step=100 -> second chunk is only 10 words (< 50), skipped
        words = ["word"] * 110
        text = " ".join(words)

        mock_resp = _make_response(200, {"ai_likelihood": 0.3})

        with patch("requests.Session") as mock_session_cls, patch("time.sleep"):
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = PangramDetector("test-key")
            results = detector.detect_sliding_window(text, window_size=100, step=100)

        assert len(results) == 1


# ---------------------------------------------------------------------------
# GPTZeroDetector
# ---------------------------------------------------------------------------


class TestGPTZeroDetector:
    def _gptzero_response(self, prob: float, label: str) -> dict:
        return {
            "documents": [
                {
                    "completely_generated_prob": prob,
                    "class_label": label,
                }
            ]
        }

    def test_detect_ai_text(self):
        from holler_ml.detection.detector import GPTZeroDetector

        api_response = self._gptzero_response(0.87, "AI")
        mock_resp = _make_response(200, api_response)

        with patch("requests.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = GPTZeroDetector("test-key")
            result = detector.detect("AI-generated text here.")

        assert result.detector == "gptzero"
        assert result.score == pytest.approx(0.87)
        assert result.label == "ai"

    def test_detect_human_text(self):
        from holler_ml.detection.detector import GPTZeroDetector

        api_response = self._gptzero_response(0.05, "Human")
        mock_resp = _make_response(200, api_response)

        with patch("requests.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = GPTZeroDetector("test-key")
            result = detector.detect("Human prose.")

        assert result.label == "human"
        assert result.score == pytest.approx(0.05)

    def test_detect_mixed_text(self):
        from holler_ml.detection.detector import GPTZeroDetector

        api_response = self._gptzero_response(0.45, "Mixed")
        mock_resp = _make_response(200, api_response)

        with patch("requests.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = GPTZeroDetector("test-key")
            result = detector.detect("Mixed authorship text.")

        assert result.label == "mixed"

    def test_detect_missing_documents_defaults(self):
        from holler_ml.detection.detector import GPTZeroDetector

        mock_resp = _make_response(200, {})

        with patch("requests.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session_cls.return_value = mock_session
            mock_session.post.return_value = mock_resp
            mock_session.headers = {}

            detector = GPTZeroDetector("test-key")
            result = detector.detect("Some text.")

        assert result.score == 0.0


# ---------------------------------------------------------------------------
# MultiDetector
# ---------------------------------------------------------------------------


class TestMultiDetector:
    def _make_mock_detector(self, name: str, score: float, label: str):
        from holler_ml.detection.detector import DetectionResult

        mock = MagicMock()
        mock.detect.return_value = DetectionResult(name, score, label, {})
        return mock

    def test_detect_paragraphs_calls_all_detectors(self):
        from holler_ml.detection.detector import MultiDetector

        d1 = self._make_mock_detector("pangram", 0.8, "ai")
        d2 = self._make_mock_detector("gptzero", 0.75, "ai")
        multi = MultiDetector([d1, d2])

        paragraphs = [
            {"id": "p1", "text": "First paragraph."},
            {"id": "p2", "text": "Second paragraph."},
        ]
        results = multi.detect_paragraphs(paragraphs)

        assert len(results) == 2
        assert results[0]["id"] == "p1"
        assert len(results[0]["detections"]) == 2
        assert results[1]["id"] == "p2"

        # Each detector should have been called once per paragraph
        assert d1.detect.call_count == 2
        assert d2.detect.call_count == 2

    def test_detect_paragraphs_skips_failed_detector(self):
        from holler_ml.detection.detector import MultiDetector

        good = self._make_mock_detector("pangram", 0.2, "human")
        bad = MagicMock()
        bad.detect.side_effect = RuntimeError("API down")

        multi = MultiDetector([good, bad])
        results = multi.detect_paragraphs([{"id": "p1", "text": "Some text."}])

        # Only the good detector's result should be present
        assert len(results[0]["detections"]) == 1
        assert results[0]["detections"][0]["detector"] == "pangram"

    def test_all_detector_failures_abort_instead_of_reporting_success(self):
        from holler_ml.detection.detector import MultiDetector

        failed = MagicMock()
        failed.detect.side_effect = RuntimeError("service down")
        multi = MultiDetector([failed])

        with pytest.raises(RuntimeError, match="all configured detectors failed"):
            multi.detect_paragraphs([{"id": "p1", "text": "Some text."}])

    def test_detect_paragraphs_output_schema(self):
        from holler_ml.detection.detector import MultiDetector

        d = self._make_mock_detector("pangram", 0.6, "ai")
        multi = MultiDetector([d])

        results = multi.detect_paragraphs([{"id": "x1", "text": "Hello."}])
        det = results[0]["detections"][0]

        assert "detector" in det
        assert "score" in det
        assert "label" in det


# ---------------------------------------------------------------------------
# aggregate_scores
# ---------------------------------------------------------------------------


class TestAggregateScores:
    def _make_results(self) -> list[dict]:
        return [
            {
                "id": "p1",
                "detections": [
                    {"detector": "pangram", "score": 0.9, "label": "ai"},
                    {"detector": "gptzero", "score": 0.85, "label": "ai"},
                ],
            },
            {
                "id": "p2",
                "detections": [
                    {"detector": "pangram", "score": 0.2, "label": "human"},
                    {"detector": "gptzero", "score": 0.3, "label": "human"},
                ],
            },
            {
                "id": "p3",
                "detections": [
                    {"detector": "pangram", "score": 0.6, "label": "ai"},
                    {"detector": "gptzero", "score": 0.4, "label": "human"},
                ],
            },
        ]

    def test_mean_score_correct(self):
        from holler_ml.detection.detector import MultiDetector

        multi = MultiDetector([])
        results = self._make_results()
        summary = multi.aggregate_scores(results)

        expected_pangram_mean = (0.9 + 0.2 + 0.6) / 3
        assert summary["pangram"]["mean_score"] == pytest.approx(expected_pangram_mean)

    def test_max_score_correct(self):
        from holler_ml.detection.detector import MultiDetector

        multi = MultiDetector([])
        summary = multi.aggregate_scores(self._make_results())

        assert summary["pangram"]["max_score"] == pytest.approx(0.9)
        assert summary["gptzero"]["max_score"] == pytest.approx(0.85)

    def test_ai_detection_rate(self):
        from holler_ml.detection.detector import MultiDetector

        multi = MultiDetector([])
        summary = multi.aggregate_scores(self._make_results())

        # pangram: 2/3 labeled "ai"
        assert summary["pangram"]["ai_detection_rate"] == pytest.approx(2 / 3)
        # gptzero: 1/3 labeled "ai"
        assert summary["gptzero"]["ai_detection_rate"] == pytest.approx(1 / 3)

    def test_total_checked(self):
        from holler_ml.detection.detector import MultiDetector

        multi = MultiDetector([])
        summary = multi.aggregate_scores(self._make_results())

        assert summary["pangram"]["total_checked"] == 3
        assert summary["gptzero"]["total_checked"] == 3

    def test_empty_results_returns_empty_summary(self):
        from holler_ml.detection.detector import MultiDetector

        multi = MultiDetector([])
        summary = multi.aggregate_scores([])
        assert summary == {}

    def test_results_with_no_detections(self):
        from holler_ml.detection.detector import MultiDetector

        multi = MultiDetector([])
        results = [{"id": "p1", "detections": []}]
        summary = multi.aggregate_scores(results)
        assert summary == {}
