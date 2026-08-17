"""AI text detection via Pangram and GPTZero APIs."""

from __future__ import annotations

import sys
import time
from typing import Any

import requests


class DetectionResult:
    """Result from a single detector on a single text."""

    def __init__(self, detector: str, score: float, label: str, raw: dict):
        self.detector = detector  # "pangram" or "gptzero"
        self.score = score  # 0.0 (human) to 1.0 (AI)
        self.label = label  # "human", "ai", "mixed"
        self.raw = raw  # full API response for debugging


class PangramDetector:
    """Pangram AI detection API client."""

    BASE_URL = "https://text.api.pangramlabs.com/v3"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.session.headers["Content-Type"] = "application/json"

    def detect(self, text: str) -> DetectionResult:
        """Run detection on a single text."""
        resp = self.session.post(
            self.BASE_URL,
            json={"text": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        # Pangram returns ai_likelihood as 0-1 float
        score = data.get("ai_likelihood", 0.0)
        label = "ai" if score > 0.5 else "human"
        return DetectionResult("pangram", score, label, data)

    def detect_sliding_window(
        self, text: str, window_size: int = 1000, step: int = 500
    ) -> list[DetectionResult]:
        """Run sliding window detection for segment-level attribution."""
        words = text.split()
        results = []
        for start in range(0, len(words), step):
            chunk = " ".join(words[start : start + window_size])
            if len(chunk.split()) < 50:  # skip very short trailing chunks
                continue
            result = self.detect(chunk)
            results.append(result)
            time.sleep(0.5)  # rate limit courtesy
        return results


class GPTZeroDetector:
    """GPTZero AI detection API client."""

    BASE_URL = "https://api.gptzero.me/v2/predict/text"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers["x-api-key"] = api_key
        self.session.headers["Content-Type"] = "application/json"

    def detect(self, text: str) -> DetectionResult:
        """Run detection on a single text."""
        resp = self.session.post(
            self.BASE_URL,
            json={"document": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        # GPTZero returns completely_generated_prob inside documents array.
        # Guard against empty array (happens for texts under ~250 chars).
        docs = data.get("documents") or []
        if not docs:
            return DetectionResult("gptzero", 0.0, "unknown", data)
        doc = docs[0]
        score = doc.get("completely_generated_prob", 0.0)
        label_raw = doc.get("class_label", "unknown")
        label = {"AI": "ai", "Human": "human", "Mixed": "mixed"}.get(label_raw, label_raw.lower())
        return DetectionResult("gptzero", score, label, data)


class MultiDetector:
    """Run text through multiple detectors and aggregate results."""

    def __init__(self, detectors: list):
        self.detectors = detectors

    def detect(self, text: str, max_retries: int = 3) -> list[DetectionResult]:
        results = []
        for detector in self.detectors:
            result = None
            for attempt in range(max_retries + 1):
                try:
                    result = detector.detect(text)
                    break
                except requests.exceptions.HTTPError as e:
                    if e.response is not None and e.response.status_code == 429:
                        delay = 2**attempt
                        print(
                            f"WARNING: {type(detector).__name__} rate limited, "
                            f"retrying in {delay}s (attempt {attempt + 1}/{max_retries + 1})",
                            file=sys.stderr,
                        )
                        time.sleep(delay)
                    else:
                        print(
                            f"WARNING: {type(detector).__name__} failed: {e}",
                            file=sys.stderr,
                        )
                        break
                except Exception as e:
                    print(
                        f"WARNING: {type(detector).__name__} failed: {e}",
                        file=sys.stderr,
                    )
                    break
            if result is not None:
                results.append(result)
        return results

    def detect_paragraphs(self, paragraphs: list[dict]) -> list[dict]:
        """Detect on a list of {"id": "...", "text": "..."} paragraphs."""
        results = []
        for i, para in enumerate(paragraphs):
            print(f"Detecting {i + 1}/{len(paragraphs)}...", file=sys.stderr)
            detections = self.detect(para["text"])
            if not detections:
                raise RuntimeError(f"all configured detectors failed for paragraph {para['id']!r}")
            results.append(
                {
                    "id": para["id"],
                    "detections": [
                        {
                            "detector": d.detector,
                            "score": d.score,
                            "label": d.label,
                        }
                        for d in detections
                    ],
                }
            )
        return results

    def aggregate_scores(self, results: list[dict]) -> dict:
        """Compute aggregate pass/fail rates across all paragraphs."""
        detector_scores: dict[str, dict[str, Any]] = {}
        for result in results:
            for det in result["detections"]:
                name = det["detector"]
                if name not in detector_scores:
                    detector_scores[name] = {"scores": [], "ai_count": 0, "total": 0}
                detector_scores[name]["scores"].append(det["score"])
                detector_scores[name]["total"] += 1
                if det["label"] == "ai":
                    detector_scores[name]["ai_count"] += 1

        summary = {}
        for name, data in detector_scores.items():
            scores = data["scores"]
            summary[name] = {
                "mean_score": sum(scores) / len(scores) if scores else 0.0,
                "max_score": max(scores) if scores else 0.0,
                "ai_detection_rate": (data["ai_count"] / data["total"] if data["total"] else 0.0),
                "total_checked": data["total"],
            }
        return summary
