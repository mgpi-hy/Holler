"""Pacing profiler: compute per-work pacing curves from stylometric feature vectors."""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Feature index registry (indices into the 32-element stylometry vector)
# ---------------------------------------------------------------------------

PACING_FEATURES: dict[str, int] = {
    "sentence_length": 1,  # sentence_length_mean
    "vocabulary_richness": 6,  # ttr
    "syntactic_complexity": 15,  # clause_count_per_sentence
    "clause_density": 18,  # commas_per_sentence
}

_FEATURE_NAMES = list(PACING_FEATURES.keys())
RUNTIME_PACING_FEATURES = (
    "sentence_length",
    "vocabulary_richness",
    "syntactic_complexity",
)

_LAST_DIGITS_RE = re.compile(r"^(.+)_(\d+)$")


# ---------------------------------------------------------------------------
# ID parsing
# ---------------------------------------------------------------------------


def parse_work_name(paragraph_id: str) -> tuple[str, int]:
    """Extract (work_name, paragraph_index) from an ID like 'a_tale_of_two_cities_0042'.

    The last underscore-delimited token must be all digits; everything before
    it is the work name. Raises ValueError if the ID does not match the pattern.
    """
    m = _LAST_DIGITS_RE.match(paragraph_id)
    if m is None:
        raise ValueError(
            f"Paragraph ID {paragraph_id!r} does not match '<work_name>_<digits>' pattern."
        )
    work_name = m.group(1)
    index = int(m.group(2))
    return work_name, index


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Apply a centred rolling mean with edge padding (mirror)."""
    if len(values) == 0:
        return values.copy()
    half = window // 2
    # Pad edges with nearest value
    padded = np.pad(values, (half, half), mode="edge")
    result = np.convolve(padded, np.ones(window) / window, mode="valid")
    # Convolution with edge-padded input produces correct length
    return result[: len(values)]


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------


def compute_pacing_curves(
    stylometry_records: list[dict],
    min_word_count: int = 20,
    smoothing_window: float = 0.1,
    min_paragraphs: int = 5,
) -> dict[str, dict]:
    """Compute per-work pacing curves from stylometry records.

    Args:
        stylometry_records: Output from the stylometry analyzer. Each record
            is {"id": str, "features": list[float], "feature_names": list[str]}.
        min_word_count:     Unused directly (all-zero feature vectors, which the
                            analyzer emits for short paragraphs, are skipped).
        smoothing_window:   Rolling-mean window as a fraction of work length.
                            Effective minimum is 5 paragraphs.
        min_paragraphs:     Skip works with fewer valid paragraphs (default: 5).

    Returns:
        Dict mapping work_name -> {
            "paragraph_count": int,
            "curves": {feature_name: [(norm_pos, smoothed_value), ...]},
            "velocity": {feature_name: [(norm_pos, first_derivative), ...]},
        }
    """
    # 1. Group paragraphs by work name
    work_paragraphs: dict[str, list[tuple[int, list[float]]]] = defaultdict(list)
    for record in stylometry_records:
        try:
            work_name, idx = parse_work_name(record["id"])
        except ValueError as exc:
            print(f"WARNING: Skipping record with invalid ID: {exc}", file=sys.stderr)
            continue
        work_paragraphs[work_name].append((idx, record["features"]))

    results: dict[str, dict] = {}

    if min_paragraphs < 2:
        raise ValueError("min_paragraphs must be at least 2")
    if not 0.0 < smoothing_window <= 1.0:
        raise ValueError("smoothing_window must be in the interval (0, 1]")

    for work_name in sorted(work_paragraphs):
        paragraphs = work_paragraphs[work_name]
        # 2. Sort by index within the work
        paragraphs.sort(key=lambda t: t[0])

        # 3. Filter paragraphs where all features are 0.0 (too-short text)
        valid = [(idx, feats) for idx, feats in paragraphs if not all(v == 0.0 for v in feats)]

        n = len(valid)

        if n < min_paragraphs:
            print(
                f"WARNING: '{work_name}' has only {n} valid paragraphs "
                f"(< {min_paragraphs}), skipping.",
                file=sys.stderr,
            )
            continue

        # 4. Normalize positions to 0.0-1.0
        positions = np.array([i / (n - 1) for i in range(n)], dtype=np.float64)

        # 5. Extract raw feature arrays
        feature_arrays: dict[str, np.ndarray] = {}
        for feat_name, feat_idx in PACING_FEATURES.items():
            vals = np.array([feats[feat_idx] for _, feats in valid], dtype=np.float64)
            feature_arrays[feat_name] = vals

        # 6. Apply rolling-mean smoothing
        window_size = max(5, int(n * smoothing_window))
        # Window must not exceed the series length
        window_size = min(window_size, n)

        smoothed: dict[str, np.ndarray] = {}
        for feat_name, vals in feature_arrays.items():
            smoothed[feat_name] = _rolling_mean(vals, window_size)

        # 7. Compute velocity (first derivative of smoothed curve)
        velocity: dict[str, np.ndarray] = {}
        velocity_positions: dict[str, np.ndarray] = {}
        for feat_name, s in smoothed.items():
            diffs = np.diff(s)
            # Velocity positions are midpoints between adjacent positions
            vel_pos = (positions[:-1] + positions[1:]) / 2.0
            velocity[feat_name] = diffs
            velocity_positions[feat_name] = vel_pos

        # 8. Pack into output format
        curves_out: dict[str, list[tuple[float, float]]] = {}
        for feat_name in _FEATURE_NAMES:
            curves_out[feat_name] = [
                (float(pos), float(val)) for pos, val in zip(positions, smoothed[feat_name])
            ]

        velocity_out: dict[str, list[tuple[float, float]]] = {}
        for feat_name in _FEATURE_NAMES:
            velocity_out[feat_name] = [
                (float(pos), float(val))
                for pos, val in zip(velocity_positions[feat_name], velocity[feat_name])
            ]

        results[work_name] = {
            "paragraph_count": n,
            "curves": curves_out,
            "velocity": velocity_out,
        }

    print(
        f"Computed pacing curves for {len(results)} works "
        f"({len(work_paragraphs) - len(results)} skipped).",
        file=sys.stderr,
    )
    return results


# ---------------------------------------------------------------------------
# Corpus summary
# ---------------------------------------------------------------------------


def summarize_curves(curves: dict[str, dict]) -> dict:
    """Compute corpus-level summary statistics for each pacing feature.

    For each feature, resamples all works to 100 equally-spaced points and
    computes mean, std, min, max across all works at each position.

    Returns:
        {
            feature_name: {
                "positions": [float, ...],       # 0.0 to 1.0, 100 points
                "mean":   [float, ...],
                "std":    [float, ...],
                "min":    [float, ...],
                "max":    [float, ...],
            },
            ...
        }
    """
    if not curves:
        return {}

    n_points = 100
    target_positions = np.linspace(0.0, 1.0, n_points)
    summary: dict[str, Any] = {}

    for feat_name in _FEATURE_NAMES:
        resampled_all: list[np.ndarray] = []

        for work_data in curves.values():
            feat_curve = work_data["curves"].get(feat_name)
            if not feat_curve:
                continue
            positions = np.array([p for p, _ in feat_curve])
            values = np.array([v for _, v in feat_curve])
            # Resample to target_positions via linear interpolation
            interp_vals = np.interp(target_positions, positions, values)
            resampled_all.append(interp_vals)

        if not resampled_all:
            continue

        matrix = np.stack(resampled_all)  # [N_works, n_points]
        summary[feat_name] = {
            "positions": target_positions.tolist(),
            "mean": matrix.mean(axis=0).tolist(),
            "std": matrix.std(axis=0).tolist(),
            "min": matrix.min(axis=0).tolist(),
            "max": matrix.max(axis=0).tolist(),
        }

    return summary
