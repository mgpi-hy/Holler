"""Leakage-safe split loading and held-out cluster assignment."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VALID_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class SplitManifest:
    """Validated split assignments aligned to the clustering input IDs."""

    path: Path
    sha256: str
    by_id: dict[str, dict]
    counts: dict[str, int]
    component_count: int
    fit_id_sha256: str

    def indices(self, ids: list[str], split: str) -> np.ndarray:
        return np.array(
            [index for index, paragraph_id in enumerate(ids) if self.by_id[paragraph_id]["split"] == split],
            dtype=np.int64,
        )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fit_id_digest(train_ids: list[str]) -> str:
    material = b"".join(
        len(paragraph_id.encode("utf-8")).to_bytes(8, "big")
        + paragraph_id.encode("utf-8")
        for paragraph_id in sorted(train_ids)
    )
    return _sha256_bytes(material)


def load_split_manifest(path: str | Path, ids: list[str]) -> SplitManifest:
    """Load and validate a split manifest against the complete clustering ID set.

    Each JSONL row must contain ``paragraph_id``, ``work_id``, ``component_id``,
    and ``split``. A work and a duplicate-connected component are indivisible.
    """
    path = Path(path)
    if len(ids) != len(set(ids)):
        raise ValueError("clustering input contains duplicate paragraph IDs")
    raw = path.read_bytes()
    by_id: dict[str, dict] = {}

    for line_number, raw_line in enumerate(raw.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        missing = {
            "paragraph_id",
            "work_id",
            "component_id",
            "split",
        } - row.keys()
        if missing:
            raise ValueError(
                f"{path}:{line_number}: missing fields: {', '.join(sorted(missing))}"
            )

        for field in ("paragraph_id", "work_id", "component_id", "split"):
            if not isinstance(row[field], str):
                raise ValueError(f"{path}:{line_number}: {field} must be a string")
        paragraph_id = row["paragraph_id"]
        work_id = row["work_id"]
        component_id = row["component_id"]
        split = row["split"]
        if not paragraph_id or not work_id or not component_id:
            raise ValueError(f"{path}:{line_number}: IDs must be non-empty strings")
        if split not in VALID_SPLITS:
            raise ValueError(
                f"{path}:{line_number}: split must be one of {', '.join(VALID_SPLITS)}"
            )
        if paragraph_id in by_id:
            raise ValueError(f"duplicate paragraph_id in split manifest: {paragraph_id}")
        by_id[paragraph_id] = {
            "paragraph_id": paragraph_id,
            "work_id": work_id,
            "component_id": component_id,
            "split": split,
        }

    expected = set(ids)
    actual = set(by_id)
    missing_ids = sorted(expected - actual)
    extra_ids = sorted(actual - expected)
    if missing_ids or extra_ids:
        details = []
        if missing_ids:
            details.append(f"missing {len(missing_ids)} IDs: {missing_ids[:5]}")
        if extra_ids:
            details.append(f"extra {len(extra_ids)} IDs: {extra_ids[:5]}")
        raise ValueError("split manifest ID mismatch; " + "; ".join(details))

    component_splits: dict[str, str] = {}
    work_assignments: dict[str, tuple[str, str]] = {}
    for paragraph_id in sorted(by_id):
        row = by_id[paragraph_id]
        component_id = row["component_id"]
        split = row["split"]
        previous_split = component_splits.setdefault(component_id, split)
        if previous_split != split:
            raise ValueError(
                f"component {component_id!r} appears in multiple splits: "
                f"{previous_split!r} and {split!r}"
            )

        work_id = row["work_id"]
        assignment = (component_id, split)
        previous_assignment = work_assignments.setdefault(work_id, assignment)
        if previous_assignment != assignment:
            raise ValueError(
                f"work {work_id!r} spans multiple components or splits: "
                f"{previous_assignment!r} and {assignment!r}"
            )

    counts = {
        split: sum(row["split"] == split for row in by_id.values())
        for split in VALID_SPLITS
    }
    if counts["train"] == 0:
        raise ValueError("split manifest must contain at least one train paragraph")

    train_ids = [paragraph_id for paragraph_id in ids if by_id[paragraph_id]["split"] == "train"]
    return SplitManifest(
        path=path,
        sha256=_sha256_bytes(raw),
        by_id=by_id,
        counts=counts,
        component_count=len(component_splits),
        fit_id_sha256=_fit_id_digest(train_ids),
    )


def nearest_training_centroids(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    held_out_features: np.ndarray,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Assign held-out rows to nearest centroids derived only from train rows."""
    if train_features.ndim != 2 or held_out_features.ndim != 2:
        raise ValueError("centroid assignment features must be two-dimensional")
    if len(train_features) != len(train_labels):
        raise ValueError("train feature rows must match train labels")
    if train_features.shape[1] != held_out_features.shape[1]:
        raise ValueError("train and held-out feature dimensions must match")
    if np.any(train_labels == -1):
        raise ValueError("train labels must have noise assigned before centroid assignment")

    label_order = sorted(int(label) for label in np.unique(train_labels))
    if not label_order:
        raise ValueError("at least one training cluster is required")
    centroids = {
        label: train_features[train_labels == label].mean(axis=0) for label in label_order
    }
    if len(held_out_features) == 0:
        return np.empty(0, dtype=np.int64), centroids

    centroid_matrix = np.stack([centroids[label] for label in label_order])
    differences = held_out_features[:, np.newaxis, :] - centroid_matrix[np.newaxis, :, :]
    nearest = np.square(differences).sum(axis=2).argmin(axis=1)
    labels = np.array([label_order[index] for index in nearest], dtype=np.int64)
    return labels, centroids


def centroids_for_manifest(centroids: dict[int, np.ndarray]) -> list[dict]:
    return [
        {"cluster": label, "values": np.asarray(centroids[label]).tolist()}
        for label in sorted(centroids)
    ]


def validate_register_coverage(
    register_ids: list[str],
    assignments: list[dict],
    minima: dict[str, int],
) -> dict:
    """Return a deterministic per-register coverage report."""
    normalized_minima = {}
    for split in VALID_SPLITS:
        minimum = minima.get(split, 0)
        if not isinstance(minimum, int) or minimum < 0:
            raise ValueError(f"minimum coverage for {split} must be a non-negative integer")
        normalized_minima[split] = minimum

    rows = []
    for register_id in register_ids:
        counts = {
            split: sum(
                row.get("register_label") == register_id and row.get("split") == split
                for row in assignments
            )
            for split in VALID_SPLITS
        }
        deficits = {
            split: normalized_minima[split] - counts[split]
            for split in VALID_SPLITS
            if counts[split] < normalized_minima[split]
        }
        rows.append(
            {
                "register_id": register_id,
                "counts": counts,
                "deficits": deficits,
            }
        )

    return {
        "status": "insufficient" if any(row["deficits"] for row in rows) else "complete",
        "minima": normalized_minima,
        "registers": rows,
    }
