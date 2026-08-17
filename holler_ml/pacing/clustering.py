"""Cluster works by pacing shape using UMAP + HDBSCAN (or KMeans fallback)."""

from __future__ import annotations

import math
import sys
import warnings
from typing import Any

import numpy as np

from holler_ml.pacing.profiler import _FEATURE_NAMES, RUNTIME_PACING_FEATURES
from holler_ml.schema import HOLLER_ML_SCHEMA_VERSION

PACING_RANDOM_SEED = 42
PACING_N_JOBS = 1

# Optional heavy dependencies
try:
    import hdbscan as _hdbscan_mod
    import umap as _umap_mod

    _HAS_UMAP_HDBSCAN = True
except ImportError:
    _HAS_UMAP_HDBSCAN = False


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------


def resample_curves(
    work_curves: dict[str, dict],
    n_points: int = 20,
) -> tuple[list[str], np.ndarray]:
    """Resample all works' pacing curves to fixed-length vectors.

    Each work is represented as:
        4 features * n_points curve values           = 4 * n_points dims
        4 features * (n_points - 1) velocity values  = 4 * (n_points - 1) dims
    Total: 4 * (2 * n_points - 1) dimensions per work.

    Args:
        work_curves: Output of compute_pacing_curves.
        n_points:    Number of evenly-spaced positions to sample per feature.

    Returns:
        (work_names, feature_matrix) where feature_matrix is
        [N_works, 4 * (2 * n_points - 1)].
    """
    target_positions = np.linspace(0.0, 1.0, n_points)
    # Velocity has n_points - 1 values (midpoints between adjacent positions)
    target_vel_positions = (target_positions[:-1] + target_positions[1:]) / 2.0

    work_names: list[str] = []
    rows: list[np.ndarray] = []

    for work_name in sorted(work_curves):
        work_data = work_curves[work_name]
        curve_vecs: list[np.ndarray] = []

        for feat_name in _FEATURE_NAMES:
            # --- curve ---
            feat_curve = work_data["curves"].get(feat_name, [])
            if feat_curve:
                positions = np.array([p for p, _ in feat_curve])
                values = np.array([v for _, v in feat_curve])
                interp = np.interp(target_positions, positions, values)
            else:
                interp = np.zeros(n_points)
            curve_vecs.append(interp)

            # --- velocity ---
            feat_vel = work_data["velocity"].get(feat_name, [])
            if feat_vel:
                vel_pos = np.array([p for p, _ in feat_vel])
                vel_val = np.array([v for _, v in feat_vel])
                vel_interp = np.interp(target_vel_positions, vel_pos, vel_val)
            else:
                vel_interp = np.zeros(n_points - 1)
            curve_vecs.append(vel_interp)

        row = np.concatenate(curve_vecs).astype(np.float32)
        work_names.append(work_name)
        rows.append(row)

    if not rows:
        return [], np.empty((0, 0), dtype=np.float32)

    feature_matrix = np.stack(rows)  # [N_works, dims]
    return work_names, feature_matrix


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def cluster_pacing_shapes(
    work_names: list[str],
    feature_matrix: np.ndarray,
    min_cluster_size: int = 3,
    n_components: int = 5,
    random_state: int = PACING_RANDOM_SEED,
    n_jobs: int = PACING_N_JOBS,
) -> dict:
    """Cluster works by pacing shape using UMAP + HDBSCAN (or KMeans fallback).

    Follows the pattern of holler_ml/clustering/engine.py:
    1. StandardScaler
    2. UMAP reduction when available and the dataset is large enough
    3. HDBSCAN clustering (if available, else KMeans with k=3)
    4. Assign noise to nearest centroid

    Args:
        work_names:       List of work names (N,).
        feature_matrix:   [N, dims] float32 array from resample_curves.
        min_cluster_size: HDBSCAN min_cluster_size (or floor for KMeans cluster count).
        n_components:     UMAP output dimensionality.

    Returns:
        {
            "work_assignments": [{"work": str, "cluster": int}, ...],
            "cluster_templates": {
                str(cluster_id): {
                    "works": [str, ...],
                    "mean_curves": {feature: [(norm_pos, mean_val), ...]},
                    "mean_velocity": {feature: [(norm_pos, mean_val), ...]},
                }
            },
            "n_clusters": int,
        }
    """
    from sklearn.preprocessing import StandardScaler

    n = len(work_names)
    if feature_matrix.ndim != 2:
        raise ValueError("feature_matrix must be two-dimensional")
    if feature_matrix.shape[0] != n:
        raise ValueError("feature_matrix rows must match work_names")
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be at least 2")
    if n_components < 2:
        raise ValueError("n_components must be at least 2")
    if n_jobs != 1:
        raise ValueError("pacing clustering requires n_jobs=1 for reproducible seeded fitting")
    if n == 0:
        return {
            "work_assignments": [],
            "cluster_templates": {},
            "n_clusters": 0,
            "fit_state": {
                "algorithm": "empty",
                "random_seed": random_state,
                "n_jobs": n_jobs,
                "input_dimensions": 0,
                "requested_components": n_components,
                "effective_components": 0,
            },
        }
    if n == 1:
        return {
            "work_assignments": [{"work": work_names[0], "cluster": 0}],
            "cluster_templates": {},
            "n_clusters": 1,
            "fit_state": {
                "algorithm": "single_cluster",
                "random_seed": random_state,
                "n_jobs": n_jobs,
                "input_dimensions": int(feature_matrix.shape[1]),
                "requested_components": n_components,
                "effective_components": 0,
            },
        }

    # 1. Scale
    scaler = StandardScaler()
    scaled: np.ndarray = scaler.fit_transform(feature_matrix).astype(np.float32)

    # Clamp n_components to at most n - 1
    effective_n_components = min(n_components, n - 1, scaled.shape[1])
    effective_n_components = max(effective_n_components, 2)

    if _HAS_UMAP_HDBSCAN and n >= max(min_cluster_size, effective_n_components + 2):
        # 2. UMAP
        print(
            f"UMAP: {scaled.shape} -> {effective_n_components}d (euclidean)...",
            file=sys.stderr,
        )
        reducer = _umap_mod.UMAP(
            n_components=effective_n_components,
            metric="euclidean",
            random_state=random_state,
            n_jobs=n_jobs,
            low_memory=False,
        )
        reduced: np.ndarray = reducer.fit_transform(scaled)

        # 3. HDBSCAN
        print(
            f"HDBSCAN: min_cluster_size={min_cluster_size}...",
            file=sys.stderr,
        )
        clusterer = _hdbscan_mod.HDBSCAN(
            min_cluster_size=min_cluster_size,
            prediction_data=True,
            core_dist_n_jobs=n_jobs,
        )
        clusterer.fit(reduced)
        raw_labels: np.ndarray = clusterer.labels_

        n_clusters_found = len(set(raw_labels)) - (1 if -1 in raw_labels else 0)
        n_noise = int((raw_labels == -1).sum())
        print(
            f"Found {n_clusters_found} clusters, {n_noise} noise points.",
            file=sys.stderr,
        )

        # 4. Assign noise to nearest centroid
        labels = _assign_noise(raw_labels, reduced)
        algorithm = "umap_hdbscan"
    else:
        # Fallback: KMeans
        if _HAS_UMAP_HDBSCAN:
            print(
                f"WARNING: too few works ({n}) for UMAP+HDBSCAN with n_components={effective_n_components}, "
                "falling back to KMeans.",
                file=sys.stderr,
            )
        else:
            print(
                "WARNING: umap/hdbscan not installed, falling back to KMeans k=3.",
                file=sys.stderr,
            )

        from sklearn.cluster import KMeans

        k = min(3, n)
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = kmeans.fit_predict(scaled).astype(np.int64)
        algorithm = "kmeans"

    unique_labels = sorted(set(labels.tolist()))
    n_clusters = len(unique_labels)

    work_assignments = [
        {"work": name, "cluster": int(label)} for name, label in zip(work_names, labels.tolist())
    ]

    return {
        "work_assignments": work_assignments,
        "cluster_templates": {},  # populated by compute_cluster_templates
        "n_clusters": n_clusters,
        "fit_state": {
            "algorithm": algorithm,
            "random_seed": random_state,
            "n_jobs": n_jobs,
            "input_dimensions": int(feature_matrix.shape[1]),
            "requested_components": n_components,
            "effective_components": effective_n_components,
            "min_cluster_size": min_cluster_size,
            "metric": "euclidean",
            "standard_scaler": True,
        },
    }


# ---------------------------------------------------------------------------
# Noise assignment (mirrors engine.py)
# ---------------------------------------------------------------------------


def _assign_noise(
    labels: np.ndarray,
    reduced: np.ndarray,
) -> np.ndarray:
    """Assign noise points (label == -1) to the nearest cluster centroid."""
    labels = labels.copy()
    unique_clusters = [cl for cl in np.unique(labels) if cl != -1]

    if len(unique_clusters) == 0:
        warnings.warn(
            "HDBSCAN assigned all works as noise. Assigning everything to cluster 0.",
            stacklevel=2,
        )
        print(
            "WARNING: HDBSCAN found 0 real clusters. Assigning all to cluster 0.",
            file=sys.stderr,
        )
        return np.zeros(len(labels), dtype=np.int64)

    noise_mask = labels == -1
    if not noise_mask.any():
        return labels

    centroids = np.stack(
        [reduced[labels == c].mean(axis=0) for c in unique_clusters]
    )  # [K, n_components]

    noise_points = reduced[noise_mask]  # [M, n_components]
    diffs = noise_points[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    sq_dists = (diffs**2).sum(axis=2)
    nearest = sq_dists.argmin(axis=1)

    assigned = np.array([unique_clusters[i] for i in nearest], dtype=np.int64)
    labels[noise_mask] = assigned

    n_reassigned = int(noise_mask.sum())
    print(f"Reassigned {n_reassigned} noise points to nearest cluster.", file=sys.stderr)
    return labels


# ---------------------------------------------------------------------------
# Template computation
# ---------------------------------------------------------------------------


def compute_cluster_templates(
    work_curves: dict[str, dict],
    assignments: list[dict],
    n_points: int = 20,
) -> dict:
    """For each cluster, compute the mean pacing curve and velocity (the template).

    Args:
        work_curves:  Output of compute_pacing_curves.
        assignments:  List of {"work": str, "cluster": int} from cluster_pacing_shapes.
        n_points:     Resolution for template curves.

    Returns:
        Dict mapping str(cluster_id) -> {
            "works": [str, ...],
            "mean_curves": {feature_name: [(norm_pos, mean_val), ...]},
            "mean_velocity": {feature_name: [(norm_pos, mean_val), ...]},
        }
    """
    target_positions = np.linspace(0.0, 1.0, n_points)
    target_vel_positions = (target_positions[:-1] + target_positions[1:]) / 2.0

    # Group work names by cluster
    cluster_works: dict[int, list[str]] = {}
    for entry in assignments:
        cl = entry["cluster"]
        cluster_works.setdefault(cl, []).append(entry["work"])

    templates: dict[str, Any] = {}

    for cl, works_in_cluster in sorted(cluster_works.items()):
        mean_curves: dict[str, list[tuple[float, float]]] = {}
        mean_velocity: dict[str, list[tuple[float, float]]] = {}

        for feat_name in _FEATURE_NAMES:
            # Collect resampled curves for all works in this cluster
            curve_rows: list[np.ndarray] = []
            vel_rows: list[np.ndarray] = []

            for work_name in works_in_cluster:
                work_data = work_curves.get(work_name)
                if work_data is None:
                    continue

                feat_curve = work_data["curves"].get(feat_name, [])
                if feat_curve:
                    pos = np.array([p for p, _ in feat_curve])
                    val = np.array([v for _, v in feat_curve])
                    curve_rows.append(np.interp(target_positions, pos, val))

                feat_vel = work_data["velocity"].get(feat_name, [])
                if feat_vel:
                    vpos = np.array([p for p, _ in feat_vel])
                    vval = np.array([v for _, v in feat_vel])
                    vel_rows.append(np.interp(target_vel_positions, vpos, vval))

            if curve_rows:
                mean_c = np.stack(curve_rows).mean(axis=0)
                mean_curves[feat_name] = [
                    (float(p), float(v)) for p, v in zip(target_positions, mean_c)
                ]
            else:
                mean_curves[feat_name] = []

            if vel_rows:
                mean_v = np.stack(vel_rows).mean(axis=0)
                mean_velocity[feat_name] = [
                    (float(p), float(v)) for p, v in zip(target_vel_positions, mean_v)
                ]
            else:
                mean_velocity[feat_name] = []

        templates[str(cl)] = {
            "works": works_in_cluster,
            "mean_curves": mean_curves,
            "mean_velocity": mean_velocity,
        }

    return templates


def build_rust_pacing_profile(source_cluster: str | int, template: dict) -> dict:
    """Convert a cluster template to the exact Rust ``PacingProfile`` JSON shape.

    ``clause_density`` remains useful during shape clustering but is deliberately
    omitted because it is not a field on ``holler_core::types::PacingTarget``.
    All runtime curves must use identical positions so a target cannot silently
    combine measurements from different points in the work.
    """
    mean_curves = template.get("mean_curves")
    if not isinstance(mean_curves, dict):
        raise ValueError("pacing template must contain mean_curves")

    curves: dict[str, list] = {}
    for feature_name in RUNTIME_PACING_FEATURES:
        curve = mean_curves.get(feature_name)
        if not isinstance(curve, list) or not curve:
            raise ValueError(f"pacing template is missing runtime curve {feature_name!r}")
        curves[feature_name] = curve

    reference = curves[RUNTIME_PACING_FEATURES[0]]
    for feature_name, curve in curves.items():
        if len(curve) != len(reference):
            raise ValueError("runtime pacing curves must have the same positions")
        for ref_point, point in zip(reference, curve):
            if len(ref_point) != 2 or len(point) != 2:
                raise ValueError("runtime pacing curve points must be [position, value] pairs")
            if not math.isclose(float(ref_point[0]), float(point[0]), abs_tol=1e-8):
                raise ValueError("runtime pacing curves must have the same positions")

    targets = []
    previous_position = -math.inf
    for index, (position, _reference_value) in enumerate(reference):
        values = {
            feature_name: float(curves[feature_name][index][1])
            for feature_name in RUNTIME_PACING_FEATURES
        }
        position = float(position)
        if not 0.0 <= position <= 1.0:
            raise ValueError("runtime pacing target positions must be in [0, 1]")
        if not math.isfinite(position) or not all(math.isfinite(value) for value in values.values()):
            raise ValueError("runtime pacing targets must contain only finite numbers")
        if position <= previous_position:
            raise ValueError("runtime pacing target positions must be strictly increasing")
        targets.append({"normalized_position": position, **values})
        previous_position = position

    return {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "source_cluster": f"pacing_cluster:{source_cluster}",
        "targets": targets,
    }
