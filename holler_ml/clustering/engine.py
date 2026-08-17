"""Dual-axis clustering engine for prose register discovery."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from holler_ml.schema import HOLLER_ML_SCHEMA_VERSION

CLUSTER_RANDOM_SEED = 42
CLUSTER_N_JOBS = 1

# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def load_inputs(
    stylometry_path: str | Path,
    embeddings_dir: str | Path,
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Load and align stylometry features and semantic embeddings by ID.

    Args:
        stylometry_path: Path to stylometry JSON produced by analyzer.py.
                         Format: [{"id": "...", "features": [...], "feature_names": [...]}]
        embeddings_dir:  Directory containing embeddings.npy and ids.json
                         produced by embedder.py.

    Returns:
        (ids, semantic_embeddings, stylometric_features, feature_names)
        All arrays are ordered identically by the returned ids list.

    Raises:
        ValueError: If the ID sets do not match between the two sources.
        FileNotFoundError: If any required file is missing.
    """
    stylometry_path = Path(stylometry_path)
    embeddings_dir = Path(embeddings_dir)

    # Load stylometry
    with open(stylometry_path, "r", encoding="utf-8") as fh:
        styl_records: list[dict] = json.load(fh)

    styl_by_id: dict[str, list[float]] = {r["id"]: r["features"] for r in styl_records}
    feature_names: list[str] = styl_records[0]["feature_names"] if styl_records else []

    # Load embeddings
    emb_path = embeddings_dir / "embeddings.npy"
    ids_path = embeddings_dir / "ids.json"

    raw_embeddings: np.ndarray = np.load(emb_path)
    with open(ids_path, "r", encoding="utf-8") as fh:
        emb_ids: list[str] = json.load(fh)

    emb_by_id: dict[str, int] = {id_: i for i, id_ in enumerate(emb_ids)}

    # Validate ID match
    styl_set = set(styl_by_id.keys())
    emb_set = set(emb_by_id.keys())

    if styl_set != emb_set:
        only_styl = styl_set - emb_set
        only_emb = emb_set - styl_set
        parts = []
        if only_styl:
            parts.append(f"{len(only_styl)} IDs only in stylometry: {sorted(only_styl)[:5]}")
        if only_emb:
            parts.append(f"{len(only_emb)} IDs only in embeddings: {sorted(only_emb)[:5]}")
        raise ValueError(f"ID mismatch between stylometry and embeddings. {'; '.join(parts)}")

    # Build aligned arrays in a deterministic order
    ids = sorted(styl_set)
    semantic_embeddings = np.stack([raw_embeddings[emb_by_id[id_]] for id_ in ids])
    stylometric_features = np.array([styl_by_id[id_] for id_ in ids], dtype=np.float32)

    print(
        f"Loaded {len(ids)} paragraphs: "
        f"semantic {semantic_embeddings.shape}, "
        f"stylometric {stylometric_features.shape}",
        file=sys.stderr,
    )
    return ids, semantic_embeddings, stylometric_features, feature_names


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def cluster_axis(
    embeddings: np.ndarray,
    n_components: int,
    metric: str,
    min_cluster_size: int,
    random_state: int = CLUSTER_RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Run UMAP dimensionality reduction then HDBSCAN clustering.

    Args:
        embeddings:        Input feature matrix [N, D].
        n_components:      UMAP output dimensionality.
        metric:            Distance metric for UMAP (e.g. "cosine", "euclidean").
        min_cluster_size:  HDBSCAN min_cluster_size.
        random_state:      UMAP random seed (default 42).

    Returns:
        (labels [N], reduced [N, n_components], hdbscan_clusterer, umap_reducer)
        labels follows HDBSCAN convention: -1 = noise.
    """
    import hdbscan as hdbscan_module
    import umap

    print(
        f"UMAP: {embeddings.shape} -> {n_components}d ({metric})...",
        file=sys.stderr,
    )
    reducer = umap.UMAP(
        n_components=n_components,
        metric=metric,
        random_state=random_state,
        n_jobs=CLUSTER_N_JOBS,
        low_memory=False,
    )
    reduced: np.ndarray = reducer.fit_transform(embeddings)

    print(
        f"HDBSCAN: min_cluster_size={min_cluster_size}...",
        file=sys.stderr,
    )
    clusterer = hdbscan_module.HDBSCAN(
        min_cluster_size=min_cluster_size,
        prediction_data=True,
        core_dist_n_jobs=CLUSTER_N_JOBS,
    )
    clusterer.fit(reduced)
    labels: np.ndarray = clusterer.labels_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    print(
        f"Found {n_clusters} clusters, {n_noise} noise points.",
        file=sys.stderr,
    )
    return labels, reduced, clusterer, reducer


# ---------------------------------------------------------------------------
# Cluster coherence scoring
# ---------------------------------------------------------------------------


def score_cluster_coherence(
    features: np.ndarray,
    labels: np.ndarray,
) -> dict[int, float]:
    """Compute per-cluster coherence as 1 - (mean intra-cluster distance / mean inter-cluster distance).

    Higher = tighter cluster relative to its separation from other clusters.
    Returns dict of cluster_label -> coherence score (0 to ~1, higher = more coherent).
    Clusters with coherence < 0 are less tight than random assignment.
    """
    from sklearn.metrics import silhouette_samples

    unique_labels = sorted(set(labels.tolist()))
    non_noise = [label for label in unique_labels if label != -1]

    if len(non_noise) < 2:
        # Can't compute silhouette with < 2 clusters
        return {label: 0.0 for label in non_noise}

    # Only compute on non-noise points
    mask = labels != -1
    if mask.sum() < 2:
        return {}

    sample_scores = silhouette_samples(features[mask], labels[mask])

    # Average silhouette per cluster
    coherence = {}
    masked_labels = labels[mask]
    for cl in non_noise:
        cl_mask = masked_labels == cl
        if cl_mask.sum() > 0:
            coherence[cl] = float(sample_scores[cl_mask].mean())

    return coherence


# ---------------------------------------------------------------------------
# Noise assignment
# ---------------------------------------------------------------------------


def assign_noise(
    labels: np.ndarray,
    reduced_embeddings: np.ndarray,
) -> np.ndarray:
    """Assign noise points (label == -1) to the nearest cluster centroid.

    Args:
        labels:            HDBSCAN label array [N]; -1 = noise.
        reduced_embeddings: UMAP-reduced coordinates [N, n_components].

    Returns:
        New label array with no -1 values.
    """
    labels = labels.copy()
    unique_clusters = [label for label in np.unique(labels) if label != -1]

    if len(unique_clusters) == 0:
        warnings.warn(
            "All points were assigned as noise by HDBSCAN. Assigning everything to cluster 0.",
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

    # Compute centroids for each real cluster
    centroids = np.stack(
        [reduced_embeddings[labels == c].mean(axis=0) for c in unique_clusters]
    )  # [K, n_components]

    # For each noise point, find nearest centroid
    noise_points = reduced_embeddings[noise_mask]  # [M, n_components]
    # Pairwise squared distances: [M, K]
    diffs = noise_points[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    sq_dists = (diffs**2).sum(axis=2)
    nearest = sq_dists.argmin(axis=1)

    assigned = np.array([unique_clusters[i] for i in nearest], dtype=np.int64)
    labels[noise_mask] = assigned

    n_reassigned = int(noise_mask.sum())
    print(f"Reassigned {n_reassigned} noise points to nearest cluster.", file=sys.stderr)
    return labels


# ---------------------------------------------------------------------------
# Cross-reference
# ---------------------------------------------------------------------------


def cross_reference(
    semantic_labels: np.ndarray,
    stylometric_labels: np.ndarray,
    ids: list[str],
    jaccard_threshold: float = 0.3,
    min_register_size: int = 20,
    sem_coherence: dict[int, float] | None = None,
    styl_coherence: dict[int, float] | None = None,
    min_coherence: float = 0.0,
) -> dict:
    """Build contingency matrix and identify register candidates.

    Register candidates are (semantic, stylometric) cluster pairs that are
    coherent on BOTH axes. Coherence is measured by silhouette score:
    a cluster with silhouette > min_coherence is internally tight relative
    to its neighbors. When coherence scores are provided, they replace
    the Jaccard threshold as the primary filter.

    Args:
        semantic_labels:     Integer cluster labels [N] (no -1).
        stylometric_labels:  Integer cluster labels [N] (no -1).
        ids:                 Paragraph IDs [N].
        jaccard_threshold:   Minimum Jaccard index (used when no coherence data).
        min_register_size:   Minimum paragraph count for a register candidate.
        sem_coherence:       Per-cluster silhouette scores for semantic axis.
        styl_coherence:      Per-cluster silhouette scores for stylometric axis.
        min_coherence:       Minimum silhouette score to consider a cluster coherent.

    Returns:
        Dict with keys:
          - register_candidates: list of dicts
          - contingency_matrix:  list of lists (int)
          - semantic_cluster_ids: list of str "sc-N"
          - stylometric_cluster_ids: list of str "st-N"
    """
    sem_unique = sorted(set(semantic_labels.tolist()))
    styl_unique = sorted(set(stylometric_labels.tolist()))

    sem_index = {c: i for i, c in enumerate(sem_unique)}
    styl_index = {c: i for i, c in enumerate(styl_unique)}

    n_sem = len(sem_unique)
    n_styl = len(styl_unique)

    # Build contingency matrix and track which IDs land in each (sem, styl) cell
    # cell_ids[i][j] = set of paragraph IDs
    cell_ids: list[list[set[str]]] = [[set() for _ in range(n_styl)] for _ in range(n_sem)]

    for id_, sl, stl in zip(ids, semantic_labels.tolist(), stylometric_labels.tolist()):
        i = sem_index[sl]
        j = styl_index[stl]
        cell_ids[i][j].add(id_)

    # Build row/col marginal sets for Jaccard computation
    sem_sets: list[set[str]] = [set() for _ in range(n_sem)]
    styl_sets: list[set[str]] = [set() for _ in range(n_styl)]
    for id_, sl, stl in zip(ids, semantic_labels.tolist(), stylometric_labels.tolist()):
        sem_sets[sem_index[sl]].add(id_)
        styl_sets[styl_index[stl]].add(id_)

    contingency_matrix = [[len(cell_ids[i][j]) for j in range(n_styl)] for i in range(n_sem)]

    # Determine which clusters are coherent (silhouette > min_coherence)
    use_coherence = sem_coherence is not None and styl_coherence is not None
    if use_coherence:
        coherent_sem = {cl for cl, s in sem_coherence.items() if s >= min_coherence}
        coherent_styl = {cl for cl, s in styl_coherence.items() if s >= min_coherence}
        print(
            f"Coherent clusters: {len(coherent_sem)} semantic, {len(coherent_styl)} stylometric "
            f"(silhouette >= {min_coherence})",
            file=sys.stderr,
        )

    register_candidates = []
    for i, sc in enumerate(sem_unique):
        for j, stc in enumerate(styl_unique):
            intersection = cell_ids[i][j]
            count = len(intersection)
            if count < min_register_size:
                continue
            union = sem_sets[i] | styl_sets[j]
            jaccard = len(intersection) / len(union) if union else 0.0

            if use_coherence:
                # Coherence mode: both parent clusters must be coherent,
                # and the intersection must be large enough
                sem_ok = sc in coherent_sem
                styl_ok = stc in coherent_styl
                if sem_ok and styl_ok:
                    register_candidates.append(
                        {
                            "semantic_cluster": f"sc-{sc}",
                            "stylometric_cluster": f"st-{stc}",
                            "paragraph_count": count,
                            "jaccard_index": round(jaccard, 6),
                            "sem_silhouette": round(sem_coherence.get(sc, 0.0), 4),
                            "styl_silhouette": round(styl_coherence.get(stc, 0.0), 4),
                            "paragraph_ids": sorted(intersection),
                        }
                    )
            else:
                # Jaccard mode (legacy)
                if jaccard >= jaccard_threshold:
                    register_candidates.append(
                        {
                            "semantic_cluster": f"sc-{sc}",
                            "stylometric_cluster": f"st-{stc}",
                            "paragraph_count": count,
                            "jaccard_index": round(jaccard, 6),
                            "paragraph_ids": sorted(intersection),
                        }
                    )

    # Sort candidates by paragraph count descending
    register_candidates.sort(key=lambda x: x["paragraph_count"], reverse=True)

    mode = "coherence" if use_coherence else f"jaccard>={jaccard_threshold}"
    print(
        f"Cross-reference: {len(register_candidates)} register candidates "
        f"({mode}, n>={min_register_size}).",
        file=sys.stderr,
    )

    return {
        "register_candidates": register_candidates,
        "contingency_matrix": contingency_matrix,
        "semantic_cluster_ids": [f"sc-{c}" for c in sem_unique],
        "stylometric_cluster_ids": [f"st-{c}" for c in styl_unique],
    }


# ---------------------------------------------------------------------------
# Variance bounds
# ---------------------------------------------------------------------------


def compute_variance_bounds(
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    author_ids: list[str] | None = None,
) -> dict:
    """Compute per-cluster centroid and within-cluster variance.

    Args:
        features:     Feature matrix [N, D].
        labels:       Cluster label array [N] (int, no -1).
        feature_names: Names for the D features.
        author_ids:   Optional [N] list of author identifiers; triggers
                      per-author within-cluster variance computation.

    Returns:
        Dict mapping str(cluster_label) to stats dict.
    """
    unique_labels = sorted(set(labels.tolist()))
    result: dict[str, dict] = {}

    for cl in unique_labels:
        mask = labels == cl
        cluster_features = features[mask]  # [M, D]
        centroid = cluster_features.mean(axis=0)  # [D]
        diffs = cluster_features - centroid  # [M, D]
        sq_dists = (diffs**2).sum(axis=1)  # [M]
        within_var = float(sq_dists.mean())

        stats: dict[str, Any] = {
            "centroid": centroid.tolist(),
            "within_cluster_variance": within_var,
            "paragraph_count": int(mask.sum()),
            "feature_names": feature_names,
        }

        if author_ids is not None:
            cluster_author_ids = [author_ids[i] for i, m in enumerate(mask.tolist()) if m]
            unique_authors = sorted(set(cluster_author_ids))
            per_author: dict[str, float] = {}
            for author in unique_authors:
                author_mask_local = [a == author for a in cluster_author_ids]
                author_features = cluster_features[author_mask_local]
                if len(author_features) < 2:
                    per_author[author] = 0.0
                else:
                    author_diffs = author_features - centroid
                    per_author[author] = float(((author_diffs**2).sum(axis=1)).mean())
            stats["per_author_variance"] = per_author

        result[str(cl)] = stats

    return result


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _to_serializable(obj: Any) -> Any:
    """Recursively convert numpy types to Python-native for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_serializable(data), fh, indent=2)
    print(f"Wrote {path}", file=sys.stderr)


def _sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for an artifact or pipeline input."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    """Hash array type, shape, and contiguous bytes for fit-state provenance."""
    contiguous = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(json.dumps(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    stylometry_path: str | Path,
    embeddings_dir: str | Path,
    output_dir: str | Path,
    split_manifest_path: str | Path | None = None,
    semantic_min_cluster: int = 15,
    stylometric_min_cluster: int = 10,
    jaccard_threshold: float = 0.3,
    min_register_size: int = 20,
    skip_viz: bool = False,
    styl_umap_dims_override: int | None = None,
    skip_pca: bool = False,
    min_train_per_register: int | None = None,
    min_validation_per_register: int = 0,
    min_test_per_register: int = 0,
) -> dict:
    """End-to-end clustering pipeline.

    Steps:
    1. Load and align inputs.
    2. Validate the split manifest and isolate train rows.
    3. Fit scaler/PCA/UMAP/HDBSCAN on train rows only.
    4. Assign held-out rows through train-fitted transforms and centroids.
    5. Discover, name, and profile registers from train rows only.
    6. Validate per-register split coverage and serialize outputs.

    Args:
        stylometry_path:        Path to stylometry JSON.
        embeddings_dir:         Directory with embeddings.npy and ids.json.
        output_dir:             Directory to write all outputs.
        split_manifest_path:    Required JSONL mapping every paragraph to an
                                indivisible train/validation/test component.
        semantic_min_cluster:   HDBSCAN min_cluster_size for semantic axis.
        stylometric_min_cluster: HDBSCAN min_cluster_size for stylometric axis.
        jaccard_threshold:      Minimum Jaccard index for register candidates.
        min_register_size:      Minimum paragraph count for register candidates.
        skip_viz:               If True, skip visualization step.
        min_train_per_register: Required train coverage (defaults to
                                min_register_size).
        min_validation_per_register: Required validation coverage.
        min_test_per_register:  Required test coverage.

    Returns:
        Dict with all pipeline results (for programmatic use).
    """
    from sklearn.preprocessing import StandardScaler

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Never leave a prior successful manifest behind when a refit fails partway.
    (output_dir / "manifest.json").unlink(missing_ok=True)

    if split_manifest_path is None:
        raise ValueError("split_manifest_path is required before clustering can fit")
    coverage_minima = {
        "train": (
            min_register_size
            if min_train_per_register is None
            else min_train_per_register
        ),
        "validation": min_validation_per_register,
        "test": min_test_per_register,
    }
    for split, minimum in coverage_minima.items():
        if not isinstance(minimum, int) or minimum < 0:
            raise ValueError(f"minimum coverage for {split} must be a non-negative integer")

    pca_components: int | None = None
    pca_explained_variance: float | None = None
    scaler_metadata: dict[str, Any] | None = None
    pca_metadata: dict[str, Any] | None = None
    styl_umap_dims = 2
    fit_mode = "dual_axis"

    # 1. Load
    print("=== Step 1: Loading inputs ===", file=sys.stderr)
    ids, semantic_embeddings, stylometric_features, feature_names = load_inputs(
        stylometry_path, embeddings_dir
    )

    from holler_ml.clustering.assignment import load_split_manifest

    split_manifest = load_split_manifest(split_manifest_path, ids)
    train_indices = split_manifest.indices(ids, "train")
    held_out_indices = np.array(
        [
            index
            for index, paragraph_id in enumerate(ids)
            if split_manifest.by_id[paragraph_id]["split"] != "train"
        ],
        dtype=np.int64,
    )
    train_ids = [ids[index] for index in train_indices]
    semantic_train = semantic_embeddings[train_indices]
    semantic_held_out = semantic_embeddings[held_out_indices]
    stylometric_train = stylometric_features[train_indices]
    stylometric_held_out = stylometric_features[held_out_indices]

    n = len(ids)
    train_n = len(train_ids)
    sem_umap_dims = 30  # semantic UMAP target dimensions
    # Guard: need n > n_components for UMAP, and n >= min_cluster_size for HDBSCAN.
    # Use the strictest constraint.
    umap_min = sem_umap_dims + 2  # comfortable margin above n_components
    cluster_min = min(semantic_min_cluster, stylometric_min_cluster)
    total_min = max(cluster_min, umap_min)
    if train_n < total_min:
        warnings.warn(
            f"Only {train_n} train paragraphs, fewer than min_cluster_size={total_min}. "
            "Assigning all to a single cluster.",
            stacklevel=2,
        )
        print(
            f"WARNING: {train_n} train paragraphs < min_cluster_size. Single-cluster mode.",
            file=sys.stderr,
        )
        sem_train_labels = np.zeros(train_n, dtype=np.int64)
        styl_train_labels = np.zeros(train_n, dtype=np.int64)
        sem_train_reduced = semantic_train[:, :2].copy()
        styl_train_reduced = stylometric_train[:, :2].copy()
        sem_held_out_reduced = semantic_held_out[:, :2].copy()
        styl_held_out_reduced = stylometric_held_out[:, :2].copy()
        sem_clusterer = None
        styl_clusterer = None
        sem_reducer = None
        styl_reducer = None
        fit_mode = "single_cluster"
    else:
        # 2. Normalize stylometric features (optionally PCA reduce)
        scaler = StandardScaler()
        stylometric_train_scaled = scaler.fit_transform(stylometric_train).astype(np.float32)
        if len(held_out_indices):
            stylometric_held_out_scaled = scaler.transform(stylometric_held_out).astype(np.float32)
        else:
            stylometric_held_out_scaled = np.empty(
                (0, stylometric_train.shape[1]), dtype=np.float32
            )
        scaler_metadata = {
            "mean": np.asarray(scaler.mean_).tolist(),
            "scale": np.asarray(scaler.scale_).tolist(),
            "mean_sha256": _sha256_array(np.asarray(scaler.mean_)),
            "scale_sha256": _sha256_array(np.asarray(scaler.scale_)),
        }

        if skip_pca:
            print("=== Step 2: Normalizing stylometric features (no PCA) ===", file=sys.stderr)
            print(
                f"Using raw {stylometric_train_scaled.shape[1]} features (PCA skipped)",
                file=sys.stderr,
            )
            stylometric_train_for_clustering = stylometric_train_scaled
            stylometric_held_out_for_clustering = stylometric_held_out_scaled
        else:
            print(
                "=== Step 2: Normalizing + PCA reducing stylometric features ===", file=sys.stderr
            )
            from sklearn.decomposition import PCA

            # PCA to remove correlated features; keep components explaining 90% variance
            pca = PCA(n_components=0.90, random_state=CLUSTER_RANDOM_SEED)
            stylometric_train_for_clustering = pca.fit_transform(
                stylometric_train_scaled
            ).astype(np.float32)
            if len(held_out_indices):
                stylometric_held_out_for_clustering = pca.transform(
                    stylometric_held_out_scaled
                ).astype(np.float32)
            else:
                stylometric_held_out_for_clustering = np.empty(
                    (0, stylometric_train_for_clustering.shape[1]), dtype=np.float32
                )
            pca_components = int(stylometric_train_for_clustering.shape[1])
            pca_explained_variance = float(pca.explained_variance_ratio_.sum())
            pca_metadata = {
                "components_sha256": _sha256_array(np.asarray(pca.components_)),
                "mean_sha256": _sha256_array(np.asarray(pca.mean_)),
                "explained_variance_ratio": np.asarray(
                    pca.explained_variance_ratio_
                ).tolist(),
            }
            print(
                f"PCA: {stylometric_train_scaled.shape[1]} features -> "
                f"{stylometric_train_for_clustering.shape[1]} components "
                f"({pca_explained_variance:.1%} variance explained)",
                file=sys.stderr,
            )

        # 3. Cluster semantic axis
        print("=== Step 3: Semantic clustering ===", file=sys.stderr)
        sem_raw_labels, sem_train_reduced, sem_clusterer, sem_reducer = cluster_axis(
            semantic_train,
            n_components=30,
            metric="cosine",
            min_cluster_size=semantic_min_cluster,
            random_state=CLUSTER_RANDOM_SEED,
        )

        # 4. Cluster stylometric axis
        print("=== Step 4: Stylometric clustering ===", file=sys.stderr)
        if styl_umap_dims_override is not None:
            styl_umap_dims = max(styl_umap_dims_override, 2)
        else:
            styl_umap_dims = min(stylometric_train_for_clustering.shape[1] - 1, 10)
            styl_umap_dims = max(styl_umap_dims, 2)
        styl_raw_labels, styl_train_reduced, styl_clusterer, styl_reducer = cluster_axis(
            stylometric_train_for_clustering,
            n_components=styl_umap_dims,
            metric="euclidean",
            min_cluster_size=stylometric_min_cluster,
            random_state=CLUSTER_RANDOM_SEED,
        )

        # 5. Assign noise
        print("=== Step 5: Assigning noise points ===", file=sys.stderr)
        sem_train_labels = assign_noise(sem_raw_labels, sem_train_reduced)
        styl_train_labels = assign_noise(styl_raw_labels, styl_train_reduced)
        if len(held_out_indices):
            sem_held_out_reduced = np.asarray(
                sem_reducer.transform(semantic_held_out), dtype=np.float32
            )
            styl_held_out_reduced = np.asarray(
                styl_reducer.transform(stylometric_held_out_for_clustering), dtype=np.float32
            )
        else:
            sem_held_out_reduced = np.empty(
                (0, sem_train_reduced.shape[1]), dtype=np.float32
            )
            styl_held_out_reduced = np.empty(
                (0, styl_train_reduced.shape[1]), dtype=np.float32
            )

    from holler_ml.clustering.assignment import (
        centroids_for_manifest,
        nearest_training_centroids,
    )

    sem_held_out_labels, sem_centroids = nearest_training_centroids(
        sem_train_reduced,
        sem_train_labels,
        sem_held_out_reduced,
    )
    styl_held_out_labels, styl_centroids = nearest_training_centroids(
        styl_train_reduced,
        styl_train_labels,
        styl_held_out_reduced,
    )

    sem_labels = np.empty(n, dtype=np.int64)
    styl_labels = np.empty(n, dtype=np.int64)
    sem_labels[train_indices] = sem_train_labels
    sem_labels[held_out_indices] = sem_held_out_labels
    styl_labels[train_indices] = styl_train_labels
    styl_labels[held_out_indices] = styl_held_out_labels

    sem_reduced = np.empty((n, sem_train_reduced.shape[1]), dtype=np.float32)
    styl_reduced = np.empty((n, styl_train_reduced.shape[1]), dtype=np.float32)
    sem_reduced[train_indices] = sem_train_reduced
    sem_reduced[held_out_indices] = sem_held_out_reduced
    styl_reduced[train_indices] = styl_train_reduced
    styl_reduced[held_out_indices] = styl_held_out_reduced

    # 5.5. Compute coherence scores per cluster, using train rows only.
    # Use UMAP-reduced embeddings for silhouette (much faster than full-dim)
    print("=== Step 5.5: Scoring cluster coherence (on reduced embeddings) ===", file=sys.stderr)
    sem_coherence = score_cluster_coherence(sem_train_reduced, sem_train_labels)
    styl_coherence = score_cluster_coherence(styl_train_reduced, styl_train_labels)

    for cl, score in sorted(sem_coherence.items()):
        print(f"  Semantic cluster {cl}: silhouette={score:.3f}", file=sys.stderr)
    for cl, score in sorted(styl_coherence.items()):
        print(f"  Stylometric cluster {cl}: silhouette={score:.3f}", file=sys.stderr)

    # 6. Cross-reference
    print("=== Step 6: Cross-referencing axes ===", file=sys.stderr)
    cross_ref = cross_reference(
        sem_train_labels,
        styl_train_labels,
        train_ids,
        jaccard_threshold=jaccard_threshold,
        min_register_size=min_register_size,
        sem_coherence=sem_coherence,
        styl_coherence=styl_coherence,
    )

    # 7. Variance bounds (use reduced embeddings for speed)
    print("=== Step 7: Computing variance bounds ===", file=sys.stderr)
    sem_feature_names = [f"sem_dim_{i}" for i in range(sem_train_reduced.shape[1])]
    sem_variance = compute_variance_bounds(
        sem_train_reduced, sem_train_labels, feature_names=sem_feature_names
    )
    styl_variance = compute_variance_bounds(
        stylometric_train, styl_train_labels, feature_names=feature_names
    )

    # 8. Visualization
    if not skip_viz:
        print("=== Step 8: Generating visualizations ===", file=sys.stderr)
        try:
            from holler_ml.clustering.visualize import generate_all_visualizations

            generate_all_visualizations(
                semantic_train,
                stylometric_train,
                sem_train_labels,
                styl_train_labels,
                train_ids,
                output_dir,
            )
        except ImportError:
            print(
                "WARNING: visualization dependencies not installed, skipping.",
                file=sys.stderr,
            )
        except Exception as exc:
            print(f"WARNING: Visualization failed: {exc}", file=sys.stderr)

    # 8.5. Automated register labeling
    print("=== Step 8.5: Labeling registers ===", file=sys.stderr)
    from holler_ml.clustering.labeler import (
        PRODUCTION_BASE_MODEL,
        default_lora_params,
        export_register_profiles,
        generate_registers,
    )

    register_map, backfill_pairs = generate_registers(
        cross_ref, stylometric_train, feature_names, train_ids
    )

    # Backfill training register membership, then annotate held-out rows whose
    # independently assigned axis pair matches a train-discovered register.
    backfill_lookup: dict[str, str] = {}
    for reg_id, para_ids in backfill_pairs:
        for pid in para_ids:
            backfill_lookup[pid] = reg_id

    pair_to_register: dict[tuple[str, str], str] = {}
    for register, candidate in zip(
        register_map.get("registers", []),
        cross_ref.get("register_candidates", []),
    ):
        pair_to_register[
            (candidate["semantic_cluster"], candidate["stylometric_cluster"])
        ] = register["id"]

    # 9. Serialize outputs
    print("=== Step 9: Writing outputs ===", file=sys.stderr)

    # cluster_assignments.json
    sem_label_strs = {id_: f"sc-{int(sl)}" for id_, sl in zip(ids, sem_labels.tolist())}
    styl_label_strs = {id_: f"st-{int(stl)}" for id_, stl in zip(ids, styl_labels.tolist())}

    cluster_assignments = []
    for id_ in ids:
        split_row = split_manifest.by_id[id_]
        split = split_row["split"]
        semantic_cluster = sem_label_strs[id_]
        stylometric_cluster = styl_label_strs[id_]
        register_label = backfill_lookup.get(id_)
        if split != "train":
            register_label = pair_to_register.get((semantic_cluster, stylometric_cluster))
        cluster_assignments.append(
            {
                "paragraph_id": id_,
                "work_id": split_row["work_id"],
                "component_id": split_row["component_id"],
                "split": split,
                "semantic_cluster": semantic_cluster,
                "stylometric_cluster": stylometric_cluster,
                "register_label": register_label,
                "assignment_method": (
                    "training_fit" if split == "train" else "nearest_training_centroid"
                ),
            }
        )

    from holler_ml.clustering.assignment import validate_register_coverage

    coverage_report = validate_register_coverage(
        [register["id"] for register in register_map.get("registers", [])],
        cluster_assignments,
        coverage_minima,
    )
    coverage_report["schema_version"] = HOLLER_ML_SCHEMA_VERSION
    _write_json(output_dir / "coverage_report.json", coverage_report)
    if coverage_report["status"] != "complete":
        deficits = [
            f"{row['register_id']}: {row['deficits']}"
            for row in coverage_report["registers"]
            if row["deficits"]
        ]
        raise ValueError("insufficient per-register split coverage; " + "; ".join(deficits))

    # Runtime style profiles are learned from training rows only. Preserve
    # those fit members explicitly, then make the public register selection
    # include independently assigned validation/test rows so mirror generation
    # can actually materialize every frozen split.
    export_register_profiles(
        register_map,
        stylometric_train,
        feature_names,
        train_ids,
        output_path=output_dir / "register_profiles.ron",
        json_output_path=output_dir / "register_profiles.json",
    )
    assigned_by_register: dict[str, list[str]] = {
        register["id"]: [] for register in register_map.get("registers", [])
    }
    for assignment in cluster_assignments:
        label = assignment["register_label"]
        if label in assigned_by_register:
            assigned_by_register[label].append(assignment["paragraph_id"])
    for register in register_map.get("registers", []):
        register["fit_paragraph_ids"] = sorted(register["paragraph_ids"])
        register["paragraph_ids"] = sorted(assigned_by_register[register["id"]])

    _write_json(output_dir / "registers.json", register_map)
    _write_json(output_dir / "cluster_assignments.json", cluster_assignments)

    # cross_reference.json
    _write_json(output_dir / "cross_reference.json", cross_ref)

    # variance_bounds.json
    variance_bounds = {
        "semantic": sem_variance,
        "stylometric": styl_variance,
    }
    _write_json(output_dir / "variance_bounds.json", variance_bounds)

    # pipeline_params.json
    pipeline_params = {
        "stylometry_path": str(stylometry_path),
        "embeddings_dir": str(embeddings_dir),
        "output_dir": str(output_dir),
        "semantic_min_cluster": semantic_min_cluster,
        "stylometric_min_cluster": stylometric_min_cluster,
        "jaccard_threshold": jaccard_threshold,
        "min_register_size": min_register_size,
        "skip_viz": skip_viz,
        "skip_pca": skip_pca,
        "styl_umap_dims_override": styl_umap_dims_override,
        "semantic_umap_dimensions": int(sem_reduced.shape[1]),
        "stylometric_umap_dimensions": int(styl_reduced.shape[1]),
        "random_seed": CLUSTER_RANDOM_SEED,
        "n_jobs": CLUSTER_N_JOBS,
        "n_paragraphs": n,
        "n_train_paragraphs": train_n,
        "n_held_out_paragraphs": int(len(held_out_indices)),
        "split_manifest_path": str(split_manifest_path),
        "min_train_per_register": coverage_minima["train"],
        "min_validation_per_register": coverage_minima["validation"],
        "min_test_per_register": coverage_minima["test"],
        "n_semantic_clusters": int(len(set(sem_train_labels.tolist()))),
        "n_stylometric_clusters": int(len(set(styl_train_labels.tolist()))),
        "n_register_candidates": len(cross_ref["register_candidates"]),
    }
    _write_json(output_dir / "pipeline_params.json", pipeline_params)

    lora_defaults = default_lora_params()
    fit_state = {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "mode": fit_mode,
        "random_seed": CLUSTER_RANDOM_SEED,
        "n_jobs": CLUSTER_N_JOBS,
        "split": {
            "sha256": split_manifest.sha256,
            "counts": split_manifest.counts,
            "component_count": split_manifest.component_count,
            "fit_id_sha256": split_manifest.fit_id_sha256,
        },
        "assignment": {
            "method": "nearest_training_centroid",
            "distance": "squared_euclidean_in_axis_reduction",
            "semantic_centroids": centroids_for_manifest(sem_centroids),
            "stylometric_centroids": centroids_for_manifest(styl_centroids),
        },
        "semantic": {
            "input_dimensions": int(semantic_embeddings.shape[1]),
            "umap": {
                "n_components": int(sem_reduced.shape[1]),
                "metric": "cosine",
                "random_state": CLUSTER_RANDOM_SEED,
                "n_jobs": CLUSTER_N_JOBS,
                "low_memory": False,
                "enabled": fit_mode != "single_cluster",
                "fit_rows": train_n if fit_mode != "single_cluster" else 0,
                "held_out_transform": (
                    "umap.transform" if fit_mode != "single_cluster" else "identity_first_2"
                ),
            },
            "hdbscan": {
                "min_cluster_size": semantic_min_cluster,
                "prediction_data": True,
                "core_dist_n_jobs": CLUSTER_N_JOBS,
                "enabled": fit_mode != "single_cluster",
                "fit_rows": train_n if fit_mode != "single_cluster" else 0,
            },
        },
        "stylometric": {
            "input_dimensions": int(stylometric_features.shape[1]),
            "standard_scaler": {
                "enabled": fit_mode != "single_cluster",
                "fit_rows": train_n if fit_mode != "single_cluster" else 0,
                "metadata": scaler_metadata,
            },
            "pca": {
                "enabled": not skip_pca and fit_mode != "single_cluster",
                "requested_variance": (
                    0.90 if not skip_pca and fit_mode != "single_cluster" else None
                ),
                "n_components": pca_components,
                "explained_variance": pca_explained_variance,
                "random_state": CLUSTER_RANDOM_SEED,
                "metadata": pca_metadata,
            },
            "umap": {
                "n_components": int(styl_reduced.shape[1]),
                "metric": "euclidean",
                "random_state": CLUSTER_RANDOM_SEED,
                "n_jobs": CLUSTER_N_JOBS,
                "low_memory": False,
                "enabled": fit_mode != "single_cluster",
                "fit_rows": train_n if fit_mode != "single_cluster" else 0,
                "held_out_transform": (
                    "umap.transform" if fit_mode != "single_cluster" else "identity_first_2"
                ),
            },
            "hdbscan": {
                "min_cluster_size": stylometric_min_cluster,
                "prediction_data": True,
                "core_dist_n_jobs": CLUSTER_N_JOBS,
                "enabled": fit_mode != "single_cluster",
                "fit_rows": train_n if fit_mode != "single_cluster" else 0,
            },
        },
        "register_defaults": {
            "base_model": PRODUCTION_BASE_MODEL,
            **lora_defaults,
            "profile_sigma_multiplier": 1.0,
        },
    }
    _write_json(output_dir / "fit_state.json", fit_state)

    output_names = [
        "cluster_assignments.json",
        "cross_reference.json",
        "variance_bounds.json",
        "pipeline_params.json",
        "registers.json",
        "register_profiles.json",
        "register_profiles.ron",
        "fit_state.json",
        "coverage_report.json",
    ]
    input_paths = [
        ("stylometry.json", Path(stylometry_path)),
        ("embeddings.npy", Path(embeddings_dir) / "embeddings.npy"),
        ("ids.json", Path(embeddings_dir) / "ids.json"),
        ("split-manifest.jsonl", Path(split_manifest_path)),
    ]
    manifest = {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "artifact": "hoot.clustering",
        "inputs": [
            {"name": name, "sha256": _sha256_file(path)} for name, path in input_paths
        ],
        "outputs": [
            {"path": name, "sha256": _sha256_file(output_dir / name)}
            for name in output_names
        ],
        "fit": fit_state,
        "summary": {
            "paragraphs": n,
            "train_paragraphs": train_n,
            "validation_paragraphs": split_manifest.counts["validation"],
            "test_paragraphs": split_manifest.counts["test"],
            "semantic_clusters": pipeline_params["n_semantic_clusters"],
            "stylometric_clusters": pipeline_params["n_stylometric_clusters"],
            "registers": len(register_map["registers"]),
        },
    }
    _write_json(output_dir / "manifest.json", manifest)

    print("=== Pipeline complete ===", file=sys.stderr)

    return {
        "ids": ids,
        "semantic_labels": sem_labels,
        "stylometric_labels": styl_labels,
        "semantic_train_labels": sem_train_labels,
        "stylometric_train_labels": styl_train_labels,
        "semantic_reduced": sem_reduced,
        "stylometric_reduced": styl_reduced,
        "semantic_clusterer": sem_clusterer,
        "stylometric_clusterer": styl_clusterer,
        "cross_reference": cross_ref,
        "semantic_variance": sem_variance,
        "stylometric_variance": styl_variance,
        "cluster_assignments": cluster_assignments,
        "register_map": register_map,
        "backfill_pairs": backfill_pairs,
        "pipeline_params": pipeline_params,
        "fit_state": fit_state,
        "coverage_report": coverage_report,
        "manifest": manifest,
    }
