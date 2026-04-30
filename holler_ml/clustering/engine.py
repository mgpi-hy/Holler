"""Dual-axis clustering engine for prose register discovery."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np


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
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Run UMAP dimensionality reduction then HDBSCAN clustering.

    Args:
        embeddings:        Input feature matrix [N, D].
        n_components:      UMAP output dimensionality.
        metric:            Distance metric for UMAP (e.g. "cosine", "euclidean").
        min_cluster_size:  HDBSCAN min_cluster_size.
        random_state:      UMAP random seed (default 42).

    Returns:
        (labels [N], reduced [N, n_components], hdbscan_clusterer)
        labels follows HDBSCAN convention: -1 = noise.
    """
    import umap
    import hdbscan as hdbscan_module

    print(
        f"UMAP: {embeddings.shape} -> {n_components}d ({metric})...",
        file=sys.stderr,
    )
    reducer = umap.UMAP(
        n_components=n_components,
        metric=metric,
        random_state=None,  # Allow parallel (n_jobs=-1); random_state forces single-thread
        n_jobs=-1,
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
        core_dist_n_jobs=-1,
    )
    clusterer.fit(reduced)
    labels: np.ndarray = clusterer.labels_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    print(
        f"Found {n_clusters} clusters, {n_noise} noise points.",
        file=sys.stderr,
    )
    return labels, reduced, clusterer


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
    non_noise = [l for l in unique_labels if l != -1]

    if len(non_noise) < 2:
        # Can't compute silhouette with < 2 clusters
        return {l: 0.0 for l in non_noise}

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
    unique_clusters = [l for l in np.unique(labels) if l != -1]

    if len(unique_clusters) == 0:
        warnings.warn(
            "All points were assigned as noise by HDBSCAN. "
            "Assigning everything to cluster 0.",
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
    centroids = np.stack([
        reduced_embeddings[labels == c].mean(axis=0)
        for c in unique_clusters
    ])  # [K, n_components]

    # For each noise point, find nearest centroid
    noise_points = reduced_embeddings[noise_mask]  # [M, n_components]
    # Pairwise squared distances: [M, K]
    diffs = noise_points[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    sq_dists = (diffs ** 2).sum(axis=2)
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
    cell_ids: list[list[set[str]]] = [
        [set() for _ in range(n_styl)] for _ in range(n_sem)
    ]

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
                    register_candidates.append({
                        "semantic_cluster": f"sc-{sc}",
                        "stylometric_cluster": f"st-{stc}",
                        "paragraph_count": count,
                        "jaccard_index": round(jaccard, 6),
                        "sem_silhouette": round(sem_coherence.get(sc, 0.0), 4),
                        "styl_silhouette": round(styl_coherence.get(stc, 0.0), 4),
                        "paragraph_ids": sorted(intersection),
                    })
            else:
                # Jaccard mode (legacy)
                if jaccard >= jaccard_threshold:
                    register_candidates.append({
                        "semantic_cluster": f"sc-{sc}",
                        "stylometric_cluster": f"st-{stc}",
                        "paragraph_count": count,
                        "jaccard_index": round(jaccard, 6),
                        "paragraph_ids": sorted(intersection),
                    })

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
        sq_dists = (diffs ** 2).sum(axis=1)  # [M]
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
                    per_author[author] = float(((author_diffs ** 2).sum(axis=1)).mean())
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


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    stylometry_path: str | Path,
    embeddings_dir: str | Path,
    output_dir: str | Path,
    semantic_min_cluster: int = 15,
    stylometric_min_cluster: int = 10,
    jaccard_threshold: float = 0.3,
    min_register_size: int = 20,
    skip_viz: bool = False,
    styl_umap_dims_override: int | None = None,
    skip_pca: bool = False,
) -> dict:
    """End-to-end clustering pipeline.

    Steps:
    1. Load and align inputs.
    2. StandardScaler on stylometric features (semantic already cosine-normed).
    3. Cluster semantic axis: UMAP(30d, cosine) -> HDBSCAN.
    4. Cluster stylometric axis: UMAP(15d, euclidean) -> HDBSCAN.
    5. Assign noise on both axes.
    6. Cross-reference axes.
    7. Compute variance bounds (both axes).
    8. Optionally generate visualizations.
    9. Serialize outputs to output_dir.

    Args:
        stylometry_path:        Path to stylometry JSON.
        embeddings_dir:         Directory with embeddings.npy and ids.json.
        output_dir:             Directory to write all outputs.
        semantic_min_cluster:   HDBSCAN min_cluster_size for semantic axis.
        stylometric_min_cluster: HDBSCAN min_cluster_size for stylometric axis.
        jaccard_threshold:      Minimum Jaccard index for register candidates.
        min_register_size:      Minimum paragraph count for register candidates.
        skip_viz:               If True, skip visualization step.

    Returns:
        Dict with all pipeline results (for programmatic use).
    """
    from sklearn.preprocessing import StandardScaler

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load
    print("=== Step 1: Loading inputs ===", file=sys.stderr)
    ids, semantic_embeddings, stylometric_features, feature_names = load_inputs(
        stylometry_path, embeddings_dir
    )

    n = len(ids)
    sem_umap_dims = 30  # semantic UMAP target dimensions
    # Guard: need n > n_components for UMAP, and n >= min_cluster_size for HDBSCAN.
    # Use the strictest constraint.
    umap_min = sem_umap_dims + 2  # comfortable margin above n_components
    cluster_min = min(semantic_min_cluster, stylometric_min_cluster)
    total_min = max(cluster_min, umap_min)
    if n < total_min:
        warnings.warn(
            f"Only {n} paragraphs, fewer than min_cluster_size={total_min}. "
            "Assigning all to a single cluster.",
            stacklevel=2,
        )
        print(
            f"WARNING: {n} paragraphs < min_cluster_size. Single-cluster mode.",
            file=sys.stderr,
        )
        sem_labels = np.zeros(n, dtype=np.int64)
        styl_labels = np.zeros(n, dtype=np.int64)
        sem_reduced = semantic_embeddings[:, :2].copy()
        styl_reduced = stylometric_features[:, :2].copy()
        sem_clusterer = None
        styl_clusterer = None
    else:
        # 2. Normalize stylometric features (optionally PCA reduce)
        scaler = StandardScaler()
        stylometric_scaled = scaler.fit_transform(stylometric_features).astype(np.float32)

        if skip_pca:
            print("=== Step 2: Normalizing stylometric features (no PCA) ===", file=sys.stderr)
            print(
                f"Using raw {stylometric_scaled.shape[1]} features (PCA skipped)",
                file=sys.stderr,
            )
            stylometric_for_clustering = stylometric_scaled
        else:
            print("=== Step 2: Normalizing + PCA reducing stylometric features ===", file=sys.stderr)
            from sklearn.decomposition import PCA
            # PCA to remove correlated features; keep components explaining 90% variance
            pca = PCA(n_components=0.90, random_state=42)
            stylometric_for_clustering = pca.fit_transform(stylometric_scaled).astype(np.float32)
            print(
                f"PCA: {stylometric_scaled.shape[1]} features -> {stylometric_for_clustering.shape[1]} components "
                f"({pca.explained_variance_ratio_.sum():.1%} variance explained)",
                file=sys.stderr,
            )

        # 3. Cluster semantic axis
        print("=== Step 3: Semantic clustering ===", file=sys.stderr)
        sem_raw_labels, sem_reduced, sem_clusterer = cluster_axis(
            semantic_embeddings,
            n_components=30,
            metric="cosine",
            min_cluster_size=semantic_min_cluster,
            random_state=42,
        )

        # 4. Cluster stylometric axis
        print("=== Step 4: Stylometric clustering ===", file=sys.stderr)
        if styl_umap_dims_override is not None:
            styl_umap_dims = max(styl_umap_dims_override, 2)
        else:
            styl_umap_dims = min(stylometric_for_clustering.shape[1] - 1, 10)
            styl_umap_dims = max(styl_umap_dims, 2)
        styl_raw_labels, styl_reduced, styl_clusterer = cluster_axis(
            stylometric_for_clustering,
            n_components=styl_umap_dims,
            metric="euclidean",
            min_cluster_size=stylometric_min_cluster,
            random_state=42,
        )

        # 5. Assign noise
        print("=== Step 5: Assigning noise points ===", file=sys.stderr)
        sem_labels = assign_noise(sem_raw_labels, sem_reduced)
        styl_labels = assign_noise(styl_raw_labels, styl_reduced)

    # 5.5. Compute coherence scores per cluster
    # Use UMAP-reduced embeddings for silhouette (much faster than full-dim)
    print("=== Step 5.5: Scoring cluster coherence (on reduced embeddings) ===", file=sys.stderr)
    sem_coherence = score_cluster_coherence(sem_reduced, sem_labels)
    styl_coherence = score_cluster_coherence(styl_reduced, styl_labels)

    for cl, score in sorted(sem_coherence.items()):
        print(f"  Semantic cluster {cl}: silhouette={score:.3f}", file=sys.stderr)
    for cl, score in sorted(styl_coherence.items()):
        print(f"  Stylometric cluster {cl}: silhouette={score:.3f}", file=sys.stderr)

    # 6. Cross-reference
    print("=== Step 6: Cross-referencing axes ===", file=sys.stderr)
    cross_ref = cross_reference(
        sem_labels,
        styl_labels,
        ids,
        jaccard_threshold=jaccard_threshold,
        min_register_size=min_register_size,
        sem_coherence=sem_coherence,
        styl_coherence=styl_coherence,
    )

    # 7. Variance bounds (use reduced embeddings for speed)
    print("=== Step 7: Computing variance bounds ===", file=sys.stderr)
    sem_feature_names = [f"sem_dim_{i}" for i in range(sem_reduced.shape[1])]
    sem_variance = compute_variance_bounds(
        sem_reduced, sem_labels, feature_names=sem_feature_names
    )
    styl_variance = compute_variance_bounds(
        stylometric_features, styl_labels, feature_names=feature_names
    )

    # 8. Visualization
    if not skip_viz:
        print("=== Step 8: Generating visualizations ===", file=sys.stderr)
        try:
            from holler_ml.clustering.visualize import generate_all_visualizations
            generate_all_visualizations(
                semantic_embeddings, stylometric_features,
                sem_labels, styl_labels, ids, output_dir,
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
    try:
        from holler_ml.clustering.labeler import generate_registers, generate_report
        register_map, backfill_pairs = generate_registers(
            cross_ref, stylometric_features, feature_names, ids
        )
        _write_json(output_dir / "registers.json", register_map)

        # Backfill register_label into cluster_assignments
        backfill_lookup: dict[str, str] = {}
        for reg_id, para_ids in backfill_pairs:
            for pid in para_ids:
                backfill_lookup[pid] = reg_id
    except Exception as exc:
        print(f"WARNING: Register labeling failed: {exc}", file=sys.stderr)
        register_map = {"registers": []}
        backfill_pairs = []
        backfill_lookup = {}

    # 9. Serialize outputs
    print("=== Step 9: Writing outputs ===", file=sys.stderr)

    # cluster_assignments.json
    sem_label_strs = {id_: f"sc-{int(sl)}" for id_, sl in zip(ids, sem_labels.tolist())}
    styl_label_strs = {id_: f"st-{int(stl)}" for id_, stl in zip(ids, styl_labels.tolist())}

    cluster_assignments = [
        {
            "paragraph_id": id_,
            "semantic_cluster": sem_label_strs[id_],
            "stylometric_cluster": styl_label_strs[id_],
            "register_label": backfill_lookup.get(id_),
        }
        for id_ in ids
    ]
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
        "n_paragraphs": n,
        "n_semantic_clusters": int(len(set(sem_labels.tolist()))),
        "n_stylometric_clusters": int(len(set(styl_labels.tolist()))),
        "n_register_candidates": len(cross_ref["register_candidates"]),
    }
    _write_json(output_dir / "pipeline_params.json", pipeline_params)

    print("=== Pipeline complete ===", file=sys.stderr)

    return {
        "ids": ids,
        "semantic_labels": sem_labels,
        "stylometric_labels": styl_labels,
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
    }
