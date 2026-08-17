"""UMAP 2D projections for cluster visualization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def plot_2d_umap(
    high_d_embeddings: np.ndarray,
    labels: np.ndarray,
    title: str,
    output_png: str | Path,
    metric: str = "cosine",
    random_state: int = 42,
) -> np.ndarray:
    """
    Reduce to 2D via UMAP, plot with matplotlib, save PNG.

    Args:
        high_d_embeddings: N x D array (can be 768d semantic or 32d stylometric)
        labels: N-length array of integer cluster labels
        title: plot title
        output_png: path to save PNG
        metric: UMAP distance metric
        random_state: for reproducibility

    Returns:
        The 2D UMAP coordinates (N x 2) for reuse in interactive plot
    """
    import matplotlib
    import umap

    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt

    print(f"Computing 2D UMAP projection ({metric})...", file=sys.stderr)
    reducer = umap.UMAP(n_components=2, metric=metric, random_state=random_state)
    coords_2d = reducer.fit_transform(high_d_embeddings)

    unique_labels = sorted(set(labels))
    n_clusters = len(unique_labels)

    # Use a colormap that handles many clusters
    cmap = plt.cm.get_cmap("tab20" if n_clusters <= 20 else "nipy_spectral", n_clusters)

    fig, ax = plt.subplots(figsize=(12, 8))
    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            c=[cmap(i)],
            label=f"Cluster {label}",
            s=10,
            alpha=0.6,
        )

    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8, markerscale=2)
    plt.tight_layout()
    plt.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_png}", file=sys.stderr)
    return coords_2d


def plot_2d_interactive(
    coords_2d: np.ndarray,
    labels: np.ndarray,
    ids: list[str],
    title: str,
    output_html: str | Path,
    sample_texts: dict[str, str] | None = None,
) -> None:
    """
    Create interactive plotly scatter from pre-computed 2D coordinates.

    Args:
        coords_2d: N x 2 array (from plot_2d_umap return value)
        labels: N-length cluster labels
        ids: paragraph IDs for hover text
        title: plot title
        output_html: output path
        sample_texts: optional dict of id -> text snippet for hover
    """
    import plotly.graph_objects as go

    unique_labels = sorted(set(labels))

    fig = go.Figure()

    # Use plotly's default color cycle
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
        "#aec7e8",
        "#ffbb78",
        "#98df8a",
        "#ff9896",
        "#c5b0d5",
        "#c49c94",
        "#f7b6d2",
        "#c7c7c7",
        "#dbdb8d",
        "#9edae5",
    ]

    for i, label in enumerate(unique_labels):
        mask = labels == label
        cluster_ids = [ids[j] for j in range(len(ids)) if mask[j]]

        hover_texts = []
        for pid in cluster_ids:
            hover = f"ID: {pid}"
            if sample_texts and pid in sample_texts:
                snippet = sample_texts[pid][:150].replace("\n", " ")
                hover += f"<br>{snippet}..."
            hover_texts.append(hover)

        fig.add_trace(
            go.Scatter(
                x=coords_2d[mask, 0].tolist(),
                y=coords_2d[mask, 1].tolist(),
                mode="markers",
                marker=dict(
                    size=5,
                    color=colors[i % len(colors)],
                    opacity=0.6,
                ),
                name=f"Cluster {label}",
                text=hover_texts,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title=title,
        width=1000,
        height=700,
        template="plotly_white",
    )

    fig.write_html(str(output_html))
    print(f"Saved: {output_html}", file=sys.stderr)


def generate_all_visualizations(
    semantic_embeddings: np.ndarray,
    stylometric_features: np.ndarray,
    sem_labels: np.ndarray,
    styl_labels: np.ndarray,
    ids: list[str],
    output_dir: str | Path,
    sample_texts: dict[str, str] | None = None,
) -> None:
    """Generate all four visualization files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Semantic axis
    sem_2d = plot_2d_umap(
        semantic_embeddings,
        sem_labels,
        "Semantic Clusters (UMAP 2D)",
        output_dir / "viz_semantic.png",
        metric="cosine",
    )
    plot_2d_interactive(
        sem_2d,
        sem_labels,
        ids,
        "Semantic Clusters (Interactive)",
        output_dir / "viz_semantic.html",
        sample_texts=sample_texts,
    )

    # Stylometric axis
    styl_2d = plot_2d_umap(
        stylometric_features,
        styl_labels,
        "Stylometric Clusters (UMAP 2D)",
        output_dir / "viz_stylometric.png",
        metric="euclidean",
    )
    plot_2d_interactive(
        styl_2d,
        styl_labels,
        ids,
        "Stylometric Clusters (Interactive)",
        output_dir / "viz_stylometric.html",
        sample_texts=sample_texts,
    )
