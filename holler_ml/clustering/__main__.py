"""CLI for HOLLER dual-axis clustering and register discovery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Dual-axis clustering and automated register discovery"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    run_parser = subparsers.add_parser("run", help="Run full clustering pipeline")
    run_parser.add_argument("stylometry_output", type=Path, help="Stylometry JSON file")
    run_parser.add_argument("embeddings_dir", type=Path, help="Embeddings directory")
    run_parser.add_argument("output_dir", type=Path, help="Output directory")
    run_parser.add_argument(
        "--split-manifest",
        type=Path,
        required=True,
        help="Leakage-resistant split-manifest JSONL produced before clustering",
    )
    run_parser.add_argument(
        "--semantic-min-cluster-size",
        type=int,
        default=15,
        help="HDBSCAN min_cluster_size for semantic axis (default: 15)",
    )
    run_parser.add_argument(
        "--stylometric-min-cluster-size",
        type=int,
        default=10,
        help="HDBSCAN min_cluster_size for stylometric axis (default: 10)",
    )
    run_parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.3,
        help="Minimum Jaccard index for register candidates (default: 0.3)",
    )
    run_parser.add_argument(
        "--min-register-size",
        type=int,
        default=20,
        help="Minimum paragraph count for register candidates (default: 20)",
    )
    run_parser.add_argument(
        "--min-train-per-register",
        type=int,
        default=None,
        help="Required train rows per retained register (default: --min-register-size)",
    )
    run_parser.add_argument(
        "--min-validation-per-register",
        type=int,
        default=0,
        help="Required validation rows per retained register (default: 0)",
    )
    run_parser.add_argument(
        "--min-test-per-register",
        type=int,
        default=0,
        help="Required test rows per retained register (default: 0)",
    )
    run_parser.add_argument(
        "--skip-viz",
        action="store_true",
        help="Skip visualization generation",
    )
    run_parser.add_argument(
        "--skip-pca",
        action="store_true",
        help="Skip PCA on stylometric features (use raw scaled features)",
    )
    run_parser.add_argument(
        "--styl-umap-dims",
        type=int,
        default=None,
        help="Override UMAP target dimensions for stylometric axis (default: auto)",
    )
    run_parser.add_argument(
        "--paragraph-texts",
        type=Path,
        default=None,
        help="JSON file with paragraph texts for the register report",
    )

    args = parser.parse_args()

    if args.command == "run":
        if not args.stylometry_output.exists():
            print(f"Error: {args.stylometry_output} not found", file=sys.stderr)
            sys.exit(1)
        if not args.embeddings_dir.exists():
            print(f"Error: {args.embeddings_dir} not found", file=sys.stderr)
            sys.exit(1)
        if not args.split_manifest.exists():
            print(f"Error: {args.split_manifest} not found", file=sys.stderr)
            sys.exit(1)

        from holler_ml.clustering.engine import run_pipeline

        results = run_pipeline(
            stylometry_path=args.stylometry_output,
            embeddings_dir=args.embeddings_dir,
            output_dir=args.output_dir,
            split_manifest_path=args.split_manifest,
            semantic_min_cluster=args.semantic_min_cluster_size,
            stylometric_min_cluster=args.stylometric_min_cluster_size,
            jaccard_threshold=args.jaccard_threshold,
            min_register_size=args.min_register_size,
            min_train_per_register=args.min_train_per_register,
            min_validation_per_register=args.min_validation_per_register,
            min_test_per_register=args.min_test_per_register,
            skip_viz=args.skip_viz,
            skip_pca=args.skip_pca,
            styl_umap_dims_override=args.styl_umap_dims,
        )

        # Generate register report if paragraph texts provided
        if args.paragraph_texts and args.paragraph_texts.exists():
            from holler_ml.clustering.labeler import generate_report

            with open(args.paragraph_texts, encoding="utf-8") as f:
                para_texts = json.load(f)
            # Handle both {id: text} and [{id, text}] formats
            if isinstance(para_texts, list):
                para_texts = {p["id"]: p["text"] for p in para_texts}
            generate_report(
                results["register_map"],
                para_texts,
                Path(args.output_dir) / "register_report.txt",
            )

        n_regs = len(results.get("register_map", {}).get("registers", []))
        n_clusters_sem = results["pipeline_params"]["n_semantic_clusters"]
        n_clusters_styl = results["pipeline_params"]["n_stylometric_clusters"]
        print(
            f"\nDone. {n_clusters_sem} semantic clusters, "
            f"{n_clusters_styl} stylometric clusters, "
            f"{n_regs} registers discovered.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
