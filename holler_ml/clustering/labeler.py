"""Automated register labeling from dual-axis clustering results."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from holler_ml.schema import HOLLER_ML_SCHEMA_VERSION

# ---------------------------------------------------------------------------
# Feature -> adjective mapping
# ---------------------------------------------------------------------------

# Maps feature_name -> {"high": adjective_or_None, "low": adjective_or_None}
# "high" fires when z > 1.0; "low" fires when z < -1.0.
FEATURE_ADJECTIVES: dict[str, dict[str, str | None]] = {
    "sentence_length_mean": {"high": "extended", "low": "clipped"},
    "sentence_length_variance": {"high": "varied", "low": "uniform"},
    "subordination_ratio": {"high": "subordinate", "low": "paratactic"},
    "mean_dependency_distance": {"high": "embedded", "low": "linear"},
    "clause_count_per_sentence": {"high": "complex", "low": "simple"},
    "commas_per_sentence": {"high": "dense", "low": "spare"},
    "semicolons_per_sentence": {"high": "periodic", "low": None},
    "colons_per_sentence": {"high": "cataloguing", "low": None},
    "dashes_per_sentence": {"high": "parenthetical", "low": None},
    "question_marks_per_sentence": {"high": "interrogative", "low": None},
    "exclamation_marks_per_sentence": {"high": "exclamatory", "low": None},
    "mean_syllables_per_word": {"high": "polysyllabic", "low": "monosyllabic"},
    "sentence_rhythm_variance": {"high": "rhythmic", "low": "metronomic"},
    "ttr": {"high": "lexically-rich", "low": "repetitive"},
    "mtld": {"high": "lexically-sustained", "low": None},
    "hapax_ratio": {"high": "rare-worded", "low": None},
    "lexical_density": {"high": "content-heavy", "low": "functional"},
    "readability_flesch_kincaid": {"high": "academic", "low": "accessible"},
    "pos_noun_ratio": {"high": "nominal", "low": None},
    "pos_verb_ratio": {"high": "active", "low": "static"},
    "pos_adj_ratio": {"high": "descriptive", "low": "bare"},
    "pos_adv_ratio": {"high": "modified", "low": None},
    "parentheses_per_sentence": {"high": "digressive", "low": None},
    "sentence_count": {"high": "fragmented", "low": "sustained"},
    "sentence_length_min": {"high": None, "low": None},
    "sentence_length_max": {"high": None, "low": None},
    "sentence_length_median": {"high": None, "low": None},
    "yulesK": {"high": None, "low": None},
    "mattr": {"high": None, "low": None},
    "hdd": {"high": None, "low": None},
    "max_parse_tree_depth": {"high": "deeply-nested", "low": "flat"},
    "readability_coleman_liau": {"high": None, "low": None},
}

# ---------------------------------------------------------------------------
# Production base model
# ---------------------------------------------------------------------------

# All registers fine-tune against this base. Complexity-based routing to
# 2B/4B/9B was dropped because Together AI serverless LoRA is limited to
# models <=8B, and 27B produced qualitatively better prose on the literary
# corpus. Production runs on dedicated 2xH100 endpoints.
PRODUCTION_BASE_MODEL: str = "Qwen/Qwen3.5-27B"


# ---------------------------------------------------------------------------
# Core labeling helpers
# ---------------------------------------------------------------------------


def _z_scores(
    centroid: np.ndarray,
    global_mean: np.ndarray,
    global_std: np.ndarray,
) -> np.ndarray:
    """Compute z-scores, treating zero-std dimensions as z=0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(global_std == 0.0, 0.0, (centroid - global_mean) / global_std)
    return z


def name_register(
    centroid: np.ndarray,
    feature_names: list[str],
    global_mean: np.ndarray,
    global_std: np.ndarray,
) -> str:
    """Derive a descriptive name for a register centroid.

    Algorithm:
    1. Compute z-scores for all features.
    2. For each feature with |z| > 1.0, look up the direction adjective.
    3. Sort qualifying features by |z| descending.
    4. Take top 2 adjective tokens and join with hyphen.
    5. Fall back to "neutral" if nothing qualifies.
    """
    z = _z_scores(centroid, global_mean, global_std)

    qualifying: list[tuple[float, str]] = []  # (abs_z, adjective)
    for i, feat in enumerate(feature_names):
        zi = float(z[i])
        if abs(zi) <= 1.0:
            continue
        direction = "high" if zi > 0.0 else "low"
        adjectives = FEATURE_ADJECTIVES.get(feat, {})
        adj = adjectives.get(direction)
        if adj is None:
            continue
        qualifying.append((abs(zi), adj))

    qualifying.sort(key=lambda t: t[0], reverse=True)
    tokens = [adj for _, adj in qualifying[:2]]

    if not tokens:
        return "neutral"
    return "-".join(tokens)


def assign_base_model(*_args, **_kwargs) -> str:
    """Return the production base model for every register.

    Always returns PRODUCTION_BASE_MODEL. Accepts any args for call-site
    compatibility with earlier complexity-routing code paths.
    """
    return PRODUCTION_BASE_MODEL


def default_lora_params(*_args, **_kwargs) -> dict:
    """Default LoRA hyperparameters for the production 27B base.

    rank=32, alpha=64, epochs=3, lr=2e-4. Matches registers_v2.json on disk.
    """
    return {
        "lora_rank": 32,
        "lora_alpha": 64,
        "epochs": 3,
        "learning_rate": 2e-4,
    }


def _build_description(
    centroid: np.ndarray,
    feature_names: list[str],
    global_mean: np.ndarray,
    global_std: np.ndarray,
    top_n: int = 3,
) -> str:
    """Build a human-readable description listing the top distinguishing features."""
    z = _z_scores(centroid, global_mean, global_std)

    qualifying: list[tuple[float, str, str]] = []  # (abs_z, feat, direction_label)
    for i, feat in enumerate(feature_names):
        zi = float(z[i])
        if abs(zi) <= 1.0:
            continue
        direction = "High" if zi > 0.0 else "Low"
        qualifying.append((abs(zi), feat, direction))

    qualifying.sort(key=lambda t: t[0], reverse=True)
    parts = [f"{direction} {feat}" for _, feat, direction in qualifying[:top_n]]
    return ", ".join(parts) if parts else "No strongly distinguishing features"


# ---------------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------------


def generate_registers(
    cross_reference: dict,
    stylometric_features: np.ndarray,
    feature_names: list[str],
    ids: list[str],
) -> tuple[dict, list[tuple[str, list[str]]]]:
    """Derive named register configs from cross-reference clustering results.

    Args:
        cross_reference:       Output of engine.cross_reference() — contains
                               "register_candidates" each with "paragraph_ids".
        stylometric_features:  Feature matrix [N, D], rows ordered by ids.
        feature_names:         D-length list of feature names.
        ids:                   Paragraph IDs in the same order as
                               stylometric_features rows.

    Returns:
        (register_map, backfill_pairs) where:
          register_map  -- JSON-serializable dict matching Rust RegisterDiscoveryMap
          backfill_pairs -- list of (register_id, paragraph_ids) for updating
                           cluster_assignments downstream
    """
    candidates = cross_reference.get("register_candidates", [])

    # Build a fast id -> row-index lookup
    id_to_idx: dict[str, int] = {id_: i for i, id_ in enumerate(ids)}

    # Global stats across all paragraphs
    global_mean: np.ndarray = stylometric_features.mean(axis=0)
    global_std: np.ndarray = stylometric_features.std(axis=0)

    # First pass: compute every centroid
    centroids: list[np.ndarray] = []
    for candidate in candidates:
        para_ids = candidate["paragraph_ids"]
        indices = [id_to_idx[pid] for pid in para_ids if pid in id_to_idx]
        if indices:
            centroid = stylometric_features[indices].mean(axis=0)
        else:
            centroid = global_mean.copy()
        centroids.append(centroid)

    # Second pass: name, size, build records
    used_names: dict[str, int] = {}  # name -> count so far
    registers: list[dict] = []
    backfill_pairs: list[tuple[str, list[str]]] = []

    for candidate, centroid in zip(candidates, centroids):
        raw_name = name_register(centroid, feature_names, global_mean, global_std)

        # Collision resolution
        if raw_name in used_names:
            used_names[raw_name] += 1
            display_name = f"{raw_name}-{used_names[raw_name]}"
        else:
            used_names[raw_name] = 1
            display_name = raw_name

        reg_id = f"reg-{display_name}"
        base_model = assign_base_model()
        lora = default_lora_params()
        description = _build_description(centroid, feature_names, global_mean, global_std)

        para_ids: list[str] = candidate["paragraph_ids"]

        registers.append(
            {
                "id": reg_id,
                "name": display_name,
                "description": description,
                "base_model": base_model,
                "lora_rank": lora["lora_rank"],
                "lora_alpha": lora["lora_alpha"],
                "epochs": lora["epochs"],
                "learning_rate": lora["learning_rate"],
                "paragraph_ids": para_ids,
            }
        )
        backfill_pairs.append((reg_id, para_ids))

    register_map = {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "registers": registers,
    }
    return register_map, backfill_pairs


# ---------------------------------------------------------------------------
# Profile export (for HOLLER stylometric revision)
# ---------------------------------------------------------------------------


def export_register_profiles(
    register_map: dict,
    stylometric_features: np.ndarray,
    feature_names: list[str],
    ids: list[str],
    sigma_multiplier: float = 1.0,
    output_path: str | Path = "register_profiles.ron",
    json_output_path: str | Path | None = None,
) -> Path:
    """Export stylometric target profiles for HOLLER's revision pipeline.

    For each register, computes mean +/- sigma_multiplier * std per feature
    across the register's paragraphs. Writes a RON file matching Rust's
    RegisterProfiles { profiles: HashMap<String, RegisterProfile> }.

    Args:
        register_map:         Output of generate_registers()[0].
        stylometric_features: Feature matrix [N, D].
        feature_names:        D-length list of feature names.
        ids:                  Paragraph IDs matching feature matrix rows.
        sigma_multiplier:     Width of target range (default 1.0 = mean +/- 1 std).
        output_path:          Where to write the RON file.
    """
    if stylometric_features.ndim != 2:
        raise ValueError("stylometric_features must be a two-dimensional matrix")
    if stylometric_features.shape[0] != len(ids):
        raise ValueError("stylometric feature rows must match ids")
    if stylometric_features.shape[1] != len(feature_names):
        raise ValueError("stylometric feature columns must match feature_names")
    if len(feature_names) != len(set(feature_names)):
        raise ValueError("feature_names must be unique")
    if not math.isfinite(sigma_multiplier) or sigma_multiplier < 0.0:
        raise ValueError("sigma_multiplier must be a finite non-negative number")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    id_to_idx: dict[str, int] = {id_: i for i, id_ in enumerate(ids)}

    lines: list[str] = [
        "RegisterProfiles(",
        "    profiles: {",
    ]
    json_profiles: dict[str, dict] = {}

    for reg in register_map.get("registers", []):
        name = reg["name"]
        para_ids = reg["paragraph_ids"]
        indices = [id_to_idx[pid] for pid in para_ids if pid in id_to_idx]

        if not indices:
            continue

        subset = stylometric_features[indices]
        means = subset.mean(axis=0)
        stds = subset.std(axis=0)

        ron_name = json.dumps(name, ensure_ascii=False)
        json_targets: dict[str, dict[str, float]] = {}
        lines.append(f"        {ron_name}: RegisterProfile(")
        lines.append(f"            name: {ron_name},")
        lines.append("            targets: {")

        for feat_idx, feat_name in enumerate(feature_names):
            mean = float(means[feat_idx])
            std = float(stds[feat_idx])
            if not math.isfinite(mean) or not math.isfinite(std):
                raise ValueError(
                    f"register {name!r} feature {feat_name!r} contains a non-finite value"
                )
            lo = mean - sigma_multiplier * std
            hi = mean + sigma_multiplier * std
            # Clamp: some features (ratios) shouldn't go negative
            lo = max(lo, 0.0)
            ron_feature = json.dumps(feat_name, ensure_ascii=False)
            lines.append(
                f"                {ron_feature}: FeatureTarget(min: {lo:.6}, max: {hi:.6}),"
            )
            # Match the six-decimal runtime RON exactly so training and
            # runtime never score against subtly different profile bounds.
            json_targets[feat_name] = {"min": round(lo, 6), "max": round(hi, 6)}

        lines.append("            },")
        lines.append("        ),")
        json_profiles[name] = {"name": name, "targets": json_targets}

    lines.append("    },")
    lines.append(")")
    lines.append("")

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    print(f"Wrote {output_path}", file=sys.stderr)
    if json_output_path is not None:
        json_path = Path(json_output_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "schema_version": HOLLER_ML_SCHEMA_VERSION,
                    "artifact": "hoot.register-profiles",
                    "profiles": json_profiles,
                },
                fh,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            fh.write("\n")
        print(f"Wrote {json_path}", file=sys.stderr)
    return output_path


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def generate_report(
    register_map: dict,
    paragraph_texts: dict[str, str],
    output_path: str | Path,
) -> None:
    """Write a human-readable text report of discovered registers.

    Args:
        register_map:     Output of generate_registers()[0].
        paragraph_texts:  Mapping of paragraph_id -> full text.
        output_path:      File path to write the report to.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "HOLLER Register Discovery Report",
        "=================================",
        "",
    ]

    for reg in register_map.get("registers", []):
        lines.append(f"Register: {reg['name']}")
        lines.append(f"  Model: {reg['base_model']}")
        lines.append(
            f"  LoRA: rank={reg['lora_rank']}, alpha={reg['lora_alpha']}, "
            f"epochs={reg['epochs']}, lr={reg['learning_rate']}"
        )
        lines.append(f"  Paragraphs: {len(reg['paragraph_ids'])}")
        lines.append("")

        if reg.get("description"):
            lines.append("  Distinguishing Features:")
            for part in reg["description"].split(", "):
                lines.append(f"    {part}")
            lines.append("")

        # Sample paragraphs: first 5 by sorted ID
        sample_ids = sorted(reg["paragraph_ids"])[:5]
        if sample_ids:
            lines.append("  Sample Paragraphs:")
            for idx, pid in enumerate(sample_ids, start=1):
                text = paragraph_texts.get(pid, "")
                snippet = text[:200] + ("..." if len(text) > 200 else "")
                lines.append(f'    [{idx}] "{snippet}"')
            lines.append("")

        lines.append("---")
        lines.append("")

    report_text = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(report_text)

    print(f"Wrote report to {output_path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Label discovered registers from clustering output."
    )
    parser.add_argument("cross_reference", help="Path to cross_reference.json")
    parser.add_argument("stylometry", help="Path to stylometry JSON")
    parser.add_argument("embeddings_dir", help="Dir with ids.json (to get ordered IDs)")
    parser.add_argument("output_dir", help="Directory to write outputs")
    parser.add_argument(
        "--paragraph-texts",
        default=None,
        help="Optional JSON file mapping id -> text for report samples",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.cross_reference, "r", encoding="utf-8") as fh:
        xref = json.load(fh)

    with open(args.stylometry, "r", encoding="utf-8") as fh:
        styl_records: list[dict] = json.load(fh)

    styl_by_id: dict[str, list[float]] = {r["id"]: r["features"] for r in styl_records}
    feat_names: list[str] = styl_records[0]["feature_names"] if styl_records else []

    with open(Path(args.embeddings_dir) / "ids.json", "r", encoding="utf-8") as fh:
        ordered_ids: list[str] = json.load(fh)

    # Align stylometry rows to the ordering from the embedder
    styl_matrix = np.array(
        [styl_by_id[id_] for id_ in ordered_ids if id_ in styl_by_id],
        dtype=np.float32,
    )
    aligned_ids = [id_ for id_ in ordered_ids if id_ in styl_by_id]

    register_map, backfill_pairs = generate_registers(xref, styl_matrix, feat_names, aligned_ids)

    # Write register_map.json
    reg_map_path = output_dir / "register_map.json"
    with open(reg_map_path, "w", encoding="utf-8") as fh:
        json.dump(register_map, fh, indent=2)
    print(f"Wrote {reg_map_path}", file=sys.stderr)

    # Write backfill_pairs.json for downstream cluster_assignments update
    backfill_path = output_dir / "register_backfill.json"
    with open(backfill_path, "w", encoding="utf-8") as fh:
        json.dump(
            [{"register_id": rid, "paragraph_ids": pids} for rid, pids in backfill_pairs],
            fh,
            indent=2,
        )
    print(f"Wrote {backfill_path}", file=sys.stderr)

    # Export stylometric profiles for HOLLER revision pipeline
    export_register_profiles(
        register_map,
        styl_matrix,
        feat_names,
        aligned_ids,
        sigma_multiplier=1.0,
        output_path=output_dir / "register_profiles.ron",
    )

    # Optional report
    para_texts: dict[str, str] = {}
    if args.paragraph_texts:
        with open(args.paragraph_texts, "r", encoding="utf-8") as fh:
            para_texts = json.load(fh)

    generate_report(register_map, para_texts, output_dir / "register_report.txt")
