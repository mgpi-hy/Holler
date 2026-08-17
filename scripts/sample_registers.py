#!/usr/bin/env python3
"""Sample paragraphs for each register using stratified centroid-weighted selection.

Sampling strategy (in priority order):
1. Cluster centrality: prefer paragraphs closest to KMeans centroid (cleaner LoRA signal)
2. Author balance: proportional with 5% floor per author present in register
3. Semantic spread: cap any single semantic cluster at 15% of sample
4. Length filter: drop <30 words and >250 words

Outputs registers_v2.json in RegisterDiscoveryMap format for holler-synth.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent

# Register targets
REGISTER_TARGETS = {
    "spare": 800,
    "complex": 800,
    "exclamatory": 800,  # only 901 available, will get ~800 after filtering
    "dialogue": 788,  # all available
    "rhythmic": 800,
}

# KMeans cluster -> register name mapping (from K=6 analysis)
CLUSTER_TO_REGISTER = {
    0: "spare",
    1: "complex",
    2: "exclamatory",
    3: "outlier",
    4: "dialogue",
    5: "rhythmic",
}

# LoRA configs per register
LORA_CONFIGS = {
    "spare": {"base_model": "Qwen/Qwen3.5-27B", "rank": 32, "alpha": 64, "epochs": 3, "lr": 0.0002},
    "complex": {
        "base_model": "Qwen/Qwen3.5-27B",
        "rank": 32,
        "alpha": 64,
        "epochs": 3,
        "lr": 0.0001,
    },
    "exclamatory": {
        "base_model": "Qwen/Qwen3.5-27B",
        "rank": 32,
        "alpha": 64,
        "epochs": 3,
        "lr": 0.0002,
    },
    "dialogue": {
        "base_model": "Qwen/Qwen3.5-27B",
        "rank": 32,
        "alpha": 64,
        "epochs": 3,
        "lr": 0.0002,
    },
    "rhythmic": {
        "base_model": "Qwen/Qwen3.5-27B",
        "rank": 32,
        "alpha": 64,
        "epochs": 3,
        "lr": 0.00015,
    },
}


def load_data():
    with open(PROJECT_DIR / "stylometry_v2_output.json", encoding="utf-8") as f:
        styl_data = json.load(f)
    with open(PROJECT_DIR / "corpus_v2_export.json", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(PROJECT_DIR / "clustering_v2_output/cluster_assignments.json", encoding="utf-8") as f:
        sem_assignments = json.load(f)
    return styl_data, corpus, sem_assignments


def build_kmeans(styl_data, corpus):
    """Rebuild the K=6 KMeans from the analysis."""
    feats = np.array([s["features"] for s in styl_data])
    ids = [s["id"] for s in styl_data]
    texts = {p["id"]: p["text"] for p in corpus}

    style_idx = [1, 3, 5, 7, 13, 14, 15, 16, 18, 22, 24, 25]
    dialogue_idx = [0, 20, 21]
    quote_density = np.array([texts[pid].count('"') / max(len(texts[pid]), 1) for pid in ids])
    selected = np.column_stack([feats[:, style_idx + dialogue_idx], quote_density.reshape(-1, 1)])

    scaler = StandardScaler()
    scaled = scaler.fit_transform(selected)
    km = KMeans(n_clusters=6, random_state=42, n_init=20)
    labels = km.fit_predict(scaled)

    return ids, texts, labels, scaled, km


def get_author(pid):
    return "_".join(pid.split("_")[:-2])


def sample_register(register_name, target_n, para_ids, texts, scaled, km, cluster_idx, sem_map):
    """Sample paragraphs for one register using all four strategies."""

    centroids = km.cluster_centers_
    centroid = centroids[cluster_idx]

    # Length filter: dialogue and exclamatory naturally have short paragraphs
    min_words = 15 if register_name in ("dialogue", "exclamatory") else 30
    max_words = 250

    # Get paragraph data
    candidates = []
    for pid in para_ids:
        text = texts.get(pid, "")
        word_count = len(text.split())
        if word_count < min_words or word_count > max_words:
            continue
        candidates.append(pid)

    print(f"  After length filter: {len(candidates)} (dropped {len(para_ids) - len(candidates)})")

    if len(candidates) <= target_n:
        print(f"  Using all {len(candidates)} candidates (fewer than target {target_n})")
        return candidates

    # Compute distance to centroid for each candidate.
    id_to_global_idx = {}
    for i, s in enumerate(
        [
            d["id"]
            for d in json.load(open(PROJECT_DIR / "stylometry_v2_output.json", encoding="utf-8"))
        ]
    ):
        id_to_global_idx[s] = i

    distances = {}
    for pid in candidates:
        gi = id_to_global_idx.get(pid)
        if gi is not None:
            distances[pid] = np.linalg.norm(scaled[gi] - centroid)

    # Sort by centrality (closest first)
    candidates_sorted = sorted(candidates, key=lambda pid: distances.get(pid, 999))

    # Author distribution in this register
    author_counts = Counter(get_author(pid) for pid in candidates)
    total = len(candidates)
    authors_present = list(author_counts.keys())

    # Proportional allocation with 5% floor
    floor = max(1, int(target_n * 0.05))
    author_targets = {}
    for author in authors_present:
        proportion = author_counts[author] / total
        author_targets[author] = max(floor, int(target_n * proportion))

    # Normalize to target_n
    total_alloc = sum(author_targets.values())
    if total_alloc > target_n:
        scale = target_n / total_alloc
        author_targets = {a: max(floor, int(n * scale)) for a, n in author_targets.items()}

    # Semantic cluster cap: no single semantic cluster > 15% of sample
    sem_cap = int(target_n * 0.15)

    # Now greedily select, respecting all constraints
    selected = []
    author_selected = Counter()
    sem_selected = Counter()

    for pid in candidates_sorted:
        if len(selected) >= target_n:
            break

        author = get_author(pid)
        sem = sem_map.get(pid, "?")

        # Check author cap
        if author_selected[author] >= author_targets.get(author, floor) * 1.2:
            continue

        # Check semantic cap
        if sem_selected[sem] >= sem_cap:
            continue

        selected.append(pid)
        author_selected[author] += 1
        sem_selected[sem] += 1

    # If we didn't reach target_n due to caps, do a second pass relaxing caps
    if len(selected) < target_n:
        remaining = [pid for pid in candidates_sorted if pid not in set(selected)]
        for pid in remaining:
            if len(selected) >= target_n:
                break
            selected.append(pid)

    return selected


def main():
    print("Loading data...")
    styl_data, corpus, sem_assignments = load_data()
    sem_map = {a["paragraph_id"]: a["semantic_cluster"] for a in sem_assignments}

    print("Building KMeans...")
    ids, texts, labels, scaled, km = build_kmeans(styl_data, corpus)

    # Group paragraph IDs by register
    register_ids = defaultdict(list)
    for i, pid in enumerate(ids):
        cluster = labels[i]
        reg_name = CLUSTER_TO_REGISTER.get(cluster)
        if reg_name and reg_name != "outlier":
            register_ids[reg_name].append(pid)

    # Sample each register
    registers = []
    total_sampled = 0

    for reg_name in ["spare", "complex", "exclamatory", "dialogue", "rhythmic"]:
        target = REGISTER_TARGETS[reg_name]
        cluster_idx = [k for k, v in CLUSTER_TO_REGISTER.items() if v == reg_name][0]
        all_para_ids = register_ids[reg_name]

        print(f"\n=== {reg_name} (target={target}, available={len(all_para_ids)}) ===")

        sampled = sample_register(
            reg_name, target, all_para_ids, texts, scaled, km, cluster_idx, sem_map
        )

        # Report
        authors = Counter(get_author(pid) for pid in sampled)
        sems = Counter(sem_map.get(pid, "?") for pid in sampled)
        print(f"  Sampled: {len(sampled)}")
        print(f"  Authors: {dict(sorted(authors.items(), key=lambda x: -x[1]))}")
        print(
            f"  Semantic clusters: {len(sems)} unique, largest={sems.most_common(1)[0][1]} ({sems.most_common(1)[0][1] / len(sampled) * 100:.0f}%)"
        )

        config = LORA_CONFIGS[reg_name]
        registers.append(
            {
                "id": f"reg-{reg_name}",
                "name": reg_name,
                "description": f"{reg_name} register, {len(sampled)} paragraphs, centroid-weighted stratified sample",
                "base_model": config["base_model"],
                "lora_rank": config["rank"],
                "lora_alpha": config["alpha"],
                "epochs": config["epochs"],
                "learning_rate": config["lr"],
                "paragraph_ids": sampled,
            }
        )
        total_sampled += len(sampled)

    # Write registers file
    output_path = PROJECT_DIR / "registers_v2.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"registers": registers}, f, indent=2)

    print("\n=== Done ===")
    print(f"Total sampled: {total_sampled}")
    print(f"Written to: {output_path}")


if __name__ == "__main__":
    main()
