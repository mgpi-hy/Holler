#!/usr/bin/env python3
"""Retrieval-conditioned per-paragraph stylometric rewrite.

For each draft paragraph in a HOLLER run:
  1. Embed with the same model that built the corpus clusters (MiniLM-L6-v2).
  2. Find K=10 nearest corpus paragraphs.
  3. Take the modal `register_label` among them as the assignment.
  4. Pull register's distinguishing features + 3 in-register exemplars.
  5. Call Opus 4.7 to rewrite to that target.
  6. Re-embed and record distance shift toward the target register's centroid.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HOLLER_ROOT = Path(__file__).resolve().parent.parent
if str(HOLLER_ROOT) not in sys.path:
    sys.path.insert(0, str(HOLLER_ROOT))
EMB_PATH = HOLLER_ROOT / "embedding_v2_output" / "embeddings.npy"
IDS_PATH = HOLLER_ROOT / "embedding_v2_output" / "ids.json"
EMBED_MANIFEST_PATH = HOLLER_ROOT / "embedding_v2_output" / "manifest.json"
CLUSTERS_PATH = HOLLER_ROOT / "clustering_v2_output_sweep" / "cluster_assignments.json"
REPORT_PATH = HOLLER_ROOT / "clustering_v2_output_sweep" / "register_report.txt"
CORPUS_PATH = HOLLER_ROOT / "corpus_v2_export.json"

OPUS_MODEL = "claude-opus-4-7"


def verify_embedding_artifacts() -> dict[str, Any]:
    """Refuse legacy/stale corpus embeddings without pinned provenance."""
    from holler_ml.embedding.model_store import load_lock, sha256_file

    lock = load_lock()
    if not EMBED_MANIFEST_PATH.is_file():
        raise RuntimeError(
            f"missing {EMBED_MANIFEST_PATH}; regenerate corpus embeddings with "
            "`python -m holler_ml.embedding` before stylometric derivation"
        )
    manifest = json.loads(EMBED_MANIFEST_PATH.read_text(encoding="utf-8"))
    model = manifest.get("model", {})
    if model.get("id") != lock.model_id or model.get("revision") != lock.revision:
        raise RuntimeError("corpus embedding model does not match models/embedding/manifest.toml")
    if manifest.get("embedding", {}).get("dimension") != lock.dimension:
        raise RuntimeError("corpus embedding dimension does not match the locked model")
    for name, path in (("embeddings.npy", EMB_PATH), ("ids.json", IDS_PATH)):
        expected = manifest.get("outputs", {}).get(name, {}).get("sha256")
        if not isinstance(expected, str) or not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"corpus embedding artifact failed manifest verification: {path}")
    return manifest


def parse_ron_paragraph(path: Path) -> dict[str, Any]:
    """Tiny RON reader — only what we need from ParagraphRecord."""
    text = path.read_text()
    pid = re.search(r'ParagraphId\("([^"]+)"\)', text).group(1)
    scene = re.search(r'SceneId\("([^"]+)"\)', text).group(1)
    register = re.search(r'register:\s*"([^"]+)"', text).group(1)
    body = re.search(r'text:\s*"((?:[^"\\]|\\.)*)"', text, flags=re.DOTALL).group(1)
    body = body.encode().decode("unicode_escape")
    return {"id": pid, "scene_id": scene, "outliner_register": register, "text": body}


def parse_register_report(path: Path) -> dict[str, dict[str, Any]]:
    """register name -> {features: [str], samples: [str]}."""
    out: dict[str, dict[str, Any]] = {}
    text = path.read_text()
    blocks = re.split(r"\n(?=Register: )", text)
    for block in blocks:
        m = re.match(r"Register:\s*(\S+)", block)
        if not m:
            continue
        name = m.group(1)
        feats = []
        feat_block = re.search(r"Distinguishing Features:\n((?:    .+\n)+)", block)
        if feat_block:
            for line in feat_block.group(1).splitlines():
                line = line.strip()
                if line and line != "No strongly distinguishing features":
                    feats.append(line)
        samples = []
        sample_block = re.findall(r'\[\d+\]\s*"((?:[^"\\]|\\.)*)"', block)
        for s in sample_block[:5]:
            samples.append(s)
        out[name] = {"features": feats, "samples": samples}
    return out


class RetrievalIndex:
    def __init__(self) -> None:
        verify_embedding_artifacts()
        print(f"[index] loading embeddings from {EMB_PATH}", file=sys.stderr)
        self.embeddings = np.load(EMB_PATH)  # (24802, 384) float32
        self.embeddings_norm = self.embeddings / (
            np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-12
        )
        with open(IDS_PATH) as f:
            self.ids: list[str] = json.load(f)
        self.id_to_row = {pid: i for i, pid in enumerate(self.ids)}

        print("[index] loading cluster assignments", file=sys.stderr)
        with open(CLUSTERS_PATH) as f:
            assignments = json.load(f)
        self.id_to_register: dict[str, str] = {}
        self.register_to_rows: dict[str, list[int]] = collections.defaultdict(list)
        for entry in assignments:
            pid = entry["paragraph_id"]
            reg = entry.get("register_label")
            if not reg:
                continue
            if reg.startswith("reg-"):
                reg = reg[4:]  # match register_report names
            self.id_to_register[pid] = reg
            row = self.id_to_row.get(pid)
            if row is not None:
                self.register_to_rows[reg].append(row)

        print("[index] loading corpus text", file=sys.stderr)
        with open(CORPUS_PATH) as f:
            corpus = json.load(f)
        self.id_to_text: dict[str, str] = {e["id"]: e["text"] for e in corpus}

        print("[index] parsing register report", file=sys.stderr)
        self.register_meta = parse_register_report(REPORT_PATH)
        self.marked_registers: set[str] = {
            name for name, m in self.register_meta.items() if m["features"]
        }
        self.marked_rows: set[int] = set()
        for reg in self.marked_registers:
            self.marked_rows.update(self.register_to_rows.get(reg, []))

        print("[index] computing register centroids", file=sys.stderr)
        self.register_centroid: dict[str, np.ndarray] = {}
        for reg, rows in self.register_to_rows.items():
            if not rows:
                continue
            mean = self.embeddings_norm[rows].mean(axis=0)
            self.register_centroid[reg] = mean / (np.linalg.norm(mean) + 1e-12)

        print(
            f"[index] ready: {len(self.ids)} paragraphs, "
            f"{len(self.register_to_rows)} registers, "
            f"{len(self.register_meta)} have metadata, "
            f"{len(self.marked_registers)} marked ({len(self.marked_rows)} corpus rows)",
            file=sys.stderr,
        )

    def knn(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        sims = self.embeddings_norm @ q
        top = np.argpartition(-sims, k)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]

    def assign_register(
        self, query_vec: np.ndarray, k: int = 10, marked_only: bool = False
    ) -> tuple[str, list[tuple[str, float]]]:
        neighbors = self.knn(query_vec, k)
        if marked_only:
            # Expand search until we have enough marked-register votes
            for try_k in [k, k * 3, k * 10, len(self.ids)]:
                wider = self.knn(query_vec, try_k) if try_k != k else neighbors
                votes = collections.Counter(
                    self.id_to_register[pid]
                    for pid, _ in wider
                    if pid in self.id_to_register
                    and self.id_to_register[pid] in self.marked_registers
                )
                if votes:
                    modal = votes.most_common(1)[0][0]
                    return modal, neighbors  # report nearest-K for context
            modal = next(iter(self.marked_registers))
        else:
            votes = collections.Counter(
                self.id_to_register[pid] for pid, _ in neighbors if pid in self.id_to_register
            )
            if not votes:
                modal = max(self.register_to_rows, key=lambda r: len(self.register_to_rows[r]))
            else:
                modal = votes.most_common(1)[0][0]
        return modal, neighbors

    def exemplars_for(
        self, register: str, neighbors: list[tuple[str, float]], n: int = 3, max_chars: int = 600
    ) -> list[str]:
        """Prefer exemplars from the K-NN set that voted for this register; pad from register pool."""
        chosen_ids: list[str] = []
        for pid, _ in neighbors:
            if self.id_to_register.get(pid) == register and pid not in chosen_ids:
                chosen_ids.append(pid)
                if len(chosen_ids) >= n:
                    break
        if len(chosen_ids) < n:
            for row in self.register_to_rows.get(register, []):
                pid = self.ids[row]
                if pid not in chosen_ids:
                    chosen_ids.append(pid)
                if len(chosen_ids) >= n:
                    break
        out = []
        for pid in chosen_ids:
            t = self.id_to_text.get(pid, "")
            if len(t) > max_chars:
                t = t[:max_chars].rsplit(" ", 1)[0] + " […]"
            out.append(t)
        return out

    def centroid_sim(self, query_vec: np.ndarray, register: str) -> float:
        c = self.register_centroid.get(register)
        if c is None:
            return float("nan")
        q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        return float(q @ c)


def build_prompt(
    paragraph_text: str, register: str, features: list[str], exemplars: list[str]
) -> str:
    feat_lines = (
        "\n".join(f"  - {f}" for f in features)
        if features
        else "  - (no marked features; this is a neutral register — keep the prose unobtrusive and grammatically standard)"
    )
    exemplar_block = "\n".join(f"[{i + 1}] {e}" for i, e in enumerate(exemplars))
    return f"""You are rewriting one paragraph of a literary fiction manuscript.

The current draft:
---
{paragraph_text}
---

Target register: "{register}"

Distinguishing stylometric features of this register:
{feat_lines}

Style witnesses — real prose in this register. Match their cadence, sentence shape, syntactic complexity, and lexical density. DO NOT borrow their content, characters, or imagery:
{exemplar_block}

Hard constraints:
- Preserve every fact, dialogue line, character name, and plot event in the draft. The action that happens must remain identical.
- Match the target register's stylometric signature: sentence-length distribution, clause structure, vocabulary density, rhythm.
- Output ONE paragraph. No preamble. No explanation. No markdown fences. No quotation marks wrapping the whole paragraph. Just the rewritten prose."""


async def call_opus(prompt: str, timeout_s: int = 240) -> str:
    """Single-shot Opus 4.7 via claude CLI."""
    proc = await asyncio.create_subprocess_exec(
        "claude",
        "-p",
        prompt,
        "--model",
        OPUS_MODEL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError("claude CLI timeout")
    if proc.returncode != 0:
        raise RuntimeError(f"claude CLI exit {proc.returncode}: {stderr.decode()[:400]}")
    return stdout.decode().strip()


def embed_texts(model, texts: list[str]) -> np.ndarray:
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


async def process_one(
    para: dict[str, Any],
    index: RetrievalIndex,
    embed_model,
    knn_k: int,
    exemplar_n: int,
    marked_only: bool,
) -> dict[str, Any]:
    text = para["text"]
    before_vec = embed_texts(embed_model, [text])[0]
    target, neighbors = index.assign_register(before_vec, k=knn_k, marked_only=marked_only)
    meta = index.register_meta.get(target, {"features": [], "samples": []})
    features = meta["features"]
    exemplars = index.exemplars_for(target, neighbors, n=exemplar_n)
    if not exemplars:
        # safety: no in-register exemplars (rare); fall back to any neighbor
        exemplars = [index.id_to_text.get(pid, "")[:600] for pid, _ in neighbors[:exemplar_n]]
    prompt = build_prompt(text, target, features, exemplars)
    before_sim = index.centroid_sim(before_vec, target)
    rewrite = await call_opus(prompt)
    after_vec = embed_texts(embed_model, [rewrite])[0]
    after_sim = index.centroid_sim(after_vec, target)
    return {
        "id": para["id"],
        "scene_id": para["scene_id"],
        "outliner_register": para["outliner_register"],
        "target_register": target,
        "distinguishing_features": features,
        "exemplar_ids": [
            pid for pid, _ in neighbors[:exemplar_n] if index.id_to_register.get(pid) == target
        ][:exemplar_n],
        "knn_top10": [
            {"id": pid, "register": index.id_to_register.get(pid), "sim": s}
            for pid, s in neighbors[:10]
        ],
        "original_text": text,
        "rewrite_text": rewrite,
        "before_centroid_sim": before_sim,
        "after_centroid_sim": after_sim,
        "shift": after_sim - before_sim,
    }


async def run(args) -> None:
    in_dir = HOLLER_ROOT / args.input
    para_dir = in_dir / "paragraphs"
    out_dir = HOLLER_ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paragraphs").mkdir(exist_ok=True)

    print(f"[run] input {in_dir} -> output {out_dir}", file=sys.stderr)

    # Maintain scene order from paragraph_index.ron
    idx_path = in_dir / "paragraph_index.ron"
    ordered_ids: list[str] = []
    if idx_path.exists():
        idx_text = idx_path.read_text()
        ordered_ids = re.findall(r'ParagraphId\("([^"]+)"\)', idx_text)

    paras: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for p in sorted(para_dir.glob("*.ron")):
        rec = parse_ron_paragraph(p)
        by_id[rec["id"]] = rec
        paras.append(rec)
    if ordered_ids:
        ordered = [by_id[i] for i in ordered_ids if i in by_id]
        # append any orphaned paragraphs not in the index
        in_order = {p["id"] for p in ordered}
        for p in paras:
            if p["id"] not in in_order:
                ordered.append(p)
        paras = ordered

    if args.limit:
        paras = paras[: args.limit]

    print(f"[run] {len(paras)} paragraphs to process", file=sys.stderr)

    # Lazy import — heavy
    from holler_ml.embedding.model_store import load_lock, resolve

    embed_lock = load_lock()
    embed_path = resolve()
    print(
        f"[run] loading embedding model {embed_lock.model_id}@{embed_lock.revision} "
        f"from {embed_path}",
        file=sys.stderr,
    )
    from sentence_transformers import SentenceTransformer

    embed_model = SentenceTransformer(
        str(embed_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    dimension_getter = getattr(embed_model, "get_embedding_dimension", None)
    if not callable(dimension_getter):
        dimension_getter = embed_model.get_sentence_embedding_dimension
    dimension = dimension_getter()
    if dimension != embed_lock.dimension:
        raise RuntimeError(
            f"embedding dimension mismatch: lock={embed_lock.dimension}, model={dimension}"
        )

    index = RetrievalIndex()

    semaphore = asyncio.Semaphore(args.concurrency)

    async def guarded(p):
        async with semaphore:
            t0 = time.time()
            try:
                result = await process_one(
                    p, index, embed_model, args.knn_k, args.exemplar_n, args.marked_only
                )
                dt = time.time() - t0
                shift = result["shift"]
                print(
                    f"[done] {p['id'][:8]} -> {result['target_register']:<22} "
                    f"shift {shift:+.4f}  ({dt:.1f}s)",
                    file=sys.stderr,
                )
                return result
            except Exception as e:
                print(f"[err] {p['id'][:8]}: {e}", file=sys.stderr)
                return {"id": p["id"], "error": str(e), "original_text": p["text"]}

    results = await asyncio.gather(*(guarded(p) for p in paras))

    # Write per-paragraph JSON
    for r in results:
        if "error" in r:
            (out_dir / "paragraphs" / f"{r['id']}.error.json").write_text(json.dumps(r, indent=2))
            continue
        out_path = out_dir / "paragraphs" / f"{r['id']}.json"
        out_path.write_text(json.dumps(r, indent=2))

    # Aggregate report
    successes = [r for r in results if "error" not in r]
    failures = [r for r in results if "error" in r]
    register_counts = collections.Counter(r["target_register"] for r in successes)
    shifts = [r["shift"] for r in successes if r["shift"] is not None]
    summary = {
        "input": str(in_dir),
        "output": str(out_dir),
        "total": len(results),
        "successes": len(successes),
        "failures": len(failures),
        "register_distribution": dict(register_counts.most_common()),
        "n_distinct_registers_assigned": len(register_counts),
        "mean_shift_toward_target": float(np.mean(shifts)) if shifts else None,
        "median_shift_toward_target": float(np.median(shifts)) if shifts else None,
        "frac_paragraphs_moved_toward_target": (
            float(np.mean([s > 0 for s in shifts])) if shifts else None
        ),
        "embed_model": embed_lock.model_id,
        "embed_model_revision": embed_lock.revision,
        "embed_model_lock_sha256": embed_lock.digest,
        "opus_model": OPUS_MODEL,
        "knn_k": args.knn_k,
        "exemplar_n": args.exemplar_n,
        "marked_only": args.marked_only,
    }
    (out_dir / "stylometry_report.json").write_text(json.dumps(summary, indent=2))

    # Assemble story.txt in scene order
    if ordered_ids:
        ordered_results = [
            next((r for r in results if r.get("id") == pid), None) for pid in ordered_ids
        ]
        ordered_results = [r for r in ordered_results if r is not None]
    else:
        ordered_results = results
    story_lines: list[str] = []
    for r in ordered_results:
        if "error" in r:
            story_lines.append(f"[ERROR for {r['id']}: {r['error']}]")
            story_lines.append(r.get("original_text", ""))
        else:
            story_lines.append(r["rewrite_text"])
        story_lines.append("")
    (out_dir / "story.txt").write_text("\n".join(story_lines))

    # Side-by-side preview
    sxs_lines = []
    for r in ordered_results:
        if "error" in r:
            continue
        sxs_lines.append(
            f"\n=== {r['id'][:8]}  outliner={r['outliner_register']}  target={r['target_register']}  shift={r['shift']:+.4f} ==="
        )
        sxs_lines.append("--- ORIGINAL ---")
        sxs_lines.append(r["original_text"])
        sxs_lines.append("--- REWRITE ---")
        sxs_lines.append(r["rewrite_text"])
    (out_dir / "side_by_side.txt").write_text("\n".join(sxs_lines))

    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="runs/bebop-4", help="HOLLER run dir, relative to repo root")
    ap.add_argument(
        "--output", default="runs/bebop-5-stylo", help="output dir, relative to repo root"
    )
    ap.add_argument("--concurrency", type=int, default=4, help="max concurrent claude CLI calls")
    ap.add_argument("--knn-k", type=int, default=10)
    ap.add_argument("--exemplar-n", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument(
        "--marked-only",
        action="store_true",
        help="restrict register assignment to registers with non-empty distinguishing features",
    )
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
