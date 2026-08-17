#!/usr/bin/env python3
"""Phase-2 Opus selection over the existing LoRA candidate JSONs.

Reads `training_data_v3/lora_run_bebop4/<id>.json` (each contains the original
plus 3 LoRA candidates at temps 0.5/0.7/0.9) and asks Opus 4.7 to pick the
strongest of {original, A, B, C}. Assembles the picks into a polished story
parallel to bebop-4.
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

HOLLER_ROOT = Path(__file__).resolve().parent.parent
LORA_DIR = HOLLER_ROOT / "training_data_v3" / "lora_run_bebop4"
BEBOP4 = HOLLER_ROOT / "runs" / "bebop-4"
OPUS_MODEL = "claude-opus-4-7"


def build_prompt(original: str, candidates: list[dict[str, Any]]) -> str:
    cand_lines = []
    labels = ["A", "B", "C", "D", "E"]
    for i, c in enumerate(candidates):
        cand_lines.append(f"--- Candidate {labels[i]} (LoRA temp {c['temp']}) ---")
        cand_lines.append(c["text"])
        cand_lines.append("")
    cand_block = "\n".join(cand_lines)
    return f"""You are selecting the strongest version of one paragraph of a literary fiction manuscript.

All candidates preserve the same plot and dialogue. They differ only in prose style — sentence rhythm, syntactic density, lexical choice. Judge purely on craft: rhythm, density, freshness of phrasing, sentence-level music, lack of cliché.

There is no inherent advantage to the original. Pick the one with the best prose.

--- Original ---
{original}

{cand_block}

Respond with one character only: O for Original, or A / B / C for the LoRA candidates. Nothing else."""


async def call_opus(prompt: str, timeout_s: int = 180) -> str:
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


def parse_pick(reply: str) -> str:
    """Return one of: O, A, B, C. Default to O if unparseable."""
    reply = reply.strip().upper()
    # Look for first standalone O/A/B/C
    m = re.search(r"\b([OABC])\b", reply)
    if m:
        return m.group(1)
    if reply and reply[0] in "OABC":
        return reply[0]
    return "O"


async def process_one(lora_path: Path, semaphore: asyncio.Semaphore) -> dict[str, Any]:
    async with semaphore:
        data = json.loads(lora_path.read_text())
        pid = data["paragraph_id"]
        original = data["original_text"]
        candidates = [c for c in data["candidates"] if c.get("text") and not c.get("error")]
        if not candidates:
            return {"id": pid, "pick": "O", "text": original, "rationale": "no valid candidates"}
        prompt = build_prompt(original, candidates)
        t0 = time.time()
        try:
            reply = await call_opus(prompt)
        except Exception as e:
            print(f"[err] {pid[:8]}: {e}", file=sys.stderr)
            return {"id": pid, "pick": "O", "text": original, "error": str(e)}
        pick = parse_pick(reply)
        dt = time.time() - t0
        labels = ["A", "B", "C"]
        if pick == "O":
            text = original
            temp = "original"
        else:
            i = labels.index(pick)
            if i < len(candidates):
                text = candidates[i]["text"]
                temp = f"lora_t={candidates[i]['temp']}"
            else:
                text = original
                pick = "O"
                temp = "original"
        print(f"[done] {pid[:8]} pick={pick} ({temp}) ({dt:.1f}s)", file=sys.stderr)
        return {
            "id": pid,
            "scene_id": data.get("scene_id"),
            "register": data.get("register"),
            "pick": pick,
            "selected": temp,
            "original_text": original,
            "text": text,
            "candidates": [{"temp": c["temp"], "text": c["text"]} for c in candidates],
            "raw_reply": reply,
        }


async def run(args) -> None:
    out_dir = HOLLER_ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paragraphs").mkdir(exist_ok=True)

    candidate_files = sorted(LORA_DIR.glob("*.json"))
    selected_files = candidate_files[: args.limit] if args.limit else candidate_files
    originals_by_id = {}
    for candidate_path in candidate_files:
        candidate = json.loads(candidate_path.read_text())
        originals_by_id[candidate["paragraph_id"]] = candidate["original_text"]
    print(f"[run] {len(selected_files)} paragraphs", file=sys.stderr)

    sem = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(*(process_one(path, sem) for path in selected_files))

    for r in results:
        (out_dir / "paragraphs" / f"{r['id']}.json").write_text(json.dumps(r, indent=2))

    # Order via paragraph_index.ron from bebop-4
    idx = (BEBOP4 / "paragraph_index.ron").read_text()
    ordered_ids = re.findall(r'ParagraphId\("([^"]+)"\)', idx)
    by_id = {r["id"]: r for r in results}
    assembled_texts = []
    original_fallbacks = 0
    missing_ids = []
    for pid in ordered_ids:
        if pid in by_id:
            assembled_texts.append(by_id[pid]["text"])
        elif pid in originals_by_id:
            assembled_texts.append(originals_by_id[pid])
            original_fallbacks += 1
        else:
            missing_ids.append(pid)
    if missing_ids:
        raise RuntimeError(
            "cannot assemble story; missing selected or original text for: "
            + ", ".join(missing_ids)
        )
    story_text = "\n\n".join(assembled_texts) + ("\n" if assembled_texts else "")
    (out_dir / "story.txt").write_text(story_text)

    pick_counts = collections.Counter(r["pick"] for r in results)
    selected_counts = collections.Counter(r.get("selected", "?") for r in results)
    summary = {
        "total": len(results),
        "assembled_total": len(assembled_texts),
        "original_fallbacks": original_fallbacks,
        "pick_distribution": dict(pick_counts),
        "selected_distribution": dict(selected_counts),
        "model": OPUS_MODEL,
    }
    (out_dir / "selection_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="runs/bebop-4-lora")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
