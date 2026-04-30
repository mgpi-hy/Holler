"""LoRA-run on bebop-4 v2: generate N candidates per paragraph from each
paragraph's assigned register's LoRA. Save ALL candidates (not just selected).

Workflow:
  1. Load bebop-4 paragraph index + per-paragraph text from .ron files
  2. Load story_map.ron to get scene -> register mapping
  3. Load endpoints_v3.json for register -> endpoint name mapping
  4. For each paragraph: run N candidates at varied temperatures in parallel
     across endpoints
  5. Save full candidate set to training_data_v3/lora_run_bebop4/<para_id>.json

Caller is responsible for starting/stopping endpoints around this script.
"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import together
except ImportError:
    sys.exit("Run: .venv/bin/pip install together")

API_KEY = os.environ.get("TOGETHER_API_KEY")
PROJECT = Path.home() / "projects/holler"
RUN_DIR = PROJECT / "runs/bebop-4"
ENDPOINTS_PATH = PROJECT / "training_data_v3/endpoints_v3.json"
OUTPUT_DIR = PROJECT / "training_data_v3/lora_run_bebop4"

# N=3 candidates per paragraph at varied temperatures for diversity
CANDIDATE_TEMPS = [0.5, 0.7, 0.9]

SYS_TEMPLATE = (
    'You are a prose stylist specializing in the "{register}" register. '
    "Rewrite the following paragraph to match this register. "
    "Preserve all meaning, plot content, and character actions. "
    "Change only the prose style. Output ONLY the rewritten paragraph."
)

client = together.Together(api_key=API_KEY)


def load_endpoints():
    with open(ENDPOINTS_PATH) as f:
        return json.load(f)


def parse_ron_text(content):
    """Pull current version's text from a paragraph .ron file."""
    texts = re.findall(r'text:\s*"((?:[^"\\]|\\.)*)"', content)
    if not texts:
        return None
    return (
        texts[-1]
        .replace("\\'", "'")
        .replace('\\"', '"')
        .replace("\\n", "\n")
    )


def parse_ron_field(content, field_name):
    """Extract a single string field like register: "spare"."""
    m = re.search(rf'{field_name}:\s*"([^"]*)"', content)
    return m.group(1) if m else None


def parse_ron_id_field(content, field_name, type_name):
    """Extract Foo("uuid") style fields like scene_id: SceneId("...")."""
    m = re.search(rf'{field_name}:\s*{type_name}\("([^"]+)"\)', content)
    return m.group(1) if m else None


def load_paragraphs():
    """Read all paragraph .ron files; return list of dicts in story order."""
    para_dir = RUN_DIR / "paragraphs"
    paragraphs = {}
    for fp in para_dir.glob("*.ron"):
        content = fp.read_text(encoding="utf-8")
        pid = parse_ron_id_field(content, "id", "ParagraphId")
        sid = parse_ron_id_field(content, "scene_id", "SceneId")
        register = parse_ron_field(content, "register")
        text = parse_ron_text(content)
        if not (pid and sid and register and text):
            print(f"WARN: skipping malformed paragraph at {fp.name}")
            continue
        paragraphs[pid] = {
            "paragraph_id": pid,
            "scene_id": sid,
            "register": register,
            "text": text,
        }

    # Order by paragraph_index.ron
    idx_path = RUN_DIR / "paragraph_index.ron"
    idx_text = idx_path.read_text(encoding="utf-8")
    ordered_ids = re.findall(r'ParagraphId\("([^"]+)"\)', idx_text)
    ordered = []
    seen = set()
    for pid in ordered_ids:
        if pid in paragraphs and pid not in seen:
            ordered.append(paragraphs[pid])
            seen.add(pid)
    return ordered


def call_lora(endpoint_name, register, text, temperature):
    sys_prompt = SYS_TEMPLATE.format(register=register)
    resp = client.chat.completions.create(
        model=endpoint_name,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": text},
        ],
        max_tokens=1024,
        temperature=temperature,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return resp.choices[0].message.content.strip()


def gen_candidate(endpoint_name, register, original_text, temp, attempt=0):
    """Generate one candidate; retry up to 2 times on transient errors."""
    try:
        text = call_lora(endpoint_name, register, original_text, temp)
        return {"temp": temp, "text": text, "error": None}
    except Exception as e:
        msg = str(e)
        if attempt < 2 and any(x in msg.lower() for x in ("rate limit", "timeout", "503", "502")):
            time.sleep(2 ** attempt)
            return gen_candidate(endpoint_name, register, original_text, temp, attempt + 1)
        return {"temp": temp, "text": None, "error": msg}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    endpoints = load_endpoints()
    print(f"Loaded {len(endpoints)} endpoints: {list(endpoints.keys())}")

    paragraphs = load_paragraphs()
    print(f"Loaded {len(paragraphs)} paragraphs from bebop-4")
    by_register = {}
    for p in paragraphs:
        by_register.setdefault(p["register"], 0)
        by_register[p["register"]] += 1
    print(f"  by register: {by_register}")

    # Build task list: (paragraph, temp) for each candidate
    tasks = []
    for p in paragraphs:
        if p["register"] not in endpoints:
            print(f"WARN: no endpoint for register {p['register']}; skipping {p['paragraph_id']}")
            continue
        for t in CANDIDATE_TEMPS:
            tasks.append((p, t))
    print(f"Total candidate tasks: {len(tasks)} ({len(paragraphs)} paragraphs x {len(CANDIDATE_TEMPS)} temps)")

    # Generate in parallel; cap concurrency to be polite to endpoints
    results = {}  # paragraph_id -> list of candidates
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {}
        for (p, t) in tasks:
            ep_name = endpoints[p["register"]]["name"]
            fut = pool.submit(gen_candidate, ep_name, p["register"], p["text"], t)
            futures[fut] = (p, t)
        done = 0
        for fut in as_completed(futures):
            p, t = futures[fut]
            cand = fut.result()
            cand["paragraph_id"] = p["paragraph_id"]
            results.setdefault(p["paragraph_id"], []).append(cand)
            done += 1
            ok = "OK" if cand["error"] is None else f"ERR:{cand['error'][:50]}"
            print(f"[{done}/{len(tasks)}] {p['paragraph_id'][:8]} ({p['register']}, t={t:.1f}): {ok}")

    # Save per-paragraph JSON
    for p in paragraphs:
        cands = sorted(results.get(p["paragraph_id"], []), key=lambda c: c["temp"])
        out = {
            "paragraph_id": p["paragraph_id"],
            "scene_id": p["scene_id"],
            "register": p["register"],
            "original_text": p["text"],
            "candidates": cands,
        }
        with (OUTPUT_DIR / f"{p['paragraph_id']}.json").open("w") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)

    # Summary
    total_candidates = sum(len(c) for c in results.values())
    errors = sum(1 for cs in results.values() for c in cs if c["error"])
    print(f"\nDone. {total_candidates} candidates saved to {OUTPUT_DIR}")
    print(f"Errors: {errors}")


if __name__ == "__main__":
    main()
