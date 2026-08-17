"""Test all 4 LoRA adapters against the Room Temperature story paragraphs."""

import concurrent.futures
import json
import os
import re
import sys
from pathlib import Path

import together

API_KEY = os.environ.get("TOGETHER_API_KEY")
client = together.Together(api_key=API_KEY)

# The 4 trained LoRA adapters (Qwen3.5-27B, v2 literary Opus training)
ADAPTERS = {
    "spare": "jessicahuntyat_7147/Qwen3.5-27B-spare-801eb69d",
    "clausal": "jessicahuntyat_7147/Qwen3.5-27B-clausal-a1729f21",
    "concrete": "jessicahuntyat_7147/Qwen3.5-27B-concrete-06282336",
    "fluid": "jessicahuntyat_7147/Qwen3.5-27B-fluid-20f99e9d",
}

SYSTEM_PROMPT_TEMPLATE = (
    'You are a prose stylist specializing in the "{register}" register. '
    "Rewrite the following paragraph to match this register. "
    "Preserve all meaning, plot content, and character actions. "
    "Change only the prose style. Output ONLY the rewritten paragraph."
)

# Read the Room Temperature story from the first pipeline run output
STORY_FILE = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(
        r"C:\Users\Jessh\AppData\Local\Temp\claude\C--Users-Jessh"
        r"\026817c4-5f05-4bea-bacd-461e6a816d19\tasks\bvz8m7g37.output"
    )
)

raw = STORY_FILE.read_text(encoding="utf-8")

# Strip ANSI codes and log lines, extract story body after "---"
raw = re.sub(r"\x1b\[[0-9;]*m", "", raw)
story_start = raw.find("---")
if story_start >= 0:
    story_text = raw[story_start + 3 :].strip()
else:
    story_text = raw.strip()

# Split into paragraphs (double newline separated, skip headers/short lines)
paragraphs = [
    p.strip()
    for p in story_text.split("\n\n")
    if len(p.strip()) > 80 and not p.strip().startswith("#") and not p.strip().startswith(">")
]

# Pick 5 representative paragraphs spread across the story
indices = [
    0,
    len(paragraphs) // 4,
    len(paragraphs) // 2,
    3 * len(paragraphs) // 4,
    len(paragraphs) - 1,
]
selected = [(i, paragraphs[i]) for i in indices if i < len(paragraphs)]

print(f"Story: {len(paragraphs)} paragraphs total")
print(
    f"Testing {len(selected)} paragraphs x {len(ADAPTERS)} registers = {len(selected) * len(ADAPTERS)} calls"
)
print("Max 4 concurrent calls\n")


def call_lora(register: str, adapter_id: str, text: str) -> str:
    """Call a LoRA adapter via Together API."""
    try:
        resp = client.chat.completions.create(
            model=adapter_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(register=register)},
                {"role": "user", "content": text},
            ],
            max_tokens=512,
            temperature=0.7,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[ERROR: {e}]"


results = []

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    futures = {}
    for para_idx, para_text in selected:
        for reg_name, adapter_id in ADAPTERS.items():
            fut = pool.submit(call_lora, reg_name, adapter_id, para_text)
            futures[fut] = (para_idx, reg_name, para_text)

    for fut in concurrent.futures.as_completed(futures):
        para_idx, reg_name, para_text = futures[fut]
        result_text = fut.result()
        results.append(
            {
                "paragraph_index": para_idx,
                "register": reg_name,
                "original": para_text[:200] + "..." if len(para_text) > 200 else para_text,
                "transformed": result_text[:300] + "..." if len(result_text) > 300 else result_text,
            }
        )
        print(f"  done: para {para_idx} x {reg_name}")

# Sort by paragraph index then register
results.sort(key=lambda r: (r["paragraph_index"], r["register"]))

# Print results
print("\n" + "=" * 80)
for r in results:
    print(f"\n--- Paragraph {r['paragraph_index']} | Register: {r['register']} ---")
    print(f"ORIGINAL: {r['original']}")
    print(f"TRANSFORMED: {r['transformed']}")
    print()

# Save full results
out_path = Path("test_corpus/lora_test_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nFull results saved to {out_path}")
