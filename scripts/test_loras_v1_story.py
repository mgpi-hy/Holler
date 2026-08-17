"""Run v2 LoRAs on v1 story paragraphs, then kill endpoints."""

import concurrent.futures
import json
import os
import re
import time
from pathlib import Path

import together

API_KEY = os.environ.get("TOGETHER_API_KEY")
client = together.Together(api_key=API_KEY)

with open("test_corpus/endpoints_v2_quick.json") as f:
    ep_info = json.load(f)

ENDPOINTS = {reg: info["name"] for reg, info in ep_info.items()}
EP_IDS = {reg: info["id"] for reg, info in ep_info.items()}

# v1 story has no register assignments -- run each paragraph through ALL 4 registers
PARA_DIR = Path("test_corpus/story/paragraphs")
REGISTERS = ["spare", "clausal", "concrete", "fluid"]

SYS_TEMPLATE = (
    'You are a prose stylist specializing in the "{register}" register. '
    "Rewrite the following paragraph to match this register. "
    "Preserve all meaning, plot content, and character actions. "
    "Change only the prose style. Output ONLY the rewritten paragraph."
)


def extract_current_text(ron_text):
    texts = re.findall(r'text:\s*"((?:[^"\\]|\\.)*)"', ron_text)
    return texts[-1].replace("\\'", "'").replace('\\"', '"').replace("\\n", "\n") if texts else None


def extract_ron_field(text, field):
    pattern = rf'{field}:\s*\w+\("([^"]*(?:\\.[^"]*)*?)"\)'
    m = re.search(pattern, text)
    if m:
        return m.group(1).replace("\\'", "'").replace('\\"', '"')
    pattern2 = rf'{field}:\s*"([^"]*(?:\\.[^"]*)*?)"'
    m = re.search(pattern2, text)
    return m.group(1).replace("\\'", "'").replace('\\"', '"') if m else "unknown"


def call_lora(register, text):
    try:
        resp = client.chat.completions.create(
            model=ENDPOINTS[register],
            messages=[
                {"role": "system", "content": SYS_TEMPLATE.format(register=register)},
                {"role": "user", "content": text},
            ],
            max_tokens=512,
            temperature=0.7,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[ERROR: {e}]"


# Wait for endpoints
print("Waiting for endpoints to start...")
while True:
    states = {}
    for reg, eid in EP_IDS.items():
        ep = client.endpoints.retrieve(eid)
        states[reg] = ep.state
    print(f"  {states}")
    if all(s == "STARTED" for s in states.values()):
        break
    time.sleep(15)

print("All endpoints ready!\n")

# Read paragraphs
paragraphs = []
for ron_file in sorted(PARA_DIR.glob("*.ron")):
    content = ron_file.read_text(encoding="utf-8")
    para_id = extract_ron_field(content, "id")
    text = extract_current_text(content)
    if text and len(text) > 50:
        paragraphs.append({"id": para_id, "text": text})

# Pick 6 evenly spread paragraphs (don't run all 24 x 4 = 96 calls)
indices = [
    0,
    len(paragraphs) // 5,
    2 * len(paragraphs) // 5,
    3 * len(paragraphs) // 5,
    4 * len(paragraphs) // 5,
    len(paragraphs) - 1,
]
selected = [paragraphs[i] for i in indices if i < len(paragraphs)]

print(
    f"{len(paragraphs)} paragraphs total, testing {len(selected)} x 4 registers = {len(selected) * 4} calls"
)
print("Max 4 concurrent\n")

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    futures = {}
    for p in selected:
        for reg in REGISTERS:
            fut = pool.submit(call_lora, reg, p["text"])
            futures[fut] = (p, reg)

    for fut in concurrent.futures.as_completed(futures):
        p, reg = futures[fut]
        transformed = fut.result()
        results.append(
            {"id": p["id"], "register": reg, "text": p["text"], "transformed": transformed}
        )
        print(f"  done: {p['id'][:8]}... x {reg}")

# Kill endpoints immediately
print("\nKilling endpoints...")
for reg, eid in EP_IDS.items():
    client.endpoints.delete(eid)
    print(f"  {reg}: deleted")

# Sort and write markdown
results.sort(key=lambda r: (r["id"], REGISTERS.index(r["register"])))

lines = [
    "# V1 Story x V2 LoRAs: All 4 Registers",
    "",
    "6 paragraphs from the v1 story, each transformed by all 4 registers.",
    "",
]

current_id = None
para_num = 0
for r in results:
    if r["id"] != current_id:
        current_id = r["id"]
        para_num += 1
        lines.append(f"## Paragraph {para_num}")
        lines.append("")
        lines.append("### ORIGINAL")
        lines.append("")
        lines.append(r["text"][:500] + ("..." if len(r["text"]) > 500 else ""))
        lines.append("")

    lines.append(f"### {r['register'].upper()}")
    lines.append("")
    lines.append(r["transformed"][:500] + ("..." if len(r["transformed"]) > 500 else ""))
    lines.append("")
    lines.append("---")
    lines.append("")

out = Path("test_corpus/v1_story_lora_comparison.md")
out.write_text("\n".join(lines), encoding="utf-8")

# Also save JSON
with open("test_corpus/v1_story_lora_test.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nResults: {out}")
print("Endpoints deleted. Meter stopped.")
