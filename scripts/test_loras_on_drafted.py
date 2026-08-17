"""Run LoRA register transforms on the 13 drafted paragraphs from story_v2."""

import concurrent.futures
import json
import os
import re
from pathlib import Path

import together

API_KEY = os.environ.get("TOGETHER_API_KEY")
client = together.Together(api_key=API_KEY)

ENDPOINTS = {
    "spare": "jessicahuntyat_7147/Qwen3.5-27B-spare-801eb69d-10f23044",
    "clausal": "jessicahuntyat_7147/Qwen3.5-27B-clausal-a1729f21-40f7b6a4",
    "concrete": "jessicahuntyat_7147/Qwen3.5-27B-concrete-06282336-d17b0456",
    "fluid": "jessicahuntyat_7147/Qwen3.5-27B-fluid-20f99e9d-f7a16905",
}

# Scene -> register mapping from story_map
SCENE_REGISTERS = {
    "c944d222-73f0-43be-a16e-89e148c5a213": "spare",
    "2d3aad36-d80f-46b6-ba39-2a1f72cf57dc": "concrete",
    "3cf5a59f-79dc-4bf4-b380-403473f03308": "clausal",
}

PARA_DIR = Path("test_corpus/story_v2/paragraphs")

SYS_TEMPLATE = (
    'You are a prose stylist specializing in the "{register}" register. '
    "Rewrite the following paragraph to match this register. "
    "Preserve all meaning, plot content, and character actions. "
    "Change only the prose style. Output ONLY the rewritten paragraph."
)


def extract_ron_field(text, field):
    """Quick and dirty RON field extractor."""
    # Match field("value") pattern (e.g. ParagraphId("..."))
    pattern = rf'{field}:\s*\w+\("([^"]*(?:\\.[^"]*)*?)"\)'
    m = re.search(pattern, text)
    if m:
        return m.group(1).replace("\\'", "'").replace('\\"', '"')
    # Match field: "value" pattern
    pattern2 = rf'{field}:\s*"([^"]*(?:\\.[^"]*)*?)"'
    m = re.search(pattern2, text)
    return m.group(1).replace("\\'", "'").replace('\\"', '"') if m else "unknown"


def extract_current_text(ron_text):
    """Get the text from the last version."""
    # Find all text fields in versions
    texts = re.findall(r'text:\s*"((?:[^"\\]|\\.)*)"', ron_text)
    return texts[-1].replace("\\'", "'").replace('\\"', '"').replace("\\n", "\n") if texts else None


def call_lora(register, text):
    endpoint = ENDPOINTS.get(register)
    if not endpoint:
        return f"[no endpoint for register '{register}']"
    try:
        resp = client.chat.completions.create(
            model=endpoint,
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


# Read all paragraphs
paragraphs = []
for ron_file in sorted(PARA_DIR.glob("*.ron")):
    content = ron_file.read_text(encoding="utf-8")
    para_id = extract_ron_field(content, "id")
    scene_id = extract_ron_field(content, "scene_id")
    register = SCENE_REGISTERS.get(scene_id, "unknown")
    text = extract_current_text(content)
    if text and len(text) > 50:
        paragraphs.append(
            {
                "id": para_id,
                "scene_id": scene_id,
                "register": register,
                "text": text,
            }
        )

print(f"Found {len(paragraphs)} paragraphs")
for reg in ["spare", "clausal", "concrete", "fluid"]:
    count = sum(1 for p in paragraphs if p["register"] == reg)
    if count:
        print(f"  {reg}: {count}")

print("\nRunning LoRA transforms (max 4 concurrent)...\n")

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    futures = {}
    for p in paragraphs:
        fut = pool.submit(call_lora, p["register"], p["text"])
        futures[fut] = p

    for fut in concurrent.futures.as_completed(futures):
        p = futures[fut]
        transformed = fut.result()
        results.append({**p, "transformed": transformed})
        print(f"  done: {p['id'][:8]}... ({p['register']})")

# Sort by scene then position
results.sort(key=lambda r: (r["scene_id"], r["id"]))

# Print side-by-side
print("\n" + "=" * 80)
for r in results:
    print(f"\n--- [{r['register'].upper()}] para {r['id'][:8]}... ---")
    orig = r["text"][:300]
    trans = r["transformed"][:300]
    print(f"ORIGINAL:    {orig}{'...' if len(r['text']) > 300 else ''}")
    print(f"TRANSFORMED: {trans}{'...' if len(r['transformed']) > 300 else ''}")

# Save
out = Path("test_corpus/lora_drafted_test.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nFull results: {out}")
