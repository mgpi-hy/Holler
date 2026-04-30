"""Test inference against all 4 trained LoRAs with the same prompt."""
import json
import os
from pathlib import Path

import together

API_KEY = os.environ.get("TOGETHER_API_KEY")

client = together.Together(api_key=API_KEY)

with open("test_corpus/adapters.json") as f:
    registry = json.load(f)

# A neutral drafter-voice paragraph to rewrite in each register
drafter_prompt = """Sarah walked into the kitchen. The morning light came through the window. She put the kettle on the stove and waited for it to boil. She was thinking about the phone call from yesterday. Her mother had sounded strange, distant. Sarah didn't know what to say back."""

print("=" * 80)
print("DRAFTER INPUT:")
print(drafter_prompt)
print("=" * 80)

for a in registry["adapters"]:
    if a["status"] != "completed" or not a["adapter_model_id"]:
        continue

    print(f"\n### {a['register'].upper()} register ###")
    try:
        resp = client.chat.completions.create(
            model=a["adapter_model_id"],
            messages=[{"role": "user", "content": drafter_prompt}],
            max_tokens=300,
            temperature=0.7,
        )
        print(resp.choices[0].message.content)
    except Exception as e:
        print(f"  ERROR: {e}")
    print()
