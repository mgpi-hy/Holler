"""Reveal blind A/B picks: read your picks, compare to key, score."""

import json
import re
from pathlib import Path

ROOT = Path.home() / "projects/holler/training_data_v3"
PICKS = ROOT / "blind_ab_picks.md"
KEY = ROOT / "blind_ab_key.json"

key = json.load(KEY.open())
picks_text = PICKS.read_text()

# Parse picks: lines like "case_1: A" or "case_1: B" or "case_1: ="
picks = {}
for m in re.finditer(r"case_(\d+):\s*([ABab=])", picks_text):
    picks[f"case_{m.group(1)}"] = m.group(2).upper()

print(f"{'case':<8} {'pick':<5} {'identity':<18} {'verdict'}")
print("-" * 55)
score_orig = 0
score_lora = 0
ties = 0
unanswered = 0
for case_id, info in sorted(key.items(), key=lambda x: int(x[0].split("_")[1])):
    pick = picks.get(case_id, "?")
    if pick == "?":
        verdict = "(unanswered)"
        unanswered += 1
    elif pick == "=":
        identity = "tie"
        verdict = "tie"
        ties += 1
        print(f"{case_id:<8} {pick:<5} {identity:<18} {verdict}")
        continue
    else:
        identity = info[pick]
        if identity == "original":
            verdict = "original wins"
            score_orig += 1
        else:
            verdict = "LoRA wins"
            score_lora += 1
    print(f"{case_id:<8} {pick:<5} {info.get(pick, '?'):<18} {verdict}")

total = score_orig + score_lora + ties + unanswered
print("-" * 55)
print(f"Original wins: {score_orig}/{total - unanswered - ties}")
print(f"LoRA wins:     {score_lora}/{total - unanswered - ties}")
print(f"Ties:          {ties}")
if unanswered:
    print(f"Unanswered:    {unanswered}")

print()
if score_lora >= 4:
    print("LoRAs won meaningfully. My read was biased — re-evaluate the synthesis.")
elif score_lora >= 2:
    print("LoRAs won some. Worth incorporating those specific cases into the synthesis.")
elif score_lora >= 1:
    print("LoRAs won at least one. Mild signal — consider that case for the synthesis.")
else:
    print("LoRAs lost cleanly. My read was approximately correct; bias was small here.")
