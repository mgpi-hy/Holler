"""Upload training files and submit LoRA fine-tune jobs for corpus v2 registers."""
import json
import os
import sys
import time
from pathlib import Path

try:
    import together
except ImportError:
    sys.exit("Run: .venv/bin/pip install together")

API_KEY = os.environ.get("TOGETHER_API_KEY")
TRAINING_DIR = Path("training_data_v3")
REGISTRY_PATH = Path("training_data_v3/adapters_v3.json")
BASE_MODEL = "Qwen/Qwen3.5-27B"
REGISTERS = ["spare", "complex", "rhythmic", "dialogue", "exclamatory"]

client = together.Together(api_key=API_KEY)

# Load or init registry
if REGISTRY_PATH.exists():
    with open(REGISTRY_PATH) as f:
        registry = json.load(f)
else:
    registry = {"adapters": []}


def find_adapter(reg_name):
    for a in registry["adapters"]:
        if a["register"] == reg_name:
            return a
    return None


for reg in REGISTERS:
    jsonl_path = TRAINING_DIR / f"{reg}.jsonl"
    if not jsonl_path.exists():
        print(f"[skip] {reg}: no jsonl file")
        continue

    existing = find_adapter(reg)
    if existing and existing.get("job_id"):
        print(f"[skip] {reg}: job already submitted ({existing['job_id']})")
        continue

    # Upload
    print(f"\n=== {reg} ===")
    print(f"Uploading {jsonl_path}...")
    try:
        upload = client.files.upload(file=str(jsonl_path), check=False)
        file_id = upload.id
        print(f"  file_id: {file_id}")
    except Exception as e:
        print(f"  upload failed: {e}")
        continue

    # Submit fine-tune job
    print(f"Submitting fine-tune job...")
    try:
        resp = client.fine_tuning.create(
            training_file=file_id,
            model=BASE_MODEL,
            n_epochs=3,
            learning_rate=2e-5,
            lora=True,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            suffix=reg,
        )
        job_id = resp.id
        status = resp.status
        print(f"  job_id: {job_id}")
        print(f"  status: {status}")
    except Exception as e:
        print(f"  fine-tune creation failed: {e}")
        continue

    # Record in registry
    entry = {
        "register": reg,
        "file_id": file_id,
        "job_id": job_id,
        "base_model": BASE_MODEL,
        "status": str(status),
        "adapter_model_id": None,
    }
    if existing:
        registry["adapters"] = [a for a in registry["adapters"] if a["register"] != reg]
    registry["adapters"].append(entry)
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2)
    print(f"  saved to registry")

print("\n=== All jobs submitted ===")
print(f"Registry: {REGISTRY_PATH}")
print("\nPoll status with:")
print(f"  .venv/bin/python3 scripts/poll_training_v2.py")
