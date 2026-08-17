"""Poll Together AI training job status and update v2 registry."""

import json
import os
import sys
from pathlib import Path

try:
    import together
except ImportError:
    sys.exit("Run: .venv/bin/pip install together")

API_KEY = os.environ.get("TOGETHER_API_KEY")
REGISTRY_PATH = Path("training_data_v3/adapters_v3.json")

client = together.Together(api_key=API_KEY)

with open(REGISTRY_PATH) as f:
    registry = json.load(f)

print(f"{'Register':<14} {'Status':<15} {'Adapter Model ID'}")
print("-" * 80)

all_done = True
for a in registry["adapters"]:
    try:
        job = client.fine_tuning.retrieve(a["job_id"])
        status = str(job.status)
        # Together SDK changed field names across versions
        adapter_id = getattr(job, "x_model_output_name", None) or getattr(job, "output_name", None)
        a["status"] = status
        if adapter_id:
            a["adapter_model_id"] = adapter_id
        print(f"{a['register']:<14} {status:<15} {adapter_id or '-'}")
        if status not in ("completed", "failed", "cancelled"):
            all_done = False
    except Exception as e:
        print(f"{a['register']:<14} ERROR: {e}")
        all_done = False

with open(REGISTRY_PATH, "w") as f:
    json.dump(registry, f, indent=2)

if all_done:
    print("\nAll jobs finished.")
else:
    print("\nSome jobs still running. Re-run to check again.")
