"""Poll Together AI training job status and update registry."""
import json
import os
import sys
from pathlib import Path

import together

API_KEY = os.environ.get("TOGETHER_API_KEY")
REGISTRY_PATH = Path("test_corpus/adapters.json")

client = together.Together(api_key=API_KEY)

with open(REGISTRY_PATH) as f:
    registry = json.load(f)

print(f"{'Register':<10} {'Status':<15} {'Adapter Model ID'}")
print("-" * 80)

for a in registry["adapters"]:
    try:
        job = client.fine_tuning.retrieve(a["job_id"])
        status = str(job.status)
        adapter_id = getattr(job, "output_name", None) or getattr(job, "model_output_name", None)
        a["status"] = status
        if adapter_id:
            a["adapter_model_id"] = adapter_id
        print(f"{a['register']:<10} {status:<15} {adapter_id or '-'}")
    except Exception as e:
        print(f"{a['register']:<10} ERROR: {e}")

with open(REGISTRY_PATH, "w") as f:
    json.dump(registry, f, indent=2)
