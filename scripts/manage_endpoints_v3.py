"""Create, start, stop, and check v2 LoRA endpoints on Together AI.

Usage:
    python scripts/manage_endpoints_v2.py create   # Create all 5 endpoints (stopped, with auto-shutdown)
    python scripts/manage_endpoints_v2.py start     # Start all endpoints, wait until ready
    python scripts/manage_endpoints_v2.py stop      # Stop all endpoints
    python scripts/manage_endpoints_v2.py status    # Show current state
    python scripts/manage_endpoints_v2.py delete    # Delete all endpoints
"""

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
ADAPTERS_PATH = Path("training_data_v3/adapters_v3.json")
ENDPOINTS_PATH = Path("training_data_v3/endpoints_v3.json")
INACTIVE_TIMEOUT = 120  # auto-stop after 2 min idle
HARDWARE = "2x_nvidia_h100_80gb_sxm"

client = together.Together(api_key=API_KEY)


def load_adapters():
    with open(ADAPTERS_PATH) as f:
        return json.load(f)


def load_endpoints():
    if ENDPOINTS_PATH.exists():
        with open(ENDPOINTS_PATH) as f:
            return json.load(f)
    return {}


def save_endpoints(endpoints):
    with open(ENDPOINTS_PATH, "w") as f:
        json.dump(endpoints, f, indent=2)


def cmd_create():
    adapters = load_adapters()
    endpoints = load_endpoints()

    for a in adapters["adapters"]:
        reg = a["register"]
        model_id = a.get("adapter_model_id")
        if not model_id:
            print(f"[skip] {reg}: no adapter_model_id (training not complete?)")
            continue
        if reg in endpoints:
            print(f"[skip] {reg}: endpoint already exists ({endpoints[reg]['id']})")
            continue

        print(f"Creating endpoint for {reg} ({model_id})...")
        try:
            ep = client.endpoints.create(
                model=model_id,
                hardware=HARDWARE,
                autoscaling={"min_replicas": 1, "max_replicas": 1},
                display_name=f"holler-v2-{reg}",
                inactive_timeout=INACTIVE_TIMEOUT,
            )
            endpoints[reg] = {"id": ep.id, "model": model_id, "name": ep.name}
            save_endpoints(endpoints)
            print(f"  id: {ep.id}, name: {ep.name}")
        except Exception as e:
            print(f"  failed: {e}")

    print(f"\nEndpoints saved to {ENDPOINTS_PATH}")


def cmd_start():
    endpoints = load_endpoints()
    if not endpoints:
        sys.exit("No endpoints found. Run 'create' first.")

    for reg, ep in endpoints.items():
        print(f"Starting {reg}...")
        try:
            client.endpoints.update(endpoint_id=ep["id"], state="STARTED")
        except Exception as e:
            print(f"  failed to start {reg}: {e}")

    print("\nWaiting for all endpoints to be ready...")
    while True:
        states = {}
        for reg, ep in endpoints.items():
            info = client.endpoints.retrieve(ep["id"])
            states[reg] = info.state
        print(f"  {states}")
        if all(s == "STARTED" for s in states.values()):
            break
        if any(s in ("FAILED", "DELETED") for s in states.values()):
            print("ERROR: some endpoints failed to start")
            break
        time.sleep(10)

    print("All endpoints ready.")


def cmd_stop():
    endpoints = load_endpoints()
    for reg, ep in endpoints.items():
        print(f"Stopping {reg}...")
        try:
            client.endpoints.update(endpoint_id=ep["id"], state="STOPPED")
            print("  stopped")
        except Exception as e:
            print(f"  failed: {e}")


def cmd_status():
    endpoints = load_endpoints()
    if not endpoints:
        print("No endpoints configured.")
        return

    print(f"{'Register':<14} {'State':<12} {'Endpoint ID'}")
    print("-" * 60)
    for reg, ep in endpoints.items():
        try:
            info = client.endpoints.retrieve(ep["id"])
            print(f"{reg:<14} {info.state:<12} {ep['id']}")
        except Exception as e:
            print(f"{reg:<14} ERROR: {e}")


def cmd_delete():
    endpoints = load_endpoints()
    for reg, ep in list(endpoints.items()):
        print(f"Deleting {reg}...")
        try:
            client.endpoints.delete(ep["id"])
            del endpoints[reg]
            save_endpoints(endpoints)
            print("  deleted")
        except Exception as e:
            print(f"  failed: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]
    cmds = {
        "create": cmd_create,
        "start": cmd_start,
        "stop": cmd_stop,
        "status": cmd_status,
        "delete": cmd_delete,
    }
    if cmd not in cmds:
        print(f"Unknown command: {cmd}")
        print(f"Available: {', '.join(cmds)}")
        sys.exit(1)

    cmds[cmd]()
