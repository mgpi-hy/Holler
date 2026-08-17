"""Retired V3 Together endpoint manager, now gated for safe compatibility."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADAPTERS_PATH = ROOT / "training_data_v3/adapters_v3.json"
ENDPOINTS_PATH = ROOT / "training_data_v3/endpoints_v3.json"
INACTIVE_TIMEOUT = 120
HARDWARE = "2x_nvidia_h100_80gb_sxm"

MIGRATION = """\
manage_endpoints_v3.py is a retired compatibility entry point.

HOOT now verifies training and exports a runtime handoff bundle:

  python -m holler_ml.hoot run --config hoot.example.toml --through runtime-bundle

There is intentionally no automatic endpoint-deployment replacement. Choose a
serving environment only after validating the runtime bundle and its manifest.
This command performs no network or endpoint action by default.

Historical Together endpoint operations remain available only as:

  python scripts/manage_endpoints_v3.py --legacy-execute --acknowledge-endpoint-mutation <create|start|stop|status|delete>

Even status is gated so an ordinary invocation never contacts the provider.
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("create", "start", "stop", "status", "delete"))
    parser.add_argument("--legacy-execute", action="store_true")
    parser.add_argument("--acknowledge-endpoint-mutation", action="store_true")
    return parser


def _load(path: Path, default: object | None = None):
    if not path.exists() and default is not None:
        return default
    return json.loads(path.read_text())


def _save_endpoints(endpoints: dict) -> None:
    ENDPOINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ENDPOINTS_PATH.write_text(json.dumps(endpoints, indent=2) + "\n")


def _legacy_execute(action: str) -> int:
    try:
        import together
    except ImportError:
        print("Legacy mode requires the 'together' package.")
        return 1

    client = together.Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    endpoints = _load(ENDPOINTS_PATH, {})
    if action == "create":
        adapters = _load(ADAPTERS_PATH)
        for adapter in adapters["adapters"]:
            register = adapter["register"]
            model_id = adapter.get("adapter_model_id")
            if not model_id or register in endpoints:
                print(f"[skip] {register}: missing adapter or existing endpoint")
                continue
            endpoint = client.endpoints.create(
                model=model_id,
                hardware=HARDWARE,
                autoscaling={"min_replicas": 1, "max_replicas": 1},
                display_name=f"holler-v3-{register}",
                inactive_timeout=INACTIVE_TIMEOUT,
            )
            endpoints[register] = {
                "id": endpoint.id,
                "model": model_id,
                "name": endpoint.name,
            }
            _save_endpoints(endpoints)
        return 0
    if action == "start":
        for endpoint in endpoints.values():
            client.endpoints.update(endpoint_id=endpoint["id"], state="STARTED")
        while endpoints:
            states = {
                register: client.endpoints.retrieve(endpoint["id"]).state
                for register, endpoint in endpoints.items()
            }
            print(states)
            if all(state == "STARTED" for state in states.values()):
                return 0
            if any(state in ("FAILED", "DELETED") for state in states.values()):
                return 1
            time.sleep(10)
        return 0
    if action == "stop":
        for endpoint in endpoints.values():
            client.endpoints.update(endpoint_id=endpoint["id"], state="STOPPED")
        return 0
    if action == "status":
        for register, endpoint in endpoints.items():
            print(register, client.endpoints.retrieve(endpoint["id"]).state, endpoint["id"])
        return 0
    for register, endpoint in list(endpoints.items()):
        client.endpoints.delete(endpoint["id"])
        del endpoints[register]
        _save_endpoints(endpoints)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.legacy_execute:
        print(MIGRATION)
        return 0
    if not args.acknowledge_endpoint_mutation:
        _parser().error("--legacy-execute requires --acknowledge-endpoint-mutation")
    if args.action is None:
        _parser().error("--legacy-execute requires an endpoint action")
    print("WARNING: invoking retired provider endpoint behavior.")
    return _legacy_execute(args.action)


if __name__ == "__main__":
    raise SystemExit(main())
