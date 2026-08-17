"""Safe compatibility entry point for the V2 training poller."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEGACY_REGISTRY = ROOT / "training_data_v3/adapters_v3.json"

MIGRATION = """\
poll_training_v2.py is a retired compatibility entry point.

Inspect the canonical local run without contacting a provider:

  python -m holler_ml.hoot status --run <run-dir>
  python -m holler_ml.hoot verify --run <run-dir>

Refresh one explicitly selected Together job through the current client:

  cargo run --release -p holler-lora -- status --job-id <job-id> --registry <run-dir>/adapters.ron

Pass --job-id to this wrapper to delegate that current command. Historical
multi-job registry polling remains available only with --legacy-execute.
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id")
    parser.add_argument("--registry", type=Path, default=Path("adapters.ron"))
    parser.add_argument("--poll", type=int)
    parser.add_argument("--legacy-execute", action="store_true")
    return parser


def _delegate(job_id: str, registry: Path, poll: int | None) -> int:
    command = [
        "cargo",
        "run",
        "--release",
        "-p",
        "holler-lora",
        "--",
        "status",
        "--job-id",
        job_id,
        "--registry",
        str(registry),
    ]
    if poll is not None:
        command.extend(("--poll", str(poll)))
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def _legacy_execute() -> int:
    try:
        import together
    except ImportError:
        print("Legacy mode requires the 'together' package.")
        return 1
    if not LEGACY_REGISTRY.exists():
        print(f"Legacy registry not found: {LEGACY_REGISTRY}")
        return 1
    registry = json.loads(LEGACY_REGISTRY.read_text())
    client = together.Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    for adapter in registry["adapters"]:
        job = client.fine_tuning.retrieve(adapter["job_id"])
        adapter["status"] = str(job.status)
        adapter_id = getattr(job, "x_model_output_name", None) or getattr(
            job, "output_name", None
        )
        if adapter_id:
            adapter["adapter_model_id"] = adapter_id
        print(adapter["register"], adapter["status"], adapter_id or "-")
    LEGACY_REGISTRY.write_text(json.dumps(registry, indent=2) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.legacy_execute and args.job_id:
        _parser().error("--legacy-execute cannot be combined with --job-id")
    if args.poll is not None and not args.job_id:
        _parser().error("--poll requires --job-id")
    if args.legacy_execute:
        return _legacy_execute()
    if args.job_id:
        return _delegate(args.job_id, args.registry, args.poll)
    print(MIGRATION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
