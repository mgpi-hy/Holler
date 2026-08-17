"""Safe compatibility entry point for the V2 LoRA submission script."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = ROOT / "training_data_v3"
REGISTRY_PATH = TRAINING_DIR / "adapters_v3.json"
BASE_MODEL = "Qwen/Qwen3.5-27B"
REGISTERS = ("spare", "complex", "rhythmic", "dialogue", "exclamatory")

MIGRATION = """\
train_loras_v2.py is a retired compatibility entry point.

Canonical HOOT training consumes a verified dataset manifest. Dry-run the
current trainer (it verifies bytes and performs no provider work) with:

  cargo run --release -p holler-lora -- train --manifest <run-dir>/datasets/<register>/manifest.json --registry <run-dir>/adapters.ron

Submit all verified datasets through the orchestrator only after review:

  python -m holler_ml.hoot train --run <run-dir> --submit

This wrapper can delegate one verified manifest with --manifest. It will not
upload or submit unless --submit and --acknowledge-paid-provider-actions are
both present.
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--registry", type=Path, default=Path("adapters.ron"))
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--legacy-execute", action="store_true")
    parser.add_argument("--acknowledge-paid-provider-actions", action="store_true")
    return parser


def _delegate(manifest: Path, registry: Path, submit: bool) -> int:
    command = [
        "cargo",
        "run",
        "--release",
        "-p",
        "holler-lora",
        "--",
        "train",
        "--manifest",
        str(manifest),
        "--registry",
        str(registry),
    ]
    if submit:
        command.append("--submit")
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def _legacy_execute() -> int:
    try:
        import together
    except ImportError:
        print("Legacy mode requires the 'together' package.")
        return 1

    client = together.Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    if REGISTRY_PATH.exists():
        registry = json.loads(REGISTRY_PATH.read_text())
    else:
        registry = {"adapters": []}

    for register in REGISTERS:
        path = TRAINING_DIR / f"{register}.jsonl"
        existing = next(
            (item for item in registry["adapters"] if item["register"] == register),
            None,
        )
        if not path.exists() or (existing and existing.get("job_id")):
            print(f"[skip] {register}: missing data or existing job")
            continue
        upload = client.files.upload(file=str(path), check=False)
        response = client.fine_tuning.create(
            training_file=upload.id,
            model=BASE_MODEL,
            n_epochs=3,
            learning_rate=2e-5,
            lora=True,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            suffix=register,
        )
        registry["adapters"] = [
            item for item in registry["adapters"] if item["register"] != register
        ]
        registry["adapters"].append(
            {
                "register": register,
                "file_id": upload.id,
                "job_id": response.id,
                "base_model": BASE_MODEL,
                "status": str(response.status),
                "adapter_model_id": None,
            }
        )
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        REGISTRY_PATH.write_text(json.dumps(registry, indent=2) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.submit and not args.acknowledge_paid_provider_actions:
        _parser().error("--submit requires --acknowledge-paid-provider-actions")
    if args.legacy_execute and not args.acknowledge_paid_provider_actions:
        _parser().error(
            "--legacy-execute requires --acknowledge-paid-provider-actions"
        )
    if args.legacy_execute and args.manifest:
        _parser().error("--legacy-execute cannot be combined with --manifest")
    if args.legacy_execute:
        print("WARNING: invoking retired direct-upload behavior; charges may apply.")
        return _legacy_execute()
    if args.manifest:
        return _delegate(args.manifest, args.registry, args.submit)
    if args.submit:
        _parser().error("--submit requires --manifest")
    print(MIGRATION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
