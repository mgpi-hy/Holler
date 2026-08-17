"""One noninteractive operator surface for HOOT."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from holler_ml.hoot.config import ConfigError, HootConfig
from holler_ml.hoot.manifest import ManifestError, sha256_file
from holler_ml.hoot.runner import (
    HootRunner,
    MissingPrerequisite,
    RunnerError,
    load_runner_from_run_dir,
)
from holler_ml.hoot.stages import Stage


def _stage_argument(value: str) -> Stage:
    try:
        return Stage.parse(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _print_plan(plans: tuple[Any, ...]) -> None:
    for item in plans:
        print(f"{item.stage.value:20} {item.action:8} {item.reason}")


def _doctor(config: HootConfig) -> int:
    issues: list[str] = []
    for stage in config.stages:
        command = config.stage[stage].expanded_command(config)
        if not command:
            issues.append(f"{stage.value}: no command configured")
            continue
        executable = command[0]
        if Path(executable).is_absolute():
            available = Path(executable).is_file()
        else:
            available = shutil.which(executable) is not None
        if not available:
            issues.append(f"{stage.value}: executable not found: {executable}")

    embedding_lock = None
    try:
        from holler_ml.embedding.model_store import (
            DEFAULT_MODEL_PATH,
            ModelStoreError,
            verify as verify_embedding_model,
        )
    except ImportError as exc:
        issues.append(f"embedding verifier is unavailable: {exc}")
    else:
        try:
            embedding_lock = verify_embedding_model(DEFAULT_MODEL_PATH)
        except ModelStoreError as exc:
            issues.append(f"embedding model verification failed: {exc}")
    if embedding_lock is not None:
        if embedding_lock.model_id != config.models.embedding_id:
            issues.append(
                "embedding model ID mismatch: "
                f"config {config.models.embedding_id!r}, lock {embedding_lock.model_id!r}"
            )
        if embedding_lock.revision != config.models.embedding_revision:
            issues.append(
                "embedding revision mismatch: "
                f"config {config.models.embedding_revision!r}, "
                f"lock {embedding_lock.revision!r}"
            )

    mirror_prepare = config.stage.get(Stage.MIRROR_PREPARE)
    if mirror_prepare is not None:
        command = mirror_prepare.expanded_command(config)
        uses_cli = "--backend" not in command or (
            command.index("--backend") + 1 < len(command)
            and command[command.index("--backend") + 1] == "cli"
        )
        if uses_cli and shutil.which("claude") is None:
            issues.append("mirror-prepare: Claude CLI not found for configured CLI backend")

    print(f"config:    {config.source}")
    print(f"workspace: {config.workspace.root}")
    print(f"run:       {config.workspace.run_dir}")
    print(f"digest:    {config.digest}")
    print(f"stages:    {len(config.stages)}")
    if embedding_lock is not None:
        print(f"embedding: {embedding_lock.model_id}@{embedding_lock.revision} verified")
    print(
        "paid:      "
        f"synthesis={config.external.synthesis} "
        f"training={config.external.submit_training} "
        f"validation={config.external.paid_validation} "
        f"deploy={config.external.deploy}"
    )
    if issues:
        for issue in issues:
            print(f"ERROR: {issue}", file=sys.stderr)
        return 1
    print("doctor: ok")
    return 0


def _manifest_file_entries(value: Any, manifest_path: Path) -> list[tuple[Path, str]]:
    """Read supported dataset-manifest shapes without accepting unhashed files."""

    entries: list[tuple[Path, str]] = []
    if not isinstance(value, dict):
        return entries
    outputs = value.get("outputs")
    if isinstance(outputs, dict):
        for path, digest in outputs.items():
            if isinstance(path, str) and isinstance(digest, str):
                candidate = Path(path)
                if not candidate.is_absolute():
                    candidate = manifest_path.parent / candidate
                entries.append((candidate.resolve(strict=False), digest))
    files = value.get("files")
    if isinstance(files, list):
        for item in files:
            if not isinstance(item, dict):
                continue
            path = item.get("path")
            digest = item.get("sha256")
            if isinstance(path, str) and isinstance(digest, str):
                candidate = Path(path)
                if not candidate.is_absolute():
                    candidate = manifest_path.parent / candidate
                entries.append((candidate.resolve(strict=False), digest))
    elif isinstance(files, dict):
        for path, digest in files.items():
            if isinstance(path, str) and isinstance(digest, str):
                candidate = Path(path)
                if not candidate.is_absolute():
                    candidate = manifest_path.parent / candidate
                entries.append((candidate.resolve(strict=False), digest))
    return entries


def _verify_training_dataset(runner: HootRunner) -> tuple[Path, ...]:
    stage_config = runner.config.stage[Stage.LORA_TRAIN]
    jsonl_files = [path for path in stage_config.inputs if path.suffix == ".jsonl"]
    manifest = runner.config.training.dataset_manifest
    if manifest is None:
        manifest_candidates = [path for path in stage_config.inputs if path.suffix == ".json"]
        manifest = manifest_candidates[0] if manifest_candidates else None
    if manifest is not None:
        if not manifest.is_file():
            raise MissingPrerequisite(f"training dataset manifest is missing: {manifest}")
        try:
            value = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestError(f"invalid training dataset manifest {manifest}: {exc}") from exc
        entries = _manifest_file_entries(value, manifest)
        for path, expected in entries:
            actual = sha256_file(path)
            if actual != expected:
                raise ManifestError(
                    f"training dataset digest mismatch for {path}: expected {expected}, got {actual}"
                )
            if path.suffix == ".jsonl":
                jsonl_files.append(path)
    unique = tuple(sorted(set(jsonl_files)))
    if not unique:
        raise MissingPrerequisite(
            "no verified training JSONL is named by the lora-train inputs or dataset manifest"
        )
    for path in unique:
        if not path.is_file() or path.stat().st_size == 0:
            raise MissingPrerequisite(f"training JSONL is missing or empty: {path}")
        with path.open("r", encoding="utf-8") as handle:
            rows = 0
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                rows += 1
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ManifestError(
                        f"invalid JSONL at {path}:{line_number}: {exc.msg}"
                    ) from exc
            if rows == 0:
                raise MissingPrerequisite(f"training JSONL has no records: {path}")
    return unique


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hoot", description="Verified corpus-to-runtime orchestration for HOOT"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="validate configuration and local tools")
    doctor.add_argument("--config", type=Path, required=True)

    plan = subparsers.add_parser("plan", help="show a read-only execution plan")
    plan.add_argument("--config", type=Path, required=True)
    selection = plan.add_mutually_exclusive_group()
    selection.add_argument("--from", dest="from_stage", type=_stage_argument)
    selection.add_argument("--only", type=_stage_argument)

    run = subparsers.add_parser("run", help="execute local stages with verified resume")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--through", type=_stage_argument)
    run.add_argument("--force-stage", type=_stage_argument, action="append", default=[])
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--offline", action="store_true")

    status = subparsers.add_parser("status", help="show recorded run state")
    status.add_argument("--run", type=Path, required=True)

    verify = subparsers.add_parser("verify", help="verify all recorded output hashes")
    verify.add_argument("--run", type=Path, required=True)

    train = subparsers.add_parser("train", help="submit verified datasets for paid training")
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--submit", action="store_true")
    train.add_argument("--force-stage", type=_stage_argument, action="append", default=[])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command in {"doctor", "plan", "run"}:
            config = HootConfig.load(args.config)
            if args.command == "doctor":
                return _doctor(config)
            runner = HootRunner(config)
            if args.command == "plan":
                plans = runner.plan(from_stage=args.from_stage, only=args.only)
                _print_plan(plans)
                return 0
            if args.offline:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
            plans = runner.run(
                through=args.through,
                force_stages=args.force_stage,
                dry_run=args.dry_run,
            )
            _print_plan(plans)
            return 0

        if args.command == "train" and not args.submit:
            parser.error("hoot train requires --submit")
        runner = load_runner_from_run_dir(args.run)
        if args.command == "status":
            print(json.dumps(runner.status(), indent=2, sort_keys=True))
            return 0
        if args.command == "verify":
            verified = runner.verify()
            print(f"verified {len(verified)} stage manifest(s)")
            return 0
        if args.command == "train":
            _verify_training_dataset(runner)
            plans = runner.run(
                only=Stage.LORA_TRAIN,
                force_stages=args.force_stage,
                allow_submit_training=True,
            )
            _print_plan(plans)
            print("training submission command completed; inspect `hoot status` for state")
            return 0
    except (ConfigError, ManifestError, RunnerError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
