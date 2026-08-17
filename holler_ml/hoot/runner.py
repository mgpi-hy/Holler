"""Verified, resumable execution for the HOOT stage graph."""

from __future__ import annotations

import fcntl
import functools
import hashlib
import json
import os
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from holler_ml.hoot.config import HootConfig, StageConfig
from holler_ml.hoot.manifest import (
    ManifestError,
    StageRecord,
    atomic_write_json,
    load_stage_record,
    reusable,
    sha256_file,
    sha256_path,
)
from holler_ml.hoot.stages import Stage, select_stages

RUN_MANIFEST_SCHEMA_VERSION = 1
PlanAction = Literal["run", "reuse", "forced", "stale", "blocked"]
Executor = Callable[[Stage, StageConfig, tuple[str, ...]], None]


class RunnerError(RuntimeError):
    """Base class for orchestration failures."""


class MissingPrerequisite(RunnerError):
    """A stage cannot start because an exact configured artifact is absent."""


class RunLocked(RunnerError):
    """Another writer owns the run directory."""


class ConfigDrift(RunnerError):
    """A run directory belongs to a different semantic configuration."""


class PaidActionRequired(RunnerError):
    """A network or paid boundary lacks explicit authorization."""


@dataclass(frozen=True)
class StagePlan:
    stage: Stage
    action: PlanAction
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"stage": self.stage.value, "action": self.action, "reason": self.reason}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def orchestration_code_digest() -> str:
    """Fingerprint production orchestration code, excluding tests and caches."""

    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        if path.name.startswith("test_"):
            continue
        name = path.name.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


_STAGE_CODE_ROOTS: dict[Stage, tuple[str, ...]] = {
    Stage.CORPUS_EXPORT: ("holler-corpus/src", "holler-common/src/types/corpus.rs"),
    Stage.SPLIT: ("holler_ml/training",),
    Stage.STYLOMETRY: ("holler_ml/stylometry",),
    Stage.EMBEDDING: ("holler_ml/embedding",),
    Stage.CLUSTERING: ("holler_ml/clustering",),
    Stage.PACING: ("holler_ml/pacing",),
    Stage.BEATS: ("holler_ml/beats",),
    Stage.MIRROR_PREPARE: (
        "holler-synth/src",
        "holler-synth/prompts",
        "holler-common/src/types/training.rs",
    ),
    Stage.MIRROR_GENERATE: (
        "holler-synth/src",
        "holler-synth/prompts",
        "holler-common/src/types/training.rs",
    ),
    Stage.MIRROR_VALIDATE: ("holler_ml/training", "holler_ml/embedding"),
    Stage.MIRROR_ASSEMBLE: (
        "holler_ml/training",
        "holler-common/src/revision_contract.rs",
    ),
    Stage.LORA_TRAIN: ("holler-lora/src",),
    Stage.VALIDATE: ("holler-validate/src",),
    Stage.RUNTIME_BUNDLE: (
        "holler-lora/src",
        "holler-core/src/types",
        "holler-common/src/types",
    ),
}


def stage_code_digest(stage: Stage, workspace: Path) -> str:
    """Fingerprint the orchestrator and production code executed by one stage."""

    digest = hashlib.sha256()
    digest.update(bytes.fromhex(orchestration_code_digest()))
    for relative_root in _STAGE_CODE_ROOTS[stage]:
        root = workspace / relative_root
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.name.startswith("test_") or path.suffix in {".pyc", ".pyo"}:
                continue
            relative = path.relative_to(workspace).as_posix().encode("utf-8")
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


class RunLock:
    """An immediate, exclusive advisory lock for one run directory."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.path = run_dir / ".lock"
        self._handle: Any = None

    def __enter__(self) -> RunLock:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._handle.close()
            self._handle = None
            raise RunLocked(f"run is locked by another writer: {self.run_dir}") from exc
        self._handle.seek(0)
        self._handle.truncate()
        self._handle.write(f"pid={os.getpid()} acquired={_utc_now()}\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        return self

    def __exit__(self, *_: object) -> None:
        if self._handle is None:
            return
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        self._handle.close()
        self._handle = None


def _default_executor(
    stage: Stage,
    config: StageConfig,
    command: tuple[str, ...],
    *,
    cwd: Path,
) -> None:
    if not command:
        raise RunnerError(f"stage {stage.value} has no command configured")
    try:
        subprocess.run(
            command,
            check=True,
            cwd=cwd,
            shell=False,
            timeout=config.timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise RunnerError(
            f"stage {stage.value} exceeded its {config.timeout_seconds}s deadline"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RunnerError(f"stage {stage.value} exited with status {exc.returncode}") from exc
    except OSError as exc:
        raise RunnerError(f"cannot execute stage {stage.value}: {exc}") from exc


class HootRunner:
    def __init__(self, config: HootConfig, *, executor: Executor | None = None):
        self.config = config
        self.executor = executor or functools.partial(
            _default_executor, cwd=config.workspace.root
        )
        self.run_dir = config.workspace.run_dir
        self.manifest_dir = self.run_dir / "manifests"
        self.run_manifest_path = self.run_dir / "run-manifest.json"

    def stage_manifest_path(self, stage: Stage) -> Path:
        return self.manifest_dir / f"{stage.value}.json"

    def _read_run_manifest(self) -> dict[str, Any] | None:
        if not self.run_manifest_path.exists():
            return None
        try:
            value = json.loads(self.run_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestError(f"cannot read run manifest {self.run_manifest_path}: {exc}") from exc
        if not isinstance(value, dict):
            raise ManifestError("run manifest must contain a JSON object")
        if value.get("schema_version") != RUN_MANIFEST_SCHEMA_VERSION:
            raise ManifestError(
                f"run manifest schema must be {RUN_MANIFEST_SCHEMA_VERSION}, "
                f"got {value.get('schema_version')!r}"
            )
        return value

    def _check_config_identity(self) -> None:
        run_manifest = self._read_run_manifest()
        if run_manifest is None:
            return
        recorded = run_manifest.get("config_sha256")
        if recorded != self.config.digest:
            raise ConfigDrift(
                f"run directory config drift: recorded {recorded}, current {self.config.digest}; "
                "choose a new workspace.run_dir"
            )

    def _input_digests(self, stage: Stage) -> dict[str, str]:
        inputs: dict[str, str] = {}
        for path in self.config.stage[stage].inputs:
            try:
                inputs[str(path)] = sha256_path(path)
            except FileNotFoundError as exc:
                raise MissingPrerequisite(
                    f"stage {stage.value} requires missing artifact: {path}"
                ) from exc
        return inputs

    def _output_digests(self, stage: Stage) -> dict[str, str]:
        outputs: dict[str, str] = {}
        for path in self.config.stage[stage].outputs:
            try:
                outputs[str(path)] = sha256_path(path)
            except FileNotFoundError as exc:
                raise MissingPrerequisite(
                    f"stage {stage.value} did not produce required artifact: {path}"
                ) from exc
        return outputs

    def _selected(
        self,
        *,
        from_stage: Stage | str | None = None,
        only: Stage | str | None = None,
        through: Stage | str | None = None,
    ) -> tuple[Stage, ...]:
        return select_stages(
            self.config.stages, from_stage=from_stage, only=only, through=through
        )

    def plan(
        self,
        *,
        from_stage: Stage | str | None = None,
        only: Stage | str | None = None,
        through: Stage | str | None = None,
        force_stages: Iterable[Stage | str] = (),
    ) -> tuple[StagePlan, ...]:
        """Build a read-only execution plan; no directory or lock is created."""

        self._check_config_identity()
        selected = self._selected(from_stage=from_stage, only=only, through=through)
        forced = {Stage.parse(stage) for stage in force_stages}
        not_selected = forced - set(selected)
        if not_selected:
            names = ", ".join(sorted(stage.value for stage in not_selected))
            raise ValueError(f"forced stage is outside the selected plan: {names}")

        produced_by_selected: dict[Path, Stage] = {}
        plans: list[StagePlan] = []
        for stage in selected:
            code_digest = stage_code_digest(stage, self.config.workspace.root)
            stage_config = self.config.stage[stage]
            missing = [path for path in stage_config.inputs if not path.exists()]
            unresolved = [path for path in missing if path not in produced_by_selected]
            if unresolved:
                paths = ", ".join(str(path) for path in unresolved)
                plans.append(StagePlan(stage, "blocked", f"missing prerequisite: {paths}"))
                for output in stage_config.outputs:
                    produced_by_selected[output] = stage
                continue

            # Inputs produced by an earlier selected stage are intentionally not
            # hashed until execution.  They cannot authorize reuse yet.
            pending_inputs = [path for path in missing if path in produced_by_selected]
            if pending_inputs:
                producer_names = sorted({produced_by_selected[path].value for path in pending_inputs})
                action: PlanAction = "forced" if stage in forced else "run"
                plans.append(
                    StagePlan(stage, action, f"after planned stage(s): {', '.join(producer_names)}")
                )
                for output in stage_config.outputs:
                    produced_by_selected[output] = stage
                continue

            inputs = self._input_digests(stage)
            record_path = self.stage_manifest_path(stage)
            try:
                record = load_stage_record(record_path)
            except ManifestError as exc:
                plans.append(StagePlan(stage, "stale", f"invalid manifest: {exc}"))
                record = None
            if stage in forced:
                plans.append(StagePlan(stage, "forced", "explicitly forced"))
            elif record is not None and reusable(
                record, inputs, self.config.digest, code_digest=code_digest
            ):
                plans.append(StagePlan(stage, "reuse", "manifest and artifact hashes match"))
            elif record is not None:
                plans.append(StagePlan(stage, "stale", "manifest or artifact fingerprint changed"))
            elif any(path.exists() for path in stage_config.outputs):
                plans.append(StagePlan(stage, "stale", "unverified output exists without a manifest"))
            elif not stage_config.command:
                plans.append(StagePlan(stage, "blocked", "no command configured"))
            else:
                plans.append(StagePlan(stage, "run", "no reusable stage manifest"))
            for output in stage_config.outputs:
                produced_by_selected[output] = stage
        return tuple(plans)

    def _write_run_manifest(self, stage_statuses: dict[str, str]) -> None:
        existing = self._read_run_manifest()
        created_at = existing.get("created_at") if existing else _utc_now()
        value = {
            "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
            "run_id": self.config.digest[:16],
            "config_path": str(self.config.source),
            "config_sha256": self.config.digest,
            "config_file_sha256": sha256_file(self.config.source),
            "code_sha256": orchestration_code_digest(),
            "created_at": created_at,
            "updated_at": _utc_now(),
            "stages": dict(sorted(stage_statuses.items())),
        }
        atomic_write_json(self.run_manifest_path, value)

    def run(
        self,
        *,
        from_stage: Stage | str | None = None,
        only: Stage | str | None = None,
        through: Stage | str | None = None,
        force_stages: Iterable[Stage | str] = (),
        dry_run: bool = False,
        allow_submit_training: bool = False,
    ) -> tuple[StagePlan, ...]:
        """Execute a selected plan under a per-run lock.

        ``dry_run`` is exactly the read-only plan operation.  Training can only
        cross its billing boundary when both the config and this call opt in.
        """

        initial_plan = self.plan(
            from_stage=from_stage,
            only=only,
            through=through,
            force_stages=force_stages,
        )
        if dry_run:
            return initial_plan

        selected = self._selected(from_stage=from_stage, only=only, through=through)
        forced = {Stage.parse(stage) for stage in force_stages}
        results: list[StagePlan] = []
        with RunLock(self.run_dir):
            self._check_config_identity()
            statuses: dict[str, str] = {}
            existing = self._read_run_manifest()
            if existing and isinstance(existing.get("stages"), dict):
                statuses.update(existing["stages"])
            self._write_run_manifest(statuses)

            for stage in selected:
                stage_config = self.config.stage[stage]
                inputs = self._input_digests(stage)
                code_digest = stage_code_digest(stage, self.config.workspace.root)
                manifest_path = self.stage_manifest_path(stage)
                try:
                    existing_record = load_stage_record(manifest_path)
                except ManifestError:
                    existing_record = None
                if stage not in forced and existing_record is not None and reusable(
                    existing_record, inputs, self.config.digest, code_digest=code_digest
                ):
                    statuses[stage.value] = "complete"
                    results.append(StagePlan(stage, "reuse", "manifest and artifact hashes match"))
                    continue

                # Authorization guards execution, not verification or reuse of
                # an already content-addressed artifact. This lets cost-free
                # downstream runs consume a previously authorized paid stage.
                if stage == Stage.LORA_TRAIN and not (
                    self.config.external.submit_training and allow_submit_training
                ):
                    raise PaidActionRequired(
                        "lora-train requires external.submit_training = true and "
                        "the explicit `hoot train --submit` command"
                    )
                if stage in {
                    Stage.BEATS,
                    Stage.MIRROR_GENERATE,
                } and not self.config.external.synthesis:
                    raise PaidActionRequired(
                        f"{stage.value} may call a paid synthesis service; set "
                        "external.synthesis = true explicitly"
                    )
                if stage == Stage.VALIDATE and not self.config.external.paid_validation:
                    raise PaidActionRequired(
                        "validate may call paid external validators; set "
                        "external.paid_validation = true explicitly"
                    )
                if stage == Stage.RUNTIME_BUNDLE and self.config.external.deploy:
                    # Bundling remains local. Deployment is deliberately not an
                    # implicit runner side effect even when its config gate is on.
                    raise PaidActionRequired(
                        "runtime deployment is not part of `hoot run`; install a verified bundle "
                        "with a separate explicit destination command"
                    )

                if not stage_config.command:
                    raise RunnerError(f"stage {stage.value} has no command configured")

                started_at = _utc_now()
                running = StageRecord(
                    stage=stage,
                    status="running",
                    config_sha256=self.config.digest,
                    code_sha256=code_digest,
                    inputs=inputs,
                    outputs={},
                    command=stage_config.expanded_command(self.config),
                    started_at=started_at,
                )
                running.save(manifest_path)
                statuses[stage.value] = "running"
                self._write_run_manifest(statuses)
                try:
                    self.executor(stage, stage_config, running.command)
                    outputs = self._output_digests(stage)
                except Exception as exc:
                    failed = StageRecord(
                        stage=stage,
                        status="failed",
                        config_sha256=self.config.digest,
                        code_sha256=code_digest,
                        inputs=inputs,
                        outputs={},
                        command=running.command,
                        started_at=started_at,
                        finished_at=_utc_now(),
                        error=str(exc),
                    )
                    failed.save(manifest_path)
                    statuses[stage.value] = "failed"
                    self._write_run_manifest(statuses)
                    raise

                complete = StageRecord(
                    stage=stage,
                    status="complete",
                    config_sha256=self.config.digest,
                    code_sha256=code_digest,
                    inputs=inputs,
                    outputs=outputs,
                    command=running.command,
                    started_at=started_at,
                    finished_at=_utc_now(),
                )
                complete.save(manifest_path)
                statuses[stage.value] = "complete"
                self._write_run_manifest(statuses)
                action: PlanAction = "forced" if stage in forced else "run"
                results.append(StagePlan(stage, action, "executed and verified"))
        return tuple(results)

    def status(self) -> dict[str, Any]:
        """Read current state without acquiring a writer lock."""

        run_manifest = self._read_run_manifest()
        if run_manifest is None:
            raise ManifestError(f"no run manifest found: {self.run_manifest_path}")
        stages: list[dict[str, Any]] = []
        for stage in self.config.stages:
            path = self.stage_manifest_path(stage)
            if not path.exists():
                stages.append({"stage": stage.value, "status": "planned"})
                continue
            try:
                record = StageRecord.load(path)
                status = record.status
                if status == "complete":
                    try:
                        current_inputs = self._input_digests(stage)
                        current_code = stage_code_digest(stage, self.config.workspace.root)
                        verified = reusable(
                            record,
                            current_inputs,
                            self.config.digest,
                            code_digest=current_code,
                        )
                    except (ManifestError, MissingPrerequisite, OSError):
                        verified = False
                    if not verified:
                        status = "stale"
                    elif stage == Stage.LORA_TRAIN:
                        status = "trained" if "--wait" in record.command else "submitted"
                    elif stage == Stage.VALIDATE:
                        status = "validated"
                    elif stage == Stage.RUNTIME_BUNDLE:
                        status = "bundled"
                stages.append(
                    {
                        "stage": stage.value,
                        "status": status,
                        "finished_at": record.finished_at,
                        "error": record.error,
                    }
                )
            except ManifestError as exc:
                stages.append({"stage": stage.value, "status": "stale", "error": str(exc)})
        return {"run": run_manifest, "stages": stages}

    def verify(self) -> tuple[str, ...]:
        """Verify config identity, manifest schemas, and every recorded output."""

        self._check_config_identity()
        run_manifest = self._read_run_manifest()
        if run_manifest is None:
            raise ManifestError(f"no run manifest found: {self.run_manifest_path}")
        verified: list[str] = []
        for manifest_path in sorted(self.manifest_dir.glob("*.json")):
            record = StageRecord.load(manifest_path)
            if record.config_sha256 != self.config.digest:
                raise ManifestError(f"config digest mismatch in {manifest_path}")
            if record.status == "complete":
                for output, expected in record.outputs.items():
                    actual = sha256_path(output)
                    if actual != expected:
                        raise ManifestError(
                            f"output digest mismatch for {output}: expected {expected}, got {actual}"
                        )
            verified.append(record.stage.value)
        return tuple(verified)


def load_runner_from_run_dir(run_dir: str | Path) -> HootRunner:
    """Resolve a runner from the immutable config identity in a run manifest."""

    directory = Path(run_dir).expanduser().resolve(strict=True)
    manifest_path = directory / "run-manifest.json"
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read run manifest {manifest_path}: {exc}") from exc
    config_path = value.get("config_path") if isinstance(value, dict) else None
    if not isinstance(config_path, str):
        raise ManifestError(f"run manifest {manifest_path} has no config_path")
    config = HootConfig.load(config_path)
    if config.workspace.run_dir != directory:
        raise ConfigDrift(
            f"run manifest config points at {config.workspace.run_dir}, not requested {directory}"
        )
    return HootRunner(config)
