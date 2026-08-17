"""Durable, content-addressed manifests for HOOT stage execution."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from holler_ml.hoot.stages import Stage

MANIFEST_SCHEMA_VERSION = 1
StageStatus = Literal[
    "planned",
    "running",
    "complete",
    "stale",
    "failed",
    "submitted",
    "trained",
    "validated",
    "bundled",
]
_VALID_STATUSES = {
    "planned",
    "running",
    "complete",
    "stale",
    "failed",
    "submitted",
    "trained",
    "validated",
    "bundled",
}


class ManifestError(ValueError):
    """A manifest is malformed or cannot be verified."""


def sha256_file(path: str | Path) -> str:
    """Hash one regular file without following an implicit fallback."""

    candidate = Path(path)
    if not candidate.is_file():
        raise FileNotFoundError(f"required file is missing: {candidate}")
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_path(path: str | Path) -> str:
    """Hash a file or a directory tree in a stable, path-sensitive order."""

    candidate = Path(path)
    if candidate.is_file():
        return sha256_file(candidate)
    if not candidate.is_dir():
        raise FileNotFoundError(f"required artifact is missing: {candidate}")
    digest = hashlib.sha256()
    for child in sorted(item for item in candidate.rglob("*") if item.is_file()):
        relative = child.relative_to(candidate).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        child_digest = bytes.fromhex(sha256_file(child))
        digest.update(child_digest)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Write canonical JSON through a synced sibling and atomic replacement."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


@dataclass(frozen=True)
class StageRecord:
    stage: Stage
    status: StageStatus
    config_sha256: str
    code_sha256: str
    inputs: dict[str, str]
    outputs: dict[str, str]
    command: tuple[str, ...] = ()
    schema_version: int = MANIFEST_SCHEMA_VERSION
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ManifestError(
                f"stage manifest schema must be {MANIFEST_SCHEMA_VERSION}, "
                f"got {self.schema_version}"
            )
        if self.status not in _VALID_STATUSES:
            raise ManifestError(f"invalid stage status: {self.status}")
        for label, value in (
            ("config_sha256", self.config_sha256),
            ("code_sha256", self.code_sha256),
        ):
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise ManifestError(f"{label} must be a lowercase SHA-256 digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "stage": self.stage.value,
            "status": self.status,
            "config_sha256": self.config_sha256,
            "code_sha256": self.code_sha256,
            "inputs": dict(sorted(self.inputs.items())),
            "outputs": dict(sorted(self.outputs.items())),
            "command": list(self.command),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> StageRecord:
        required = {
            "schema_version",
            "stage",
            "status",
            "config_sha256",
            "code_sha256",
            "inputs",
            "outputs",
        }
        missing = sorted(required - set(value))
        unknown = sorted(
            set(value)
            - required
            - {"command", "started_at", "finished_at", "error", "metadata"}
        )
        if missing:
            raise ManifestError(f"stage manifest is missing: {', '.join(missing)}")
        if unknown:
            raise ManifestError(f"stage manifest has unknown keys: {', '.join(unknown)}")
        try:
            stage = Stage.parse(value["stage"])
        except (TypeError, ValueError) as exc:
            raise ManifestError(str(exc)) from exc
        inputs = value["inputs"]
        outputs = value["outputs"]
        if not isinstance(inputs, dict) or not all(
            isinstance(key, str) and isinstance(item, str) for key, item in inputs.items()
        ):
            raise ManifestError("stage manifest inputs must be a string map")
        if not isinstance(outputs, dict) or not all(
            isinstance(key, str) and isinstance(item, str) for key, item in outputs.items()
        ):
            raise ManifestError("stage manifest outputs must be a string map")
        command = value.get("command", [])
        if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
            raise ManifestError("stage manifest command must be an array of strings")
        return cls(
            schema_version=value["schema_version"],
            stage=stage,
            status=value["status"],
            config_sha256=value["config_sha256"],
            code_sha256=value["code_sha256"],
            inputs=dict(inputs),
            outputs=dict(outputs),
            command=tuple(command),
            started_at=value.get("started_at"),
            finished_at=value.get("finished_at"),
            error=value.get("error"),
            metadata=value.get("metadata", {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> StageRecord:
        candidate = Path(path)
        try:
            value = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestError(f"cannot read stage manifest {candidate}: {exc}") from exc
        if not isinstance(value, dict):
            raise ManifestError(f"stage manifest {candidate} must contain an object")
        return cls.from_dict(value)

    def save(self, path: str | Path) -> None:
        atomic_write_json(path, self.to_dict())


def reusable(
    stage: StageRecord,
    inputs: dict[str, str],
    config_digest: str,
    *,
    code_digest: str | None = None,
    schema_version: int = MANIFEST_SCHEMA_VERSION,
) -> bool:
    """Return true only when a completed stage and all outputs still verify."""

    if not (
        stage.schema_version == schema_version
        and stage.status == "complete"
        and stage.config_sha256 == config_digest
        and stage.inputs == inputs
        and (code_digest is None or stage.code_sha256 == code_digest)
    ):
        return False
    try:
        return all(sha256_path(path) == digest for path, digest in stage.outputs.items())
    except (FileNotFoundError, OSError):
        return False


def load_stage_record(path: str | Path) -> StageRecord | None:
    candidate = Path(path)
    if not candidate.exists():
        return None
    return StageRecord.load(candidate)
