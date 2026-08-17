"""Strict, versioned TOML configuration for HOOT."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from holler_ml.hoot.stages import DEFAULT_STAGE_ORDER, Stage, validate_stage_order

CONFIG_SCHEMA_VERSION = 1

PROTECTED_REPOSITORY_PATHS = frozenset(
    {
        "scripts/acquire_corpus.py",
        "scripts/download_corpus.sh",
        "scripts/ingest_corpus.sh",
        "scripts/epub_to_txt.py",
        "CORPUS_SELECTION.md",
        "ACQUISITION_LIST.md",
    }
)

_TOP_LEVEL_KEYS = {
    "schema_version",
    "workspace",
    "stages",
    "models",
    "registers",
    "training",
    "external",
    "stage",
}
_WORKSPACE_KEYS = {"root", "run_dir"}
_MODEL_KEYS = {
    "embedding_id",
    "embedding_revision",
    "synthesis_model",
    "beat_model",
    "training_model",
}
_REGISTER_KEYS = {"minimum_examples"}
_TRAINING_KEYS = {
    "base_model",
    "minimum_examples_per_register",
    "rank",
    "alpha",
    "epochs",
    "learning_rate",
    "dataset_manifest",
}
_EXTERNAL_KEYS = {
    "synthesis",
    "submit_training",
    "deploy",
    "paid_validation",
}
_STAGE_KEYS = {"command", "inputs", "outputs", "timeout_seconds"}
_MUTABLE_MODEL_ALIASES = {
    "opus",
    "sonnet",
    "haiku",
    "latest",
    "main",
    "default",
}


class ConfigError(ValueError):
    """A configuration is unsafe, ambiguous, or incompatible."""


def _strict_stage(value: str) -> Stage:
    try:
        return Stage(value)
    except ValueError as exc:
        choices = ", ".join(stage.value for stage in Stage)
        raise ConfigError(f"unknown HOOT stage {value!r}; choose one of: {choices}") from exc


def _reject_unknown(table: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"unknown key(s) in {label}: {', '.join(unknown)}")


def _expect_table(value: Any, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a TOML table")
    return value


def _expect_bool(table: dict[str, Any], key: str, default: bool = False) -> bool:
    value = table.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{key} must be true or false")
    return value


def _expect_int(table: dict[str, Any], key: str, default: int, *, minimum: int = 1) -> int:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{key} must be an integer >= {minimum}")
    return value


def _expect_number(table: dict[str, Any], key: str, default: float) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"{key} must be a positive number")
    return float(value)


def _contains_mutable_alias(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in _MUTABLE_MODEL_ALIASES:
        return True
    tokens = {token for token in re.split(r"[/_:.-]+", normalized) if token}
    if tokens & {"latest", "main", "default"}:
        return True
    # Anthropic's convenience aliases omit the dated snapshot suffix.
    if normalized.startswith("claude-") and re.search(r"-\d{8}$", normalized) is None:
        return True
    return normalized.endswith(("-latest", "/main", ":latest"))


def _resolve_inside(workspace: Path, value: str, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} must be a nonempty path string")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = workspace / candidate
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(workspace)
    except ValueError as exc:
        raise ConfigError(f"{label} escapes workspace {workspace}: {value}") from exc
    return resolved


@dataclass(frozen=True)
class WorkspaceConfig:
    root: Path
    run_dir: Path


@dataclass(frozen=True)
class ModelConfig:
    embedding_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    synthesis_model: str = "claude-opus-4-1-20250805"
    beat_model: str = "claude-opus-4-1-20250805"
    training_model: str = "Qwen/Qwen3.5-27B"


@dataclass(frozen=True)
class RegisterConfig:
    minimum_examples: int = 10


@dataclass(frozen=True)
class TrainingConfig:
    base_model: str = "Qwen/Qwen3.5-27B"
    minimum_examples_per_register: int = 10
    rank: int = 32
    alpha: int = 64
    epochs: int = 3
    learning_rate: float = 2e-4
    dataset_manifest: Path | None = None


@dataclass(frozen=True)
class ExternalConfig:
    synthesis: bool = False
    submit_training: bool = False
    deploy: bool = False
    paid_validation: bool = False


@dataclass(frozen=True)
class StageConfig:
    command: tuple[str, ...] = ()
    inputs: tuple[Path, ...] = ()
    outputs: tuple[Path, ...] = ()
    timeout_seconds: int | None = None

    def expanded_command(self, config: HootConfig) -> tuple[str, ...]:
        substitutions = {
            "{python}": sys.executable,
            "{workspace}": str(config.workspace.root),
            "{run_dir}": str(config.workspace.run_dir),
        }
        expanded = []
        for argument in self.command:
            for marker, replacement in substitutions.items():
                argument = argument.replace(marker, replacement)
            if "{" in argument or "}" in argument:
                raise ConfigError(f"unknown command placeholder in {argument!r}")
            expanded.append(argument)
        return tuple(expanded)


@dataclass(frozen=True)
class HootConfig:
    source: Path
    schema_version: int
    workspace: WorkspaceConfig
    stages: tuple[Stage, ...] = DEFAULT_STAGE_ORDER
    models: ModelConfig = field(default_factory=ModelConfig)
    registers: RegisterConfig = field(default_factory=RegisterConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    external: ExternalConfig = field(default_factory=ExternalConfig)
    stage: dict[Stage, StageConfig] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> HootConfig:
        source = Path(path).expanduser().resolve(strict=True)
        try:
            raw = tomllib.loads(source.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"invalid TOML in {source}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError("configuration root must be a TOML table")
        _reject_unknown(raw, _TOP_LEVEL_KEYS, "configuration")

        schema_version = raw.get("schema_version")
        if schema_version != CONFIG_SCHEMA_VERSION:
            raise ConfigError(
                f"schema_version must be {CONFIG_SCHEMA_VERSION}, got {schema_version!r}"
            )

        workspace_raw = _expect_table(raw.get("workspace"), "workspace")
        _reject_unknown(workspace_raw, _WORKSPACE_KEYS, "workspace")
        root_value = workspace_raw.get("root", ".")
        if not isinstance(root_value, str) or not root_value.strip():
            raise ConfigError("workspace.root must be a nonempty path string")
        candidate_root = Path(root_value).expanduser()
        if not candidate_root.is_absolute():
            candidate_root = source.parent / candidate_root
        root = candidate_root.resolve(strict=False)
        # A config may live below its workspace (for example tests/fixtures), but
        # must never point at an unrelated sibling or parent tree.
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ConfigError(f"configuration {source} is outside workspace {root}") from exc
        run_dir = _resolve_inside(
            root, workspace_raw.get("run_dir", ".hoot/runs/default"), "workspace.run_dir"
        )

        stages_raw = raw.get("stages", [stage.value for stage in DEFAULT_STAGE_ORDER])
        if not isinstance(stages_raw, list) or not all(isinstance(item, str) for item in stages_raw):
            raise ConfigError("stages must be an array of stage names")
        try:
            stages = tuple(_strict_stage(item) for item in stages_raw)
            validate_stage_order(stages)
        except (ConfigError, ValueError) as exc:
            raise ConfigError(str(exc)) from exc

        models_raw = _expect_table(raw.get("models"), "models")
        _reject_unknown(models_raw, _MODEL_KEYS, "models")
        models = ModelConfig(**models_raw)
        if not re.fullmatch(r"[0-9a-f]{40,64}", models.embedding_revision):
            raise ConfigError("models.embedding_revision must be an immutable 40-64 hex revision")
        for field_name in ("synthesis_model", "beat_model"):
            model = getattr(models, field_name)
            if not isinstance(model, str) or _contains_mutable_alias(model):
                raise ConfigError(f"models.{field_name} must be an exact immutable model ID")

        registers_raw = _expect_table(raw.get("registers"), "registers")
        _reject_unknown(registers_raw, _REGISTER_KEYS, "registers")
        registers = RegisterConfig(
            minimum_examples=_expect_int(registers_raw, "minimum_examples", 10)
        )

        training_raw = _expect_table(raw.get("training"), "training")
        _reject_unknown(training_raw, _TRAINING_KEYS, "training")
        dataset_manifest_value = training_raw.get("dataset_manifest")
        dataset_manifest = (
            _resolve_inside(root, dataset_manifest_value, "training.dataset_manifest")
            if dataset_manifest_value is not None
            else None
        )
        training = TrainingConfig(
            base_model=training_raw.get("base_model", ModelConfig.training_model),
            minimum_examples_per_register=_expect_int(
                training_raw, "minimum_examples_per_register", 10
            ),
            rank=_expect_int(training_raw, "rank", 32),
            alpha=_expect_int(training_raw, "alpha", 64),
            epochs=_expect_int(training_raw, "epochs", 3),
            learning_rate=_expect_number(training_raw, "learning_rate", 2e-4),
            dataset_manifest=dataset_manifest,
        )
        if training.base_model != models.training_model:
            raise ConfigError(
                "training.base_model conflicts with models.training_model "
                f"({training.base_model!r} != {models.training_model!r})"
            )
        if training.minimum_examples_per_register != registers.minimum_examples:
            raise ConfigError(
                "training.minimum_examples_per_register conflicts with "
                "registers.minimum_examples"
            )

        external_raw = _expect_table(raw.get("external"), "external")
        _reject_unknown(external_raw, _EXTERNAL_KEYS, "external")
        external = ExternalConfig(
            synthesis=_expect_bool(external_raw, "synthesis"),
            submit_training=_expect_bool(external_raw, "submit_training"),
            deploy=_expect_bool(external_raw, "deploy"),
            paid_validation=_expect_bool(external_raw, "paid_validation"),
        )

        stage_raw = _expect_table(raw.get("stage"), "stage")
        stage_configs: dict[Stage, StageConfig] = {}
        for stage_name, value in stage_raw.items():
            stage = _strict_stage(stage_name)
            table = _expect_table(value, f"stage.{stage_name}")
            _reject_unknown(table, _STAGE_KEYS, f"stage.{stage_name}")
            command = table.get("command", [])
            inputs = table.get("inputs", [])
            outputs = table.get("outputs", [])
            if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
                raise ConfigError(f"stage.{stage_name}.command must be an array of strings")
            if not isinstance(inputs, list) or not all(isinstance(item, str) for item in inputs):
                raise ConfigError(f"stage.{stage_name}.inputs must be an array of paths")
            if not isinstance(outputs, list) or not all(isinstance(item, str) for item in outputs):
                raise ConfigError(f"stage.{stage_name}.outputs must be an array of paths")
            timeout = table.get("timeout_seconds")
            if timeout is not None and (
                isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1
            ):
                raise ConfigError(f"stage.{stage_name}.timeout_seconds must be an integer >= 1")
            resolved_inputs = tuple(
                _resolve_inside(root, item, f"stage.{stage_name}.inputs") for item in inputs
            )
            resolved_outputs = tuple(
                _resolve_inside(root, item, f"stage.{stage_name}.outputs") for item in outputs
            )
            for output in resolved_outputs:
                relative = output.relative_to(root).as_posix()
                if relative in PROTECTED_REPOSITORY_PATHS:
                    raise ConfigError(f"stage {stage.value} may not overwrite protected path {relative}")
            stage_configs[stage] = StageConfig(
                command=tuple(command),
                inputs=resolved_inputs,
                outputs=resolved_outputs,
                timeout_seconds=timeout,
            )

        missing = [stage.value for stage in stages if stage not in stage_configs]
        if missing:
            raise ConfigError(f"missing stage configuration(s): {', '.join(missing)}")

        config = cls(
            source=source,
            schema_version=schema_version,
            workspace=WorkspaceConfig(root=root, run_dir=run_dir),
            stages=stages,
            models=models,
            registers=registers,
            training=training,
            external=external,
            stage=stage_configs,
        )
        # Validate placeholders without running anything.
        for stage in stages:
            config.stage[stage].expanded_command(config)
        return config

    def canonical_dict(self) -> dict[str, Any]:
        """Return the semantic configuration used for content addressing."""

        def relative(path: Path | None) -> str | None:
            if path is None:
                return None
            return path.relative_to(self.workspace.root).as_posix()

        return {
            "schema_version": self.schema_version,
            "workspace": {"run_dir": relative(self.workspace.run_dir)},
            "stages": [stage.value for stage in self.stages],
            "models": self.models.__dict__,
            "registers": self.registers.__dict__,
            "training": {
                **self.training.__dict__,
                "dataset_manifest": relative(self.training.dataset_manifest),
            },
            "external": self.external.__dict__,
            "stage": {
                stage.value: {
                    "command": list(config.command),
                    "inputs": [relative(path) for path in config.inputs],
                    "outputs": [relative(path) for path in config.outputs],
                    "timeout_seconds": config.timeout_seconds,
                }
                for stage, config in sorted(self.stage.items(), key=lambda item: item[0].value)
            },
        }

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
