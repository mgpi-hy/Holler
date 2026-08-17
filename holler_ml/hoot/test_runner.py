from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from holler_ml.hoot.config import HootConfig
from holler_ml.hoot.manifest import ManifestError, StageRecord, sha256_path
from holler_ml.hoot.runner import (
    ConfigDrift,
    HootRunner,
    MissingPrerequisite,
    PaidActionRequired,
    RunLock,
    RunLocked,
    stage_code_digest,
)
from holler_ml.hoot.stages import Stage


def _write_config(tmp_path: Path, *, minimum: int = 10) -> Path:
    path = tmp_path / "hoot.toml"
    path.write_text(
        f"""\
schema_version = 1
stages = ["corpus-export", "split"]

[workspace]
root = "."
run_dir = "run"

[models]
embedding_revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
synthesis_model = "claude-opus-4-1-20250805"
beat_model = "claude-opus-4-1-20250805"
training_model = "Qwen/Qwen3.5-27B"

[registers]
minimum_examples = {minimum}

[training]
base_model = "Qwen/Qwen3.5-27B"
minimum_examples_per_register = {minimum}

[external]

[stage.corpus-export]
command = ["fake", "corpus-export"]
inputs = ["source.txt"]
outputs = ["run/corpus.json"]

[stage.split]
command = ["fake", "split"]
inputs = ["run/corpus.json", "prompt.txt", "model-lock.toml", "ids.json"]
outputs = ["run/split.jsonl"]
""",
        encoding="utf-8",
    )
    (tmp_path / "source.txt").write_text("source", encoding="utf-8")
    (tmp_path / "prompt.txt").write_text("prompt-v1", encoding="utf-8")
    (tmp_path / "model-lock.toml").write_text("revision = 'pinned'", encoding="utf-8")
    (tmp_path / "ids.json").write_text("[]", encoding="utf-8")
    return path


def _runner(tmp_path: Path, calls: list[Stage] | None = None) -> HootRunner:
    config = HootConfig.load(_write_config(tmp_path))
    calls = calls if calls is not None else []

    def execute(stage: Stage, stage_config, _command: tuple[str, ...]) -> None:
        calls.append(stage)
        payload = "|".join(path.read_text() for path in stage_config.inputs)
        for output in stage_config.outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(f"{stage.value}:{payload}", encoding="utf-8")

    return HootRunner(config, executor=execute)


def test_verified_resume_skips_unchanged_stages(tmp_path: Path) -> None:
    calls: list[Stage] = []
    runner = _runner(tmp_path, calls)
    first = runner.run()
    assert [item.action for item in first] == ["run", "run"]
    assert calls == [Stage.CORPUS_EXPORT, Stage.SPLIT]
    first_manifests = {
        path.name: path.read_bytes() for path in runner.manifest_dir.glob("*.json")
    }

    assert [item.action for item in runner.plan()] == ["reuse", "reuse"]
    second = runner.run()
    assert [item.action for item in second] == ["reuse", "reuse"]
    assert calls == [Stage.CORPUS_EXPORT, Stage.SPLIT]
    assert first_manifests == {
        path.name: path.read_bytes() for path in runner.manifest_dir.glob("*.json")
    }


def test_changed_corpus_and_prompt_make_dependent_stages_stale(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.run()
    (tmp_path / "source.txt").write_text("changed")
    plan = runner.plan()
    assert plan[0].action == "stale"
    # Split's recorded direct input has not changed until corpus-export reruns.
    assert plan[1].action == "reuse"

    (tmp_path / "prompt.txt").write_text("prompt-v2")
    assert runner.plan()[1].action == "stale"


def test_changed_model_lock_makes_consumer_stale(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.run()
    (tmp_path / "model-lock.toml").write_text("revision = 'different'")
    assert runner.plan()[1].action == "stale"


def test_changed_stage_code_digest_makes_output_stale(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.run()
    with patch("holler_ml.hoot.runner.stage_code_digest", return_value="0" * 64):
        assert [item.action for item in runner.plan()] == ["stale", "stale"]


def test_missing_ids_file_is_an_exact_blocker(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "corpus.json").write_text("verified fixture")
    (tmp_path / "ids.json").unlink()
    plan = runner.plan(only=Stage.SPLIT)
    assert plan[0].action == "blocked"
    assert str(tmp_path / "ids.json") in plan[0].reason


def test_corrupt_or_missing_output_is_never_reused(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.run()
    output = tmp_path / "run" / "split.jsonl"
    output.write_text("corrupt")
    assert runner.plan()[1].action == "stale"
    output.unlink()
    assert runner.plan()[1].action == "stale"


def test_missing_prerequisite_names_exact_artifact(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "corpus.json").write_text("verified fixture")
    (tmp_path / "prompt.txt").unlink()
    plan = runner.plan(only=Stage.SPLIT)
    assert plan[0].action == "blocked"
    assert str(tmp_path / "prompt.txt") in plan[0].reason
    with pytest.raises(MissingPrerequisite, match="prompt.txt"):
        runner.run(only=Stage.SPLIT)


def test_dry_run_produces_no_mutations(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    assert not runner.run_dir.exists()
    runner.run(dry_run=True)
    assert not runner.run_dir.exists()


def test_config_drift_refuses_resume_in_same_run_dir(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.run()
    changed_config = HootConfig.load(_write_config(tmp_path, minimum=11))
    with pytest.raises(ConfigDrift, match="config drift"):
        HootRunner(changed_config).plan()


def test_second_writer_is_refused(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    with RunLock(runner.run_dir):
        with pytest.raises(RunLocked, match="another writer"):
            runner.run()


def test_verify_detects_post_run_corruption(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.run()
    assert runner.verify() == ("corpus-export", "split")
    (tmp_path / "run" / "corpus.json").write_text("tampered")
    with pytest.raises(ManifestError, match="output digest mismatch"):
        runner.verify()


def test_status_reports_paid_lifecycle_and_marks_corrupt_output_stale(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "hoot.toml"
    config_path.write_text(
        """\
schema_version = 1
stages = ["lora-train", "validate", "runtime-bundle"]

[workspace]
root = "."
run_dir = "run"

[models]
embedding_revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
synthesis_model = "claude-opus-4-1-20250805"
beat_model = "claude-opus-4-1-20250805"
training_model = "Qwen/Qwen3.5-27B"

[registers]
minimum_examples = 1

[training]
base_model = "Qwen/Qwen3.5-27B"
minimum_examples_per_register = 1

[external]
submit_training = true
paid_validation = true

[stage.lora-train]
command = ["fake", "train", "--wait"]
inputs = ["dataset.json"]
outputs = ["run/adapters.ron"]

[stage.validate]
command = ["fake", "validate"]
inputs = ["run/adapters.ron"]
outputs = ["run/validation/report.json"]

[stage.runtime-bundle]
command = ["fake", "bundle"]
inputs = ["run/validation/report.json"]
outputs = ["run/runtime-bundle/bundle-manifest.json"]
""",
        encoding="utf-8",
    )
    (tmp_path / "dataset.json").write_text("{}", encoding="utf-8")
    config = HootConfig.load(config_path)

    def execute(_stage: Stage, stage_config, _command: tuple[str, ...]) -> None:
        for output in stage_config.outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("verified", encoding="utf-8")

    runner = HootRunner(config, executor=execute)
    runner.run(allow_submit_training=True)
    statuses = {row["stage"]: row["status"] for row in runner.status()["stages"]}
    assert statuses == {
        "lora-train": "trained",
        "validate": "validated",
        "runtime-bundle": "bundled",
    }

    (tmp_path / "run/runtime-bundle/bundle-manifest.json").write_text(
        "corrupt", encoding="utf-8"
    )
    stale = {row["stage"]: row["status"] for row in runner.status()["stages"]}
    assert stale["runtime-bundle"] == "stale"


def test_stage_selection_rejects_invalid_combinations(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    with pytest.raises(ValueError, match="only one"):
        runner.plan(from_stage=Stage.CORPUS_EXPORT, only=Stage.SPLIT)
    with pytest.raises(ValueError, match="not enabled"):
        runner.plan(only=Stage.EMBEDDING)


def test_failed_stage_records_failure_without_complete_output(tmp_path: Path) -> None:
    config = HootConfig.load(_write_config(tmp_path))

    def fail(*_args: object) -> None:
        raise RuntimeError("injected failure")

    runner = HootRunner(config, executor=fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        runner.run(only=Stage.CORPUS_EXPORT)
    record = json.loads(runner.stage_manifest_path(Stage.CORPUS_EXPORT).read_text())
    assert record["status"] == "failed"
    assert record["outputs"] == {}


def test_paid_gate_applies_to_execution_but_not_verified_reuse(tmp_path: Path) -> None:
    config_path = tmp_path / "hoot.toml"
    config_path.write_text(
        """\
schema_version = 1
stages = ["beats"]

[workspace]
root = "."
run_dir = "run"

[models]
embedding_revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
synthesis_model = "claude-opus-4-1-20250805"
beat_model = "claude-opus-4-1-20250805"
training_model = "Qwen/Qwen3.5-27B"

[registers]
minimum_examples = 10

[training]
base_model = "Qwen/Qwen3.5-27B"
minimum_examples_per_register = 10

[external]
synthesis = false

[stage.beats]
command = ["must-not-run"]
inputs = ["source.json"]
outputs = ["run/beats/manifest.json"]
""",
        encoding="utf-8",
    )
    source = tmp_path / "source.json"
    source.write_text("[]", encoding="utf-8")
    config = HootConfig.load(config_path)
    calls: list[Stage] = []
    runner = HootRunner(config, executor=lambda stage, *_args: calls.append(stage))

    with pytest.raises(PaidActionRequired, match="paid synthesis"):
        runner.run(only=Stage.BEATS)

    output = tmp_path / "run/beats/manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("verified", encoding="utf-8")
    StageRecord(
        stage=Stage.BEATS,
        status="complete",
        config_sha256=config.digest,
        code_sha256=stage_code_digest(Stage.BEATS, config.workspace.root),
        inputs={str(source): sha256_path(source)},
        outputs={str(output): sha256_path(output)},
        command=("must-not-run",),
        started_at="2026-08-17T00:00:00Z",
        finished_at="2026-08-17T00:00:01Z",
    ).save(runner.stage_manifest_path(Stage.BEATS))

    result = runner.run(only=Stage.BEATS)
    assert result[0].action == "reuse"
    assert calls == []
