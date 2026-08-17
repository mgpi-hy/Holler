from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from holler_ml.hoot.__main__ import main
from holler_ml.hoot.config import HootConfig
from holler_ml.hoot.manifest import atomic_write_json


def _training_config(tmp_path: Path, *, include_jsonl: bool = True, submit: bool = True) -> Path:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text('{"messages": []}\n', encoding="utf-8")
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    manifest = tmp_path / "dataset-manifest.json"
    files = [{"path": dataset.name, "sha256": digest}] if include_jsonl else []
    manifest.write_text(json.dumps({"schema_version": 1, "files": files}), encoding="utf-8")
    helper = tmp_path / "write_adapter.py"
    helper.write_text(
        "from pathlib import Path; Path('run/adapters.ron').write_text('()')\n",
        encoding="utf-8",
    )
    config = tmp_path / "hoot.toml"
    config.write_text(
        f"""\
schema_version = 1
stages = ["lora-train"]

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
dataset_manifest = "dataset-manifest.json"

[external]
submit_training = {str(submit).lower()}

[stage.lora-train]
command = ["{{python}}", "write_adapter.py"]
inputs = ["dataset-manifest.json"]
outputs = ["run/adapters.ron"]
""",
        encoding="utf-8",
    )
    loaded = HootConfig.load(config)
    (tmp_path / "run").mkdir()
    atomic_write_json(
        tmp_path / "run" / "run-manifest.json",
        {
            "schema_version": 1,
            "config_path": str(config),
            "config_sha256": loaded.digest,
            "created_at": "2026-08-17T00:00:00Z",
            "stages": {},
        },
    )
    return config


def test_bad_stage_name_exits_two(tmp_path: Path) -> None:
    config = _training_config(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(["plan", "--config", str(config), "--only", "bad-stage"])
    assert error.value.code == 2


def test_train_requires_submit_before_reading_run() -> None:
    with pytest.raises(SystemExit) as error:
        main(["train", "--run", "/definitely/missing"])
    assert error.value.code == 2


def test_training_fails_closed_without_verified_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _training_config(tmp_path, include_jsonl=False)
    assert main(["train", "--run", str(tmp_path / "run"), "--submit"]) == 1
    assert "no verified training JSONL" in capsys.readouterr().err
    assert not (tmp_path / "run" / "adapters.ron").exists()


def test_only_training_uses_verified_manifest_without_upstream_corpus(
    tmp_path: Path,
) -> None:
    _training_config(tmp_path)
    assert not (tmp_path / "corpus").exists()
    assert main(["train", "--run", str(tmp_path / "run"), "--submit"]) == 0
    assert (tmp_path / "run" / "adapters.ron").read_text() == "()"


def test_training_requires_config_and_command_opt_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _training_config(tmp_path, submit=False)
    assert main(["train", "--run", str(tmp_path / "run"), "--submit"]) == 1
    assert "external.submit_training = true" in capsys.readouterr().err


def test_plan_is_read_only_for_fixture(tmp_path: Path) -> None:
    source_fixture = Path(__file__).parents[2] / "tests/fixtures/hoot"
    fixture = (source_fixture / "hoot-test.toml").read_text(encoding="utf-8")
    (tmp_path / "source.txt").write_text("source", encoding="utf-8")
    (tmp_path / "write_artifact.py").write_text("raise AssertionError('must not execute')\n")
    config = tmp_path / "hoot-test.toml"
    config.write_text(fixture, encoding="utf-8")
    assert main(["plan", "--config", str(config)]) == 0
    assert not (tmp_path / "run-output").exists()
