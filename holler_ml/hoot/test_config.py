from __future__ import annotations

from pathlib import Path

import pytest

from holler_ml.hoot.config import ConfigError, HootConfig
from holler_ml.hoot.stages import DEFAULT_STAGE_ORDER, Stage


def _config_text(*, extra: str = "", output: str = "out.json") -> str:
    return f"""\
schema_version = 1
stages = ["corpus-export"]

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
submit_training = false
deploy = false
paid_validation = false

[stage.corpus-export]
command = ["{{python}}", "-c", "pass"]
inputs = ["source.txt"]
outputs = ["{output}"]
{extra}
"""


def _write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "hoot.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_example_uses_topological_default_stage_order() -> None:
    repo = Path(__file__).parents[2]
    config = HootConfig.load(repo / "hoot.example.toml")
    assert config.stages == DEFAULT_STAGE_ORDER
    assert config.stages.index(Stage.SPLIT) < config.stages.index(Stage.STYLOMETRY)
    assert config.external.submit_training is False
    assert config.external.deploy is False
    assert config.external.paid_validation is False


def test_rejects_invalid_stage_name(tmp_path: Path) -> None:
    path = _write_config(tmp_path, _config_text().replace("corpus-export", "not-a-stage", 1))
    with pytest.raises(ConfigError, match="unknown HOOT stage"):
        HootConfig.load(path)


def test_config_rejects_cli_migration_alias(tmp_path: Path) -> None:
    text = _config_text().replace('stages = ["corpus-export"]', 'stages = ["train"]')
    with pytest.raises(ConfigError, match="unknown HOOT stage"):
        HootConfig.load(_write_config(tmp_path, text))


def test_rejects_unknown_keys_at_every_level(tmp_path: Path) -> None:
    path = _write_config(tmp_path, _config_text(extra="mystery = 1"))
    with pytest.raises(ConfigError, match=r"unknown key.*mystery"):
        HootConfig.load(path)


def test_rejects_path_escape(tmp_path: Path) -> None:
    path = _write_config(tmp_path, _config_text(output="../escaped.json"))
    with pytest.raises(ConfigError, match="escapes workspace"):
        HootConfig.load(path)


@pytest.mark.parametrize(
    "protected",
    [
        "scripts/acquire_corpus.py",
        "scripts/download_corpus.sh",
        "scripts/ingest_corpus.sh",
        "scripts/epub_to_txt.py",
        "CORPUS_SELECTION.md",
        "ACQUISITION_LIST.md",
    ],
)
def test_rejects_protected_outputs(tmp_path: Path, protected: str) -> None:
    path = _write_config(tmp_path, _config_text(output=protected))
    with pytest.raises(ConfigError, match="protected path"):
        HootConfig.load(path)


def test_rejects_mutable_production_model_alias(tmp_path: Path) -> None:
    text = _config_text().replace("claude-opus-4-1-20250805", "opus", 1)
    with pytest.raises(ConfigError, match="immutable model ID"):
        HootConfig.load(_write_config(tmp_path, text))


def test_rejects_conflicting_training_parameters(tmp_path: Path) -> None:
    text = _config_text().replace("minimum_examples_per_register = 10", "minimum_examples_per_register = 11")
    with pytest.raises(ConfigError, match="minimum_examples_per_register conflicts"):
        HootConfig.load(_write_config(tmp_path, text))


def test_semantic_digest_ignores_toml_whitespace(tmp_path: Path) -> None:
    first_path = _write_config(tmp_path, _config_text())
    first = HootConfig.load(first_path)
    first_path.write_text(_config_text().replace("schema_version = 1", "schema_version=1"))
    second = HootConfig.load(first_path)
    assert first.digest == second.digest
