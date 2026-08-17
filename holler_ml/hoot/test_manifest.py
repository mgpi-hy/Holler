from __future__ import annotations

import json
from pathlib import Path

import pytest

from holler_ml.hoot.manifest import (
    StageRecord,
    atomic_write_json,
    reusable,
    sha256_file,
    sha256_path,
)
from holler_ml.hoot.stages import Stage

_DIGEST = "0" * 64


def test_sha256_path_covers_names_and_contents(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a").write_text("one")
    before = sha256_path(tree)
    (tree / "a").write_text("two")
    assert sha256_path(tree) != before
    (tree / "a").rename(tree / "b")
    renamed = sha256_path(tree)
    (tree / "b").rename(tree / "a")
    assert sha256_path(tree) != renamed


def test_atomic_write_preserves_old_manifest_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "manifest.json"
    atomic_write_json(destination, {"version": 1})

    def fail_replace(*_: object) -> None:
        raise OSError("injected crash")

    monkeypatch.setattr("holler_ml.hoot.manifest.os.replace", fail_replace)
    with pytest.raises(OSError, match="injected crash"):
        atomic_write_json(destination, {"version": 2})
    assert json.loads(destination.read_text()) == {"version": 1}
    assert not list(tmp_path.glob("*.tmp"))


def test_reusable_requires_input_config_code_and_output_hashes(tmp_path: Path) -> None:
    output = tmp_path / "output.json"
    output.write_text("ok")
    inputs = {str(tmp_path / "input.json"): "1" * 64}
    record = StageRecord(
        stage=Stage.STYLOMETRY,
        status="complete",
        config_sha256="2" * 64,
        code_sha256="3" * 64,
        inputs=inputs,
        outputs={str(output): sha256_file(output)},
    )
    assert reusable(record, inputs, "2" * 64, code_digest="3" * 64)
    assert not reusable(record, {**inputs, "new": _DIGEST}, "2" * 64, code_digest="3" * 64)
    assert not reusable(record, inputs, "4" * 64, code_digest="3" * 64)
    assert not reusable(record, inputs, "2" * 64, code_digest="4" * 64)
    output.write_text("corrupt")
    assert not reusable(record, inputs, "2" * 64, code_digest="3" * 64)


def test_stage_record_round_trip_is_canonical(tmp_path: Path) -> None:
    record = StageRecord(
        stage=Stage.SPLIT,
        status="complete",
        config_sha256="a" * 64,
        code_sha256="b" * 64,
        inputs={"z": "c" * 64, "a": "d" * 64},
        outputs={},
    )
    path = tmp_path / "record.json"
    record.save(path)
    first = path.read_bytes()
    assert StageRecord.load(path) == record
    record.save(path)
    assert path.read_bytes() == first
