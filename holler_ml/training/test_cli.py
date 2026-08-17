from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from holler_ml.training.__main__ import main
from holler_ml.training.schema import load_pair_documents


def _split_row(paragraph_id: str, work_id: str, text: str) -> dict:
    return {
        "schema_version": 1,
        "paragraph_id": paragraph_id,
        "work_id": work_id,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def test_split_cli_is_atomic_and_independent_of_input_order(tmp_path: Path) -> None:
    rows = [
        _split_row("p-2", "work-2", "A distinct second paragraph for splitting."),
        _split_row("p-1", "work-1", "A distinct first paragraph for splitting."),
    ]
    input_path = tmp_path / "corpus.json"
    output_path = tmp_path / "split.jsonl"
    input_path.write_text(json.dumps(rows), encoding="utf-8")
    assert main(["split", str(input_path), str(output_path), "--seed", "fixture-seed"]) == 0
    first = output_path.read_bytes()
    input_path.write_text(json.dumps(list(reversed(rows))), encoding="utf-8")
    assert main(["split", str(input_path), str(output_path), "--seed", "fixture-seed"]) == 0
    assert output_path.read_bytes() == first


def test_split_cli_rejects_hash_mismatch_without_replacing_output(tmp_path: Path) -> None:
    input_path = tmp_path / "corpus.json"
    output_path = tmp_path / "split.jsonl"
    row = _split_row("p-1", "work-1", "Original text")
    row["text"] = "Tampered text"
    input_path.write_text(json.dumps([row]), encoding="utf-8")
    output_path.write_bytes(b"previous-output\n")
    assert main(["split", str(input_path), str(output_path)]) == 1
    assert output_path.read_bytes() == b"previous-output\n"


def test_validate_dry_run_is_read_only(record_factory, run_factory, tmp_path: Path) -> None:
    pair = record_factory()
    run = run_factory(tmp_path, [pair])
    pair_path = run / "mirrors" / "pairs" / f"{pair[0]['pair_id']}.json"
    before = pair_path.read_bytes()
    assert (
        main(
            [
                "validate",
                "--run",
                str(run),
                "--no-semantic",
                "--dry-run",
            ]
        )
        == 0
    )
    assert pair_path.read_bytes() == before


def test_cli_validate_then_assemble_without_network(
    record_factory, run_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from holler_ml.stylometry import analyzer

    run = run_factory(tmp_path, [record_factory()])
    profile_path = tmp_path / "register_profiles.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "artifact": "hoot.register-profiles",
                "profiles": {
                    "spare": {
                        "name": "spare",
                        "targets": {
                            name: {"min": 0.0, "max": 1.0}
                            for name in analyzer.FEATURE_NAMES
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    vectors = iter(
        [
            [2.0] * len(analyzer.FEATURE_NAMES),
            [0.5] * len(analyzer.FEATURE_NAMES),
        ]
    )
    monkeypatch.setattr(analyzer, "analyze_paragraph", lambda _text: next(vectors))
    assert (
        main(
            [
                "validate",
                "--run",
                str(run),
                "--no-semantic",
                "--register-profiles",
                str(profile_path),
            ]
        )
        == 0
    )
    assert load_pair_documents(run)[0].record["disposition"] == "accepted"
    assert (
        main(
            [
                "assemble",
                "--run",
                str(run),
                "--minimum-examples",
                "1",
                "--strict",
            ]
        )
        == 0
    )
    manifest = json.loads((run / "datasets" / "manifest.json").read_text())
    assert manifest["counts"]["accepted_pairs"] == 1
