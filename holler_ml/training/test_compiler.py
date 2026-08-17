from __future__ import annotations

import json
from pathlib import Path

import pytest

from holler_ml.training.compiler import (
    CompilerConfig,
    CompilerError,
    assemble_run,
    verify_dataset_manifest,
)
from holler_ml.training.revision_contract import training_messages_with_description
from holler_ml.training.schema import SchemaError


def _all_output_bytes(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(item for item in directory.rglob("*") if item.is_file())
    }


def test_assembly_is_deterministic_and_matches_inference_envelope(
    record_factory, run_factory, tmp_path: Path
) -> None:
    train = record_factory(accepted=True)
    validation = record_factory(
        accepted=True,
        paragraph_id="paragraph-2",
        work_id="work-2",
        component_id="component-2",
        split="validation",
        variant=1,
        input_text=(
            "After midnight, Bob heard Alice say, “Bring 42 candles to the old station.” "
            "Rain ran down the dark platform windows."
        ),
        target_text=(
            "Alice met Bob after midnight and repeated, “Bring 42 candles to the old station.”"
        ),
    )
    test = record_factory(
        accepted=True,
        paragraph_id="paragraph-3",
        work_id="work-3",
        component_id="component-3",
        split="test",
        variant=2,
        input_text=(
            "Dawn silvered the rails as Alice and Bob counted 42 candles beneath the station clock."
        ),
        target_text="At dawn, Alice and Bob counted 42 candles while rain silvered the station.",
    )
    run = run_factory(tmp_path, [test, train, validation])
    summary = assemble_run(run, CompilerConfig(minimum_examples_per_register=1), strict=True)
    first = _all_output_bytes(summary.output_dir)
    second_summary = assemble_run(run, CompilerConfig(minimum_examples_per_register=1), strict=True)
    assert _all_output_bytes(second_summary.output_dir) == first

    train_path = summary.output_dir / "register-spare" / "train.jsonl"
    train_row = json.loads(train_path.read_text(encoding="utf-8"))
    assert train_row == {
        "messages": training_messages_with_description(
            "spare",
            "Fixture register",
            train[0]["input_text"],
            train[0]["target_text"],
        )
    }
    assert train_row["messages"][1]["content"] == train[0]["input_text"]
    assert train_row["messages"][2]["content"] == train[0]["target_text"]
    assert train_row["messages"][2]["content"] != train[0]["input_text"]

    sidecar = json.loads((summary.output_dir / "register-spare" / "manifest.json").read_text())
    assert [row["pair_id"] for row in sidecar["pairs"]] == sorted(
        [train[0]["pair_id"], validation[0]["pair_id"], test[0]["pair_id"]]
    )
    assert all("generation" in row and "source" in row for row in sidecar["pairs"])
    assert set(sidecar["splits"]["train"]["target_sha256"]).isdisjoint(
        sidecar["splits"]["test"]["target_sha256"]
    )


def test_assembly_rejects_accepted_pair_without_register_profile_delta(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory(accepted=True)
    pair[0]["quality"]["stylometric_delta"] = None
    run = run_factory(tmp_path, [pair])
    with pytest.raises(CompilerError, match="register-profile delta"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1), strict=True)


def test_pair_file_order_does_not_control_jsonl_order(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pairs = [
        record_factory(
            accepted=True,
            paragraph_id=f"p-{index}",
            work_id=f"w-{index}",
            component_id=f"c-{index}",
            variant=index,
            input_text=(
                f"In district {index}, Alice handed Bob 42 candles while rain crossed the "
                f"platform beside station marker {index}."
            ),
            target_text=f"Alice and Bob carried 42 candles through station number {index} in rain.",
        )
        for index in (3, 1, 2)
    ]
    run = run_factory(tmp_path, pairs)
    summary = assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    sidecar = json.loads((summary.output_dir / "register-spare" / "manifest.json").read_text())
    assert sidecar["splits"]["train"]["pair_ids"] == sorted(
        record["pair_id"] for record, _split in pairs
    )


def test_component_or_target_leakage_produces_no_dataset(
    record_factory, run_factory, tmp_path: Path
) -> None:
    train = record_factory(accepted=True, paragraph_id="a", work_id="a", component_id="shared")
    test = record_factory(
        accepted=True,
        paragraph_id="b",
        work_id="b",
        component_id="shared",
        split="test",
        target_text="Alice and Bob brought 42 candles to a second wet station after dark.",
        variant=1,
    )
    run = run_factory(tmp_path, [train, test])
    with pytest.raises(SchemaError, match="split leakage: component"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    assert not (run / "datasets").exists()


def test_test_target_cannot_appear_in_training_even_across_registers(
    record_factory, run_factory, tmp_path: Path
) -> None:
    target = "Alice and Bob brought exactly 42 candles through the rain to the station."
    train = record_factory(accepted=True, target_text=target)
    test = record_factory(
        accepted=True,
        target_text=target,
        register_id="register-complex",
        register_name="complex",
        paragraph_id="b",
        work_id="b",
        component_id="b",
        split="test",
    )
    run = run_factory(tmp_path, [train, test])
    with pytest.raises(SchemaError, match="split leakage: target"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    assert not (run / "datasets").exists()


def test_rights_and_minimum_examples_fail_closed(
    record_factory, run_factory, tmp_path: Path
) -> None:
    unknown = record_factory(accepted=True, rights_basis="unknown")
    run = run_factory(tmp_path, [unknown])
    with pytest.raises(CompilerError, match="no permitted provider-assembly rights"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    assert not (run / "datasets").exists()

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    allowed_run = run_factory(allowed_dir, [record_factory(accepted=True)])
    with pytest.raises(CompilerError, match="minimum is 2"):
        assemble_run(allowed_run, CompilerConfig(minimum_examples_per_register=2))
    assert not (allowed_run / "datasets").exists()


def test_strict_assembly_rejects_unresolved_pairs_without_writes(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory()])
    with pytest.raises(CompilerError, match="strict assembly rejects 1"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1), strict=True)
    assert not (run / "datasets").exists()


def test_global_manifest_is_commit_marker_and_detects_corruption(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory(accepted=True)])
    summary = assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    manifest = summary.output_dir / "manifest.json"
    verified = verify_dataset_manifest(manifest)
    assert verified["counts"] == {"registers": 1, "accepted_pairs": 1}
    (summary.output_dir / "register-spare" / "train.jsonl").write_text("corrupt")
    with pytest.raises(CompilerError, match="dataset digest mismatch"):
        verify_dataset_manifest(manifest)


def test_unattested_pair_mutation_blocks_assembly(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory(accepted=True)
    run = run_factory(tmp_path, [pair])
    pair_path = run / "mirrors" / "pairs" / f"{pair[0]['pair_id']}.json"
    record = json.loads(pair_path.read_text())
    record["reviews"].append(
        {
            "reviewer": "manual-edit",
            "reviewed_at": "2026-08-17T12:00:00Z",
            "rubric_version": "mirror-review-v1",
            "accepted": True,
            "issue_codes": [],
            "notes": None,
        }
    )
    pair_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SchemaError, match="quality manifest does not match current canonical"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    assert not (run / "datasets").exists()


def test_quality_manifest_schema_must_be_complete_before_assembly(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory(accepted=True)])
    path = run / "mirrors" / "quality-manifest.json"
    manifest = json.loads(path.read_text())
    manifest["untracked_policy"] = "silently trust me"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SchemaError, match="unknown fields"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    assert not (run / "datasets").exists()


def test_pair_calibration_must_match_authorizing_quality_manifest(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory(accepted=True)])
    path = run / "mirrors" / "quality-manifest.json"
    manifest = json.loads(path.read_text())
    manifest["calibration_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CompilerError, match="calibration disagrees"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    assert not (run / "datasets").exists()


def test_compiler_rechecks_calibrated_cross_split_near_contamination(
    record_factory, run_factory, tmp_path: Path
) -> None:
    shared_input = (
        "Rain ticked against the station window as Alice asked Bob to bring 42 candles at dusk."
    )
    train = record_factory(
        accepted=True,
        input_text=shared_input,
        paragraph_id="train-paragraph",
        work_id="train-work",
        component_id="train-component",
    )
    test = record_factory(
        accepted=True,
        input_text=shared_input + " Tonight.",
        target_text="At dawn, Alice and Bob counted 42 candles beside a rain-dark station.",
        paragraph_id="test-paragraph",
        work_id="test-work",
        component_id="test-component",
        split="test",
        variant=1,
    )
    run = run_factory(tmp_path, [train, test])
    with pytest.raises(CompilerError, match="cross-split near-input contamination"):
        assemble_run(run, CompilerConfig(minimum_examples_per_register=1))
    assert not (run / "datasets").exists()
