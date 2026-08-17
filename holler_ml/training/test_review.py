from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from holler_ml.training.review import ReviewError, apply_reviews, export_review_sample
from holler_ml.training.schema import (
    SchemaError,
    immutable_sha256,
    load_pair_documents,
    verify_pair_state_manifest,
)


def _rewrite_decisions(path: Path, decisions: dict[str, str]) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames
    assert fieldnames is not None
    for row in rows:
        row["decision"] = decisions[row["pair_id"]]
        row["reviewer"] = "reviewer@example.test"
        row["reviewed_at"] = "2026-08-17T12:00:00Z"
        row["rubric_version"] = "mirror-review-v1"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(reversed(rows))


def test_review_export_is_deterministic_and_keyed_by_pair_id(
    record_factory, run_factory, tmp_path: Path
) -> None:
    first = record_factory(accepted=True)
    second = record_factory(
        accepted=True,
        paragraph_id="p-2",
        work_id="w-2",
        component_id="c-2",
        variant=1,
        target_text="Alice told Bob to carry 42 candles through rain to another station.",
    )
    run = run_factory(tmp_path, [second, first])
    output = tmp_path / "review.csv"
    assert export_review_sample(run, output, sample_size=1) == 2  # coverage exceeds requested cap
    before = output.read_bytes()
    assert export_review_sample(run, output, sample_size=1) == 2
    assert output.read_bytes() == before
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["pair_id"] for row in rows] == sorted([first[0]["pair_id"], second[0]["pair_id"]])


def test_shuffled_review_rows_apply_to_ids_not_line_numbers(
    record_factory, run_factory, tmp_path: Path
) -> None:
    accepted = record_factory(accepted=True)
    rejected = record_factory(
        accepted=True,
        paragraph_id="p-2",
        work_id="w-2",
        component_id="c-2",
        variant=1,
        target_text="Alice told Bob to carry 42 candles through rain to another station.",
    )
    run = run_factory(tmp_path, [accepted, rejected])
    before_immutable = {
        document.pair_id: immutable_sha256(document.record) for document in load_pair_documents(run)
    }
    csv_path = tmp_path / "review.csv"
    export_review_sample(run, csv_path, sample_size=2)
    decisions = {accepted[0]["pair_id"]: "accepted", rejected[0]["pair_id"]: "rejected"}
    _rewrite_decisions(csv_path, decisions)
    summary = apply_reviews(run, csv_path)
    assert summary.changed == 2
    by_id = {document.pair_id: document.record for document in load_pair_documents(run)}
    assert by_id[accepted[0]["pair_id"]]["disposition"] == "accepted"
    assert by_id[rejected[0]["pair_id"]]["disposition"] == "rejected"
    assert {
        pair_id: immutable_sha256(record) for pair_id, record in by_id.items()
    } == before_immutable
    state_path, _state = verify_pair_state_manifest(run, load_pair_documents(run))
    assert state_path == run / "mirrors" / "review-manifest.json"
    # Reapplying the identical keyed decisions is idempotent.
    assert apply_reviews(run, csv_path).changed == 0
    review_manifest_path = run / "mirrors" / "review-manifest.json"
    malformed = json.loads(review_manifest_path.read_text())
    malformed["untracked_review_state"] = True
    review_manifest_path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(SchemaError, match="review manifest has unknown fields"):
        verify_pair_state_manifest(run, load_pair_documents(run))


def test_duplicate_or_unknown_pair_ids_abort_all_review_writes(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory(accepted=True)
    run = run_factory(tmp_path, [pair])
    csv_path = tmp_path / "review.csv"
    export_review_sample(run, csv_path, sample_size=1)
    _rewrite_decisions(csv_path, {pair[0]["pair_id"]: "accepted"})
    original = csv_path.read_text()
    lines = original.splitlines()
    csv_path.write_text(original + lines[-1] + "\n", encoding="utf-8")
    pair_path = run / "mirrors" / "pairs" / f"{pair[0]['pair_id']}.json"
    before = pair_path.read_bytes()
    with pytest.raises(ReviewError, match="duplicate pair_id"):
        apply_reviews(run, csv_path)
    assert pair_path.read_bytes() == before


def test_human_acceptance_cannot_override_failed_deterministic_quality(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory(accepted=False)
    run = run_factory(tmp_path, [pair])
    csv_path = tmp_path / "review.csv"
    export_review_sample(run, csv_path, sample_size=1)
    _rewrite_decisions(csv_path, {pair[0]["pair_id"]: "accepted"})
    pair_path = run / "mirrors" / "pairs" / f"{pair[0]['pair_id']}.json"
    before = pair_path.read_bytes()
    with pytest.raises(ReviewError, match="cannot override failed deterministic gates"):
        apply_reviews(run, csv_path)
    assert pair_path.read_bytes() == before
