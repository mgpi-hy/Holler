from __future__ import annotations

import hashlib

import pytest

from .split import SplitConfig, assign_grouped_splits


def _record(paragraph_id: str, work_id: str, text: str) -> dict:
    return {
        "schema_version": 1,
        "paragraph_id": paragraph_id,
        "work_id": work_id,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def test_exact_duplicates_connect_complete_works() -> None:
    records = [
        _record("a-1", "work-a", "A passage shared between two complete works."),
        _record("a-2", "work-a", "Only in the first work."),
        _record("b-1", "work-b", "A passage shared between two complete works."),
        _record("b-2", "work-b", "Only in the second work."),
    ]
    rows = assign_grouped_splits(records)
    by_work = {row["work_id"]: (row["component_id"], row["split"]) for row in rows}
    assert by_work["work-a"] == by_work["work-b"]


def test_near_duplicates_connect_works() -> None:
    base = "one two three four five six seven eight nine ten eleven twelve"
    near = "one two three four five six seven eight nine ten eleven changed"
    rows = assign_grouped_splits(
        [_record("a", "work-a", base), _record("b", "work-b", near)],
        SplitConfig(near_duplicate_threshold=0.7),
    )
    assert rows[0]["component_id"] == rows[1]["component_id"]
    assert rows[0]["split"] == rows[1]["split"]


def test_all_paragraphs_in_a_work_share_a_split() -> None:
    rows = assign_grouped_splits(
        [_record(f"a-{index}", "work-a", f"unique paragraph number {index}") for index in range(5)]
    )
    assert len({row["split"] for row in rows}) == 1
    assert len({row["component_id"] for row in rows}) == 1


def test_assignment_is_independent_of_input_order() -> None:
    records = [
        _record(f"p-{index}", f"work-{index // 2}", f"paragraph content {index}")
        for index in range(12)
    ]
    forward = assign_grouped_splits(records)
    reverse = assign_grouped_splits(list(reversed(records)))
    assert forward == reverse


def test_duplicate_paragraph_ids_fail() -> None:
    with pytest.raises(ValueError, match="duplicate paragraph_id"):
        assign_grouped_splits([_record("same", "work-a", "a"), _record("same", "work-b", "b")])


def test_invalid_ratios_fail() -> None:
    with pytest.raises(ValueError, match="leave a test split"):
        assign_grouped_splits([], SplitConfig(train_fraction=0.9, validation_fraction=0.1))
