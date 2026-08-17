from __future__ import annotations

import json
from pathlib import Path

from holler_ml.training.revision_contract import (
    REVISION_CONTRACT_VERSION,
    revision_envelope_with_description,
    training_messages_with_description,
)


def test_python_messages_match_shared_revision_v1_fixture() -> None:
    fixture_path = Path(__file__).parents[2] / "tests/fixtures/hoot/revision-contract-v1.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert fixture["contract_version"] == REVISION_CONTRACT_VERSION
    for case in fixture["cases"]:
        actual = training_messages_with_description(
            case["register"], case["description"], case["input"], case["target"]
        )
        assert actual == case["messages"], case["name"]


def test_training_and_runtime_envelopes_share_dynamic_description() -> None:
    envelope = revision_envelope_with_description(
        "discovered-17",
        "  Measured, image-dense clauses.  ",
        "Synthetic draft.",
        None,
    )
    messages = training_messages_with_description(
        "discovered-17",
        "  Measured, image-dense clauses.  ",
        "Synthetic draft.",
        "Human target.",
    )
    assert messages[0]["content"] == envelope["system"]
    assert messages[1]["content"] == envelope["user"]
    assert messages[2] == {"role": "assistant", "content": "Human target."}
