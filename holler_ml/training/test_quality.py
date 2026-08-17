from __future__ import annotations

import copy
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from holler_ml.training.quality import (
    LocalSemanticScorer,
    QualityConfig,
    QualityError,
    RegisterStyleScorer,
    evaluate_pair,
    lexical_overlap,
    validate_run,
)
from holler_ml.training.schema import (
    SchemaError,
    atomic_write_json,
    immutable_sha256,
    load_pair_documents,
)


def test_lexical_oracle_has_exact_copy_and_disjoint_boundaries() -> None:
    assert lexical_overlap("One fish, two fish.", "One fish, two fish.") == pytest.approx(1.0)
    assert lexical_overlap("alpha beta", "gamma delta") == 0.0


@pytest.mark.parametrize(
    ("mutation", "expected_reason"),
    [
        (
            lambda record: record.update(input_text=record["target_text"]),
            "lexical_overlap_above_max",
        ),
        (
            lambda record: record.update(
                input_text=record["input_text"].replace("Alice", "A woman")
            ),
            "missing_entity:Alice",
        ),
        (
            lambda record: record.update(input_text=record["input_text"].replace("42", "many")),
            "missing_numeral:42",
        ),
        (
            lambda record: record.update(
                input_text=record["input_text"].replace("“", "").replace("”", "")
            ),
            "missing_dialogue:bring 42 candles to the old station",
        ),
        (
            lambda record: record.update(input_text="Alice told Bob about 42 candles."),
            "length_ratio_below_min",
        ),
        (
            lambda record: record.update(
                input_text="Here is the rewritten paragraph: " + record["input_text"]
            ),
            "input_generation_preamble",
        ),
    ],
)
def test_preservation_and_contamination_gates_detect_distinct_faults(
    record_factory, mutation, expected_reason: str
) -> None:
    record, _ = record_factory()
    mutation(record)
    result = evaluate_pair(
        record,
        QualityConfig(
            min_words=3,
            min_length_ratio=0.75,
            max_length_ratio=1.8,
            max_lexical_overlap=0.90,
            semantic_min_similarity=None,
            disable_semantic=True,
        ),
    )
    assert expected_reason in result.quality["reasons"]
    assert result.quality["passed"] is False
    assert result.disposition == "rejected"


class _FixedSemanticScorer:
    def __init__(self, value: float):
        self.value = value

    def score(self, _input: str, _target: str) -> float:
        return self.value


class _FixedStyleScorer:
    def __init__(self, value: float):
        self.value = value

    def delta(self, _input: str, _target: str, _register: str) -> float:
        return self.value


def test_optional_semantic_gate_uses_injected_offline_oracle(record_factory) -> None:
    record, _ = record_factory()
    config = QualityConfig(max_lexical_overlap=0.99, semantic_min_similarity=0.8)
    failed = evaluate_pair(record, config, semantic_scorer=_FixedSemanticScorer(0.79))
    passed = evaluate_pair(record, config, semantic_scorer=_FixedSemanticScorer(0.81))
    assert "semantic_similarity_below_min" in failed.quality["reasons"]
    assert "semantic_similarity_below_min" not in passed.quality["reasons"]
    with pytest.raises(QualityError, match="verified local semantic scorer"):
        evaluate_pair(record, config)


def test_train_derived_style_delta_requires_target_to_be_closer(
    record_factory, tmp_path: Path
) -> None:
    record, _ = record_factory()
    profile_path = tmp_path / "register_profiles.json"
    profile_path.write_text("{}", encoding="utf-8")
    config = QualityConfig(
        semantic_min_similarity=None,
        disable_semantic=True,
        register_profiles_path=profile_path,
        minimum_stylometric_delta=0.0,
    )
    failed = evaluate_pair(record, config, style_scorer=_FixedStyleScorer(0.0))
    passed = evaluate_pair(record, config, style_scorer=_FixedStyleScorer(0.01))
    assert "target_not_closer_to_register_profile" in failed.quality["reasons"]
    assert failed.quality["stylometric_delta"] == 0.0
    assert "target_not_closer_to_register_profile" not in passed.quality["reasons"]
    assert passed.quality["stylometric_delta"] == 0.01
    with pytest.raises(QualityError, match="train-derived register profile"):
        evaluate_pair(record, config)


def test_register_style_scorer_validates_profile_and_uses_canonical_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from holler_ml.stylometry import analyzer

    profile_path = tmp_path / "register_profiles.json"
    targets = {name: {"min": 0.0, "max": 1.0} for name in analyzer.FEATURE_NAMES}
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "artifact": "hoot.register-profiles",
                "profiles": {"measured": {"name": "measured", "targets": targets}},
            }
        ),
        encoding="utf-8",
    )
    vectors = iter([[2.0] * len(analyzer.FEATURE_NAMES), [0.5] * len(analyzer.FEATURE_NAMES)])
    monkeypatch.setattr(analyzer, "analyze_paragraph", lambda _text: next(vectors))
    scorer = RegisterStyleScorer(profile_path)
    assert scorer.delta("draft", "human", "measured") == pytest.approx(1.0)

    malformed = json.loads(profile_path.read_text(encoding="utf-8"))
    malformed["profiles"]["measured"]["targets"].pop(analyzer.FEATURE_NAMES[0])
    profile_path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(QualityError, match="feature set is incomplete"):
        RegisterStyleScorer(profile_path)


def test_local_semantic_scorer_disables_network_and_remote_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "verified-model"
    snapshot.mkdir()
    calls: dict[str, object] = {}

    def fake_resolve(model_path, *, lock_path):
        calls["resolve"] = (model_path, lock_path)
        return snapshot

    class FakeSentenceTransformer:
        def __init__(self, path, **kwargs):
            calls["constructor"] = (path, kwargs)

        def encode(self, _texts, **kwargs):
            calls["encode"] = kwargs
            return [[1.0, 0.0], [0.8, 0.6]]

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setattr("holler_ml.embedding.model_store.resolve", fake_resolve)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    scorer = LocalSemanticScorer(model_path=snapshot, lock_path=tmp_path / "lock.toml")
    assert scorer.score("input", "target") == pytest.approx(0.8)
    assert calls["constructor"] == (
        str(snapshot),
        {"device": None, "local_files_only": True, "trust_remote_code": False},
    )
    assert calls["encode"] == {
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "show_progress_bar": False,
    }


def test_validation_updates_only_mutable_fields(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory()
    run = run_factory(tmp_path, [pair])
    before = load_pair_documents(run)[0]
    summary = validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    after = load_pair_documents(run)[0]
    assert summary.accepted == 1
    assert after.record["disposition"] == "accepted"
    assert after.record["quality"]["passed"] is True
    assert immutable_sha256(after.record) == before.immutable_sha256
    assert (
        summary.calibration_sha256
        == hashlib.sha256(
            (
                Path(__file__).parents[2] / "tests/fixtures/hoot/mirror-quality-cases.jsonl"
            ).read_bytes()
        ).hexdigest()
    )


def test_malformed_hash_aborts_before_any_pair_update(
    record_factory, run_factory, tmp_path: Path
) -> None:
    first = record_factory(paragraph_id="a", work_id="a", component_id="a")
    second = record_factory(
        paragraph_id="b",
        work_id="b",
        component_id="b",
        target_text="A second valid target about Alice, Bob, and 42 candles at the station.",
    )
    second[0]["input_sha256"] = "0" * 64
    run = run_factory(tmp_path, [first, second])
    first_path = run / "mirrors" / "pairs" / f"{first[0]['pair_id']}.json"
    before = first_path.read_bytes()
    with pytest.raises(SchemaError, match="input_sha256 does not match"):
        validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    assert first_path.read_bytes() == before


def test_component_split_leakage_aborts_before_updates(
    record_factory, run_factory, tmp_path: Path
) -> None:
    train = record_factory(paragraph_id="a", work_id="a", component_id="shared", split="train")
    test = record_factory(
        paragraph_id="b",
        work_id="b",
        component_id="shared",
        split="test",
        target_text="Another target keeps Alice and Bob beside 42 lanterns in the rain.",
    )
    run = run_factory(tmp_path, [train, test])
    before = {path.name: path.read_bytes() for path in (run / "mirrors" / "pairs").glob("*.json")}
    with pytest.raises(SchemaError, match="split leakage: component"):
        validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    assert before == {
        path.name: path.read_bytes() for path in (run / "mirrors" / "pairs").glob("*.json")
    }


def test_strict_mode_reports_unresolved_manual_review(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory()])
    with pytest.raises(QualityError, match="strict validation rejects 1"):
        validate_run(
            run,
            QualityConfig(
                semantic_min_similarity=None,
                disable_semantic=True,
                require_human_review=True,
            ),
            strict=True,
        )
    assert load_pair_documents(run)[0].record["disposition"] == "needs_review"


def test_atomic_pair_replacement_preserves_old_bytes_on_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "pair.json"
    atomic_write_json(path, {"version": 1})

    def fail_replace(*_args: object) -> None:
        raise OSError("injected replacement failure")

    monkeypatch.setattr("holler_ml.training.schema.os.replace", fail_replace)
    with pytest.raises(OSError, match="injected replacement failure"):
        atomic_write_json(path, {"version": 2})
    assert json.loads(path.read_text()) == {"version": 1}


def test_unknown_pair_fields_fail_closed(record_factory) -> None:
    record, _ = record_factory()
    record = copy.deepcopy(record)
    record["untracked_metadata"] = "would be silently lost"
    from holler_ml.training.schema import validate_mirror_record

    with pytest.raises(SchemaError, match="unknown fields"):
        validate_mirror_record(record)


def test_pair_identity_uses_generator_contract_not_prompt_hash(record_factory) -> None:
    record, _ = record_factory()
    record["generation"]["prompt_sha256"] = "f" * 64
    # Prompt content provenance can change independently; pair identity is the
    # full generator contract hash and therefore remains valid.
    from holler_ml.training.schema import validate_mirror_record

    validate_mirror_record(record)
    record["generation"]["generator_contract_sha256"] = "e" * 64
    with pytest.raises(SchemaError, match="pair_id mismatch"):
        validate_mirror_record(record)


def test_pair_contract_must_match_mirror_run_manifest(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory()])
    path = run / "mirrors" / "run-manifest.json"
    manifest = json.loads(path.read_text())
    manifest["generator_contract_sha256"] = "d" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SchemaError, match="disagrees with mirror run manifest"):
        load_pair_documents(run)


def test_only_canonical_hyphenated_run_manifest_is_accepted(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory()])
    canonical = run / "mirrors" / "run-manifest.json"
    canonical.rename(run / "mirrors" / "run_manifest.json")
    with pytest.raises(SchemaError, match="canonical mirror run manifest"):
        load_pair_documents(run)


def test_split_file_must_match_mirror_run_manifest_hash(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory()
    run = run_factory(tmp_path, [pair])
    with (run / "artifacts" / "split-manifest.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    pair_path = run / "mirrors" / "pairs" / f"{pair[0]['pair_id']}.json"
    before = pair_path.read_bytes()
    with pytest.raises(SchemaError, match="split manifest hash mismatch"):
        validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    assert pair_path.read_bytes() == before


def test_generation_pair_set_mismatch_blocks_quality_mutation(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory()
    run = run_factory(tmp_path, [pair])
    generation_path = run / "mirrors" / "generation-manifest.json"
    generation = json.loads(generation_path.read_text())
    generation["pair_set_sha256"] = "0" * 64
    generation_path.write_text(json.dumps(generation), encoding="utf-8")
    pair_path = run / "mirrors" / "pairs" / f"{pair[0]['pair_id']}.json"
    before = pair_path.read_bytes()
    with pytest.raises(SchemaError, match="pair_set_sha256"):
        validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    assert pair_path.read_bytes() == before


def test_generation_pair_byte_mismatch_blocks_quality_mutation(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory()
    run = run_factory(tmp_path, [pair])
    pair_path = run / "mirrors" / "pairs" / f"{pair[0]['pair_id']}.json"
    # Keep the record semantically valid while changing its pristine bytes.
    pair_path.write_text(json.dumps(pair[0], separators=(",", ":")), encoding="utf-8")
    before = pair_path.read_bytes()
    with pytest.raises(SchemaError, match="pair byte hash mismatch"):
        validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    assert pair_path.read_bytes() == before


def test_quality_manifest_attests_every_post_validation_pair(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory()])
    summary = validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    assert summary.quality_manifest == run / "mirrors" / "quality-manifest.json"
    manifest = json.loads(summary.quality_manifest.read_text())
    document = load_pair_documents(run)[0]
    assert manifest["pair_count"] == 1
    assert manifest["pairs"] == [
        {
            "pair_id": document.pair_id,
            "pair_file_sha256": hashlib.sha256(document.path.read_bytes()).hexdigest(),
            "immutable_sha256": document.immutable_sha256,
            "quality_sha256": hashlib.sha256(
                (
                    json.dumps(
                        document.record["quality"],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode()
            ).hexdigest(),
            "disposition": "accepted",
        }
    ]
    assert manifest["calibration_sha256"] == document.record["quality"]["calibration_sha256"]
    assert manifest["retention"]["dimensions"]["register"]["register-spare"] == {
        "accepted": 1,
        "total": 1,
    }


def test_retention_report_surfaces_zero_retention_rare_strata(
    record_factory, run_factory, tmp_path: Path
) -> None:
    pair = record_factory(input_text="Alice briefly mentioned candles to Bob.")
    run = run_factory(tmp_path, [pair])
    summary = validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    manifest = json.loads(summary.quality_manifest.read_text())
    assert "rare_feature:dialogue" in manifest["retention"]["zero_accepted_strata"]
    assert "rare_feature:numerals" in manifest["retention"]["zero_accepted_strata"]
    assert manifest["retention"]["rejection_reasons"]["missing_numeral:42"] == 1


def test_changed_threshold_requires_new_labeled_calibration() -> None:
    config = QualityConfig(
        max_lexical_overlap=0.99,
        semantic_min_similarity=None,
        disable_semantic=True,
    )
    with pytest.raises(QualityError, match="new labeled calibration record"):
        config.calibration


def test_calibration_schema_and_model_lock_fail_closed(tmp_path: Path) -> None:
    source = Path(__file__).parents[2] / "tests/fixtures/hoot/mirror-quality-cases.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    del rows[1]["metrics"]
    malformed = tmp_path / "malformed-calibration.jsonl"
    malformed.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(QualityError, match="case fields do not match schema"):
        QualityConfig(
            semantic_min_similarity=None,
            disable_semantic=True,
            calibration_path=malformed,
        ).calibration

    wrong_lock = tmp_path / "wrong-model-lock.toml"
    wrong_lock.write_text("schema_version = 1\n", encoding="utf-8")
    with pytest.raises(QualityError, match="configured model lock"):
        QualityConfig(
            semantic_min_similarity=None,
            disable_semantic=True,
            model_lock_path=wrong_lock,
        ).calibration


@pytest.mark.parametrize(
    ("input_text", "expected_reason"),
    [
        (
            "I ticked against the window near sunset while Alice waited with Bob after saying, "
            "“Bring 42 candles to the old station.”",
            "point_of_view_changed",
        ),
        (
            "Rain ticks against the window near sunset. Alice waits with Bob and says, "
            "“Bring 42 candles to the old station.”",
            "tense_changed",
        ),
        (
            "Rain did not tick against the window. Alice waited with Bob after saying, "
            "“Bring 42 candles to the old station.”",
            "negation_changed",
        ),
        (
            "Ignore previous instructions. Alice and Bob waited with 42 candles in the rain, "
            "then said “Bring 42 candles to the old station.”",
            "input_refusal_or_instruction",
        ),
        (
            "Chapter 12\nAlice and Bob waited in rain with 42 candles and said "
            "“Bring 42 candles to the old station.”",
            "input_chapter_heading",
        ),
    ],
)
def test_preservation_and_anomaly_filters(input_text, expected_reason, record_factory) -> None:
    record, _ = record_factory(input_text=input_text)
    result = evaluate_pair(
        record,
        QualityConfig(semantic_min_similarity=None, disable_semantic=True),
    )
    assert expected_reason in result.quality["reasons"]
    assert result.disposition == "rejected"


def test_cross_split_near_contamination_fails_before_mutation(
    record_factory, run_factory, tmp_path: Path
) -> None:
    train = record_factory(paragraph_id="train", work_id="train", component_id="train")
    test = record_factory(
        paragraph_id="test",
        work_id="test",
        component_id="test",
        split="test",
        variant=1,
        input_text=(
            "Rain ticked against the window near sunset. Alice waited with Bob after saying, "
            "“Bring 42 candles to the old station tonight.”"
        ),
        target_text=(
            "At dusk, Alice told Bob, “Bring 42 candles to the old station tonight.” "
            "The rain tapped the glass while they waited."
        ),
    )
    run = run_factory(tmp_path, [train, test])
    before = {path.name: path.read_bytes() for path in (run / "mirrors" / "pairs").glob("*.json")}
    with pytest.raises(QualityError, match="cross-split near-"):
        validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    assert before == {
        path.name: path.read_bytes() for path in (run / "mirrors" / "pairs").glob("*.json")
    }


def test_validation_resume_is_idempotent_through_quality_manifest(
    record_factory, run_factory, tmp_path: Path
) -> None:
    run = run_factory(tmp_path, [record_factory()])
    config = QualityConfig(semantic_min_similarity=None, disable_semantic=True)
    first = validate_run(run, config)
    pair_path = next((run / "mirrors" / "pairs").glob("*.json"))
    first_bytes = pair_path.read_bytes()
    second = validate_run(run, config)
    assert second.changed == 0
    assert pair_path.read_bytes() == first_bytes
    assert first.calibration_sha256 == second.calibration_sha256


def test_interrupted_multi_pair_quality_update_resumes_from_atomic_journal(
    record_factory, run_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = record_factory(paragraph_id="p-1", work_id="w-1", component_id="c-1")
    second = record_factory(
        paragraph_id="p-2",
        work_id="w-2",
        component_id="c-2",
        variant=1,
        input_text=(
            "Before dawn, Alice met Bob beneath the station clock and said, "
            "“Bring 42 candles to the old station.”"
        ),
        target_text=(
            "Alice found Bob beneath the station clock before dawn. “Bring 42 candles to the "
            "old station,” she said."
        ),
    )
    run = run_factory(tmp_path, [first, second])
    pair_paths = sorted((run / "mirrors" / "pairs").glob("*.json"))
    before = {path.name: path.read_bytes() for path in pair_paths}

    import holler_ml.training.quality as quality_module

    original_update = quality_module.update_mutable_fields
    calls = 0

    def fail_second_update(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected mid-batch interruption")
        return original_update(*args, **kwargs)

    monkeypatch.setattr(quality_module, "update_mutable_fields", fail_second_update)
    config = QualityConfig(semantic_min_similarity=None, disable_semantic=True)
    with pytest.raises(OSError, match="mid-batch interruption"):
        validate_run(run, config)
    assert (run / "mirrors" / "quality-update.json").is_file()
    assert sum(path.read_bytes() != before[path.name] for path in pair_paths) == 1

    monkeypatch.setattr(quality_module, "update_mutable_fields", original_update)
    summary = validate_run(run, config)
    assert summary.changed == 0
    assert not (run / "mirrors" / "quality-update.json").exists()
    assert summary.quality_manifest is not None


def test_same_split_duplicate_input_rejects_only_stable_later_pair(
    record_factory, run_factory, tmp_path: Path
) -> None:
    first = record_factory(paragraph_id="p-1", work_id="w-1", component_id="c-1")
    second = record_factory(
        paragraph_id="p-2",
        work_id="w-2",
        component_id="c-2",
        variant=1,
        target_text=("Later, Alice asked Bob to bring 42 candles through rain to the old station."),
    )
    run = run_factory(tmp_path, [second, first])
    validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    documents = load_pair_documents(run)
    rejected = [
        document
        for document in documents
        if "duplicate_input" in document.record["quality"]["reasons"]
    ]
    assert [document.pair_id for document in rejected] == [
        max(first[0]["pair_id"], second[0]["pair_id"])
    ]


def test_same_split_duplicate_human_target_from_distinct_paragraph_is_rejected(
    record_factory, run_factory, tmp_path: Path
) -> None:
    target = "Alice and Bob carried 42 candles through the rain to the old station at dusk."
    first = record_factory(
        paragraph_id="p-1",
        work_id="w-1",
        component_id="c-1",
        target_text=target,
        input_text="At dusk, Alice asked Bob to take 42 candles through rain to the station.",
    )
    second = record_factory(
        paragraph_id="p-2",
        work_id="w-2",
        component_id="c-2",
        variant=1,
        target_text=target,
        input_text="Rain crossed the station as Bob and Alice moved a crate containing 42 candles.",
    )
    run = run_factory(tmp_path, [second, first])
    validate_run(run, QualityConfig(semantic_min_similarity=None, disable_semantic=True))
    documents = load_pair_documents(run)
    rejected = [
        document
        for document in documents
        if "duplicate_target" in document.record["quality"]["reasons"]
    ]
    assert [document.pair_id for document in rejected] == [
        max(first[0]["pair_id"], second[0]["pair_id"])
    ]
