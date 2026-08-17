from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def make_record(
    *,
    input_text: str = (
        "Rain ticked against the window near sunset. Alice waited with Bob after saying, "
        "“Bring 42 candles to the old station.”"
    ),
    target_text: str = (
        "At dusk, Alice told Bob, “Bring 42 candles to the old station.” "
        "The rain tapped the glass as they waited."
    ),
    register_id: str = "register-spare",
    register_name: str = "spare",
    paragraph_id: str = "paragraph-1",
    work_id: str = "work-1",
    split: str = "train",
    component_id: str = "component-1",
    variant: int = 0,
    accepted: bool = False,
    rights_basis: str = "public_domain",
) -> tuple[dict, dict]:
    input_hash = _sha(input_text)
    target_hash = _sha(target_text)
    prompt_hash = _sha("drafter-render-v1")
    generator_contract_hash = _sha("generator-contract-v1")
    material = f"{target_hash}\0{register_id}\0{generator_contract_hash}\0{variant}\0{1}"
    pair_id = "pair_" + _sha(material)[:32]
    record = {
        "schema_version": 1,
        "pair_id": pair_id,
        "source": {
            "corpus_id": "corpus-fixture",
            "paragraph_id": paragraph_id,
            "author": "Fixture Author",
            "work": "Fixture Work",
            "work_id": work_id,
            "index": 0,
            "target_sha256": target_hash,
            "preceding_id": None,
            "following_id": None,
            "rights": {
                "basis": rights_basis,
                "license_id": "CC0-1.0" if rights_basis == "public_domain" else None,
                "license_url": None,
                "redistribution_allowed": True if rights_basis == "public_domain" else None,
                "commercial_use_allowed": True if rights_basis == "public_domain" else None,
                "jurisdiction": None,
                "evidence_reference": "fixture",
            },
        },
        "register": {
            "id": register_id,
            "name": register_name,
            "description": "Fixture register",
        },
        "split": split,
        "variant": variant,
        "content_mirror": {
            "point_of_view": "third person",
            "tense": "past",
            "facts": ["Alice and Bob wait at the station."],
            "actions": ["Alice asks for candles."],
            "entities": ["Alice", "Bob"],
            "dialogue": ["Bring 42 candles to the old station."],
            "numerals": ["42"],
            "sensory_details": ["rain on glass"],
            "approximate_word_count": len(target_text.split()),
        },
        "input_text": input_text,
        "input_sha256": input_hash,
        "target_text": target_text,
        "target_sha256": target_hash,
        "generation": {
            "backend": "fixture",
            "backend_version": "1",
            "model": "fixture-model-20260101",
            "model_revision": "fixture-revision",
            "prompt_id": "drafter-render-v1",
            "prompt_sha256": prompt_hash,
            "generator_contract_sha256": generator_contract_hash,
            "run_config_sha256": _sha("fixture-config"),
            "temperature": 0.0,
            "seed": 42,
            "attempt": 1,
            "request_id": "fixture-request",
            "generated_at": "2026-08-17T00:00:00Z",
            "response_sha256": input_hash,
            "usage": {"input_tokens": 10, "output_tokens": 20, "cost_microusd": 0},
        },
        "quality": {
            "semantic_similarity": 0.9 if accepted else None,
            "lexical_overlap": 0.5 if accepted else None,
            "length_ratio": 1.0 if accepted else None,
            "stylometric_delta": 0.1 if accepted else None,
            "dialogue_preserved": True if accepted else None,
            "numerals_preserved": True if accepted else None,
            "entities_preserved": True if accepted else None,
            "passed": accepted,
            "reasons": [],
            "calibration_sha256": _sha("fixture-calibration") if accepted else None,
        },
        "disposition": "accepted" if accepted else "pending_quality",
        "reviews": [],
    }
    split_row = {
        "schema_version": 1,
        "paragraph_id": paragraph_id,
        "work_id": work_id,
        "component_id": component_id,
        "split": split,
    }
    return record, split_row


def write_run(tmp_path: Path, pairs: list[tuple[dict, dict]]) -> Path:
    run = tmp_path / "run"
    pair_dir = run / "mirrors" / "pairs"
    pair_dir.mkdir(parents=True)
    pair_paths = []
    for record, _split in pairs:
        pair_path = pair_dir / f"{record['pair_id']}.json"
        pair_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        pair_paths.append(pair_path)
    split_path = run / "artifacts" / "split-manifest.jsonl"
    split_path.parent.mkdir(parents=True)
    split_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for _record, row in pairs),
        encoding="utf-8",
    )

    def file_sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    contract_hashes = {
        record["generation"]["generator_contract_sha256"] for record, _split in pairs
    }
    assert len(contract_hashes) == 1
    run_manifest = run / "mirrors" / "run-manifest.json"
    run_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "fixture-run",
                "corpus_sha256": _sha("fixture-corpus"),
                "register_map_sha256": _sha("fixture-register-map"),
                "generator_contract_sha256": next(iter(contract_hashes)),
                "split_manifest_sha256": file_sha(split_path),
                "extraction_prompt_sha256": _sha("fixture-extraction-prompt"),
                "extraction_prompt_id": "content-mirror-v1",
                "drafter_prompt_sha256": _sha("fixture-drafter-prompt"),
                "drafter_prompt_id": "drafter-render-v1",
                "generator_config_sha256": _sha("fixture-generator-config"),
                "backend": "fixture",
                "backend_version": "1",
                "model": "fixture-model-20260101",
                "model_revision": "fixture-revision",
                "generation": {
                    "variant": 0,
                    "lexical_copy_ceiling": 0.92,
                    "min_length_ratio": 0.5,
                    "max_length_ratio": 1.8,
                    "concurrency": 1,
                    "max_items": None,
                    "max_failures": None,
                },
                "created_at": "2026-08-17T00:00:00Z",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    pair_artifacts = []
    for record, _split in sorted(pairs, key=lambda item: item[0]["pair_id"]):
        relative_path = f"pairs/{record['pair_id']}.json"
        pair_path = run / "mirrors" / relative_path
        pair_artifacts.append(
            {
                "pair_id": record["pair_id"],
                "path": relative_path,
                "sha256": file_sha(pair_path),
            }
        )
    pair_material = bytearray()
    for artifact in pair_artifacts:
        pair_material.extend(artifact["pair_id"].encode())
        pair_material.append(0)
        pair_material.extend(artifact["path"].encode())
        pair_material.append(0)
        pair_material.extend(artifact["sha256"].encode())
        pair_material.extend(b"\n")
    generation_manifest = run / "mirrors" / "generation-manifest.json"
    generation_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "fixture-run",
                "pair_count": len(pairs),
                "pair_set_sha256": hashlib.sha256(pair_material).hexdigest(),
                "run_manifest_sha256": file_sha(run_manifest),
                "generator_contract_sha256": next(iter(contract_hashes)),
                "pending_quality": sum(
                    record["disposition"] == "pending_quality" for record, _split in pairs
                ),
                "needs_review": sum(
                    record["disposition"] == "needs_review" for record, _split in pairs
                ),
                "accepted": sum(record["disposition"] == "accepted" for record, _split in pairs),
                "rejected": sum(record["disposition"] == "rejected" for record, _split in pairs),
                "registers": {},
                "pairs": pair_artifacts,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    mutable = {"quality", "disposition", "reviews"}
    state_rows = []
    for (record, _split), pair_path in sorted(
        zip(pairs, pair_paths, strict=True), key=lambda item: item[0][0]["pair_id"]
    ):
        immutable = {key: value for key, value in record.items() if key not in mutable}
        canonical_immutable = (
            json.dumps(immutable, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        canonical_quality = (
            json.dumps(record["quality"], sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        state_rows.append(
            {
                "pair_id": record["pair_id"],
                "pair_file_sha256": file_sha(pair_path),
                "immutable_sha256": hashlib.sha256(canonical_immutable).hexdigest(),
                "quality_sha256": hashlib.sha256(canonical_quality).hexdigest(),
                "disposition": record["disposition"],
            }
        )
    quality_manifest = run / "mirrors" / "quality-manifest.json"
    quality_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "quality_contract_version": "mirror-quality-v1",
                "quality_config_sha256": _sha("fixture-quality-config"),
                "quality_code_sha256": _sha("fixture-quality-code"),
                "calibration_sha256": _sha("fixture-calibration"),
                "near_contamination_threshold": 0.85,
                "generation_manifest_sha256": file_sha(generation_manifest),
                "split_manifest_sha256": file_sha(split_path),
                "pair_count": len(pairs),
                "pairs": state_rows,
                "retention": {"fixture": True},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return run


@pytest.fixture
def record_factory():
    return make_record


@pytest.fixture
def run_factory():
    return write_run
