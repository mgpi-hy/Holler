"""Strict Python boundary for canonical HOOT mirror records.

The Rust pair store owns immutable record creation.  Python quality and review
tools may change only ``quality``, ``disposition``, and ``reviews`` and must
revalidate the Rust-compatible immutable fields before every replacement.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

MIRROR_RECORD_SCHEMA_VERSION = 1
MUTABLE_FIELDS = frozenset({"quality", "disposition", "reviews"})
SPLITS = frozenset({"train", "validation", "test"})
DISPOSITIONS = frozenset({"pending_quality", "needs_review", "accepted", "rejected"})
RIGHTS_BASES = frozenset(
    {"public_domain", "licensed", "user_owned", "statutory_exception", "unknown"}
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_PAIR_ID_RE = re.compile(r"pair_[0-9a-f]{32}")

_RECORD_KEYS = {
    "schema_version",
    "pair_id",
    "source",
    "register",
    "split",
    "variant",
    "content_mirror",
    "input_text",
    "input_sha256",
    "target_text",
    "target_sha256",
    "generation",
    "quality",
    "disposition",
    "reviews",
}
_SOURCE_KEYS = {
    "corpus_id",
    "paragraph_id",
    "author",
    "work",
    "work_id",
    "index",
    "target_sha256",
    "preceding_id",
    "following_id",
    "rights",
}
_RIGHTS_KEYS = {
    "basis",
    "license_id",
    "license_url",
    "redistribution_allowed",
    "commercial_use_allowed",
    "jurisdiction",
    "evidence_reference",
}
_REGISTER_KEYS = {"id", "name", "description"}
_CONTENT_KEYS = {
    "point_of_view",
    "tense",
    "facts",
    "actions",
    "entities",
    "dialogue",
    "numerals",
    "sensory_details",
    "approximate_word_count",
}
_GENERATION_KEYS = {
    "backend",
    "backend_version",
    "model",
    "model_revision",
    "prompt_id",
    "prompt_sha256",
    "generator_contract_sha256",
    "run_config_sha256",
    "temperature",
    "seed",
    "attempt",
    "request_id",
    "generated_at",
    "response_sha256",
    "usage",
}
_USAGE_KEYS = {"input_tokens", "output_tokens", "cost_microusd"}
_QUALITY_KEYS = {
    "semantic_similarity",
    "lexical_overlap",
    "length_ratio",
    "stylometric_delta",
    "dialogue_preserved",
    "numerals_preserved",
    "entities_preserved",
    "passed",
    "reasons",
    "calibration_sha256",
}
_REVIEW_KEYS = {
    "reviewer",
    "reviewed_at",
    "rubric_version",
    "accepted",
    "issue_codes",
    "notes",
}
_RUN_MANIFEST_KEYS = {
    "schema_version",
    "run_id",
    "corpus_sha256",
    "register_map_sha256",
    "split_manifest_sha256",
    "extraction_prompt_sha256",
    "extraction_prompt_id",
    "drafter_prompt_sha256",
    "drafter_prompt_id",
    "generator_config_sha256",
    "generator_contract_sha256",
    "backend",
    "backend_version",
    "model",
    "model_revision",
    "generation",
    "created_at",
}
_RUN_GENERATION_KEYS = {
    "variant",
    "lexical_copy_ceiling",
    "min_length_ratio",
    "max_length_ratio",
    "concurrency",
    "max_items",
    "max_failures",
}
_QUALITY_MANIFEST_KEYS = {
    "schema_version",
    "quality_contract_version",
    "quality_config_sha256",
    "quality_code_sha256",
    "calibration_sha256",
    "near_contamination_threshold",
    "generation_manifest_sha256",
    "split_manifest_sha256",
    "pair_count",
    "pairs",
    "retention",
}
_REVIEW_MANIFEST_KEYS = {
    "schema_version",
    "review_contract_version",
    "quality_manifest_sha256",
    "review_source_sha256",
    "review_code_sha256",
    "pair_count",
    "pairs",
}


class SchemaError(ValueError):
    """A canonical mirror or split record violates its versioned contract."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        try:
            parent_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            parent_fd = None
        if parent_fd is not None:
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: str | Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_json_bytes(value))


def _object(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemaError(f"{label} must be an object")
    missing = sorted(keys - set(value))
    unknown = sorted(set(value) - keys)
    if missing:
        raise SchemaError(f"{label} is missing fields: {', '.join(missing)}")
    if unknown:
        raise SchemaError(f"{label} has unknown fields: {', '.join(unknown)}")
    return value


def _string(value: Any, label: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        qualifier = "string" if empty else "nonempty string"
        raise SchemaError(f"{label} must be a {qualifier}")
    return value


def _optional_string(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _string(value, label)


def _nonnegative_int(
    value: Any,
    label: str,
    *,
    positive: bool = False,
    maximum: int | None = None,
) -> int:
    minimum = 1 if positive else 0
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        suffix = f" and <= {maximum}" if maximum is not None else ""
        raise SchemaError(f"{label} must be an integer >= {minimum}{suffix}")
    return value


def _optional_nonnegative_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    return _nonnegative_int(value, label, maximum=2**64 - 1)


def _optional_bool(value: Any, label: str) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise SchemaError(f"{label} must be true, false, or null")
    return value


def _optional_number(value: Any, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SchemaError(f"{label} must be a finite number or null")
    return float(value)


def _sha256(value: Any, label: str) -> str:
    text = _string(value, label)
    if _SHA256_RE.fullmatch(text) is None:
        raise SchemaError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise SchemaError(f"{label} must be an array of strings")
    return value


def _iso_datetime(value: Any, label: str) -> str:
    text = _string(value, label)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SchemaError(f"{label} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise SchemaError(f"{label} must include a timezone")
    return text


def mirror_pair_id(
    target_sha256: str,
    register_id: str,
    generator_contract_sha256: str,
    variant: int,
    schema_version: int = MIRROR_RECORD_SCHEMA_VERSION,
) -> str:
    material = (
        f"{target_sha256}\0{register_id}\0{generator_contract_sha256}\0{variant}\0{schema_version}"
    )
    return "pair_" + sha256_bytes(material.encode("utf-8"))[:32]


def _validate_rights(value: Any, label: str) -> None:
    rights = _object(value, _RIGHTS_KEYS, label)
    if rights["basis"] not in RIGHTS_BASES:
        raise SchemaError(f"{label}.basis is invalid: {rights['basis']!r}")
    for key in ("license_id", "license_url", "jurisdiction", "evidence_reference"):
        _optional_string(rights[key], f"{label}.{key}")
    _optional_bool(rights["redistribution_allowed"], f"{label}.redistribution_allowed")
    _optional_bool(rights["commercial_use_allowed"], f"{label}.commercial_use_allowed")


def _validate_source(value: Any, label: str, target_sha256: str) -> None:
    source = _object(value, _SOURCE_KEYS, label)
    for key in ("corpus_id", "paragraph_id", "author", "work", "work_id"):
        _string(source[key], f"{label}.{key}")
    _nonnegative_int(source["index"], f"{label}.index", maximum=2**32 - 1)
    if _sha256(source["target_sha256"], f"{label}.target_sha256") != target_sha256:
        raise SchemaError(f"{label}.target_sha256 does not match target_sha256")
    _optional_string(source["preceding_id"], f"{label}.preceding_id")
    _optional_string(source["following_id"], f"{label}.following_id")
    _validate_rights(source["rights"], f"{label}.rights")


def _validate_register(value: Any, label: str) -> None:
    register = _object(value, _REGISTER_KEYS, label)
    for key in _REGISTER_KEYS:
        _string(register[key], f"{label}.{key}", empty=key == "description")


def _validate_content(value: Any, label: str) -> None:
    content = _object(value, _CONTENT_KEYS, label)
    _string(content["point_of_view"], f"{label}.point_of_view", empty=True)
    _string(content["tense"], f"{label}.tense", empty=True)
    for key in (
        "facts",
        "actions",
        "entities",
        "dialogue",
        "numerals",
        "sensory_details",
    ):
        _string_list(content[key], f"{label}.{key}")
    _nonnegative_int(
        content["approximate_word_count"],
        f"{label}.approximate_word_count",
        maximum=2**32 - 1,
    )


def _validate_generation(value: Any, label: str) -> None:
    generation = _object(value, _GENERATION_KEYS, label)
    for key in ("backend", "model", "prompt_id"):
        _string(generation[key], f"{label}.{key}")
    for key in ("backend_version", "model_revision", "request_id"):
        _optional_string(generation[key], f"{label}.{key}")
    for key in (
        "prompt_sha256",
        "generator_contract_sha256",
        "run_config_sha256",
        "response_sha256",
    ):
        _sha256(generation[key], f"{label}.{key}")
    _optional_number(generation["temperature"], f"{label}.temperature")
    _optional_nonnegative_int(generation["seed"], f"{label}.seed")
    _nonnegative_int(generation["attempt"], f"{label}.attempt", positive=True, maximum=2**32 - 1)
    _iso_datetime(generation["generated_at"], f"{label}.generated_at")
    usage = _object(generation["usage"], _USAGE_KEYS, f"{label}.usage")
    for key in _USAGE_KEYS:
        _optional_nonnegative_int(usage[key], f"{label}.usage.{key}")


def _validate_quality(value: Any, label: str) -> None:
    quality = _object(value, _QUALITY_KEYS, label)
    for key in ("semantic_similarity", "lexical_overlap", "length_ratio", "stylometric_delta"):
        _optional_number(quality[key], f"{label}.{key}")
    for key in ("dialogue_preserved", "numerals_preserved", "entities_preserved"):
        _optional_bool(quality[key], f"{label}.{key}")
    if not isinstance(quality["passed"], bool):
        raise SchemaError(f"{label}.passed must be true or false")
    _string_list(quality["reasons"], f"{label}.reasons")
    calibration = quality["calibration_sha256"]
    if calibration is not None:
        _sha256(calibration, f"{label}.calibration_sha256")


def _validate_reviews(value: Any, label: str) -> None:
    if not isinstance(value, list):
        raise SchemaError(f"{label} must be an array")
    for index, item in enumerate(value):
        review_label = f"{label}[{index}]"
        review = _object(item, _REVIEW_KEYS, review_label)
        _string(review["reviewer"], f"{review_label}.reviewer")
        _iso_datetime(review["reviewed_at"], f"{review_label}.reviewed_at")
        _string(review["rubric_version"], f"{review_label}.rubric_version")
        if not isinstance(review["accepted"], bool):
            raise SchemaError(f"{review_label}.accepted must be true or false")
        _string_list(review["issue_codes"], f"{review_label}.issue_codes")
        _optional_string(review["notes"], f"{review_label}.notes")


def validate_mirror_record(value: Any, *, path: Path | None = None) -> dict[str, Any]:
    record = _object(value, _RECORD_KEYS, "mirror record")
    if (
        isinstance(record["schema_version"], bool)
        or not isinstance(record["schema_version"], int)
        or record["schema_version"] != MIRROR_RECORD_SCHEMA_VERSION
    ):
        raise SchemaError(f"unsupported mirror schema_version: {record['schema_version']!r}")
    pair_id = _string(record["pair_id"], "mirror record.pair_id")
    if _PAIR_ID_RE.fullmatch(pair_id) is None:
        raise SchemaError(f"unsafe or malformed pair_id: {pair_id!r}")
    if path is not None and path.name != f"{pair_id}.json":
        raise SchemaError(f"pair filename {path.name!r} does not match pair_id {pair_id!r}")
    split = record["split"]
    if split not in SPLITS:
        raise SchemaError(f"mirror record.split is invalid: {split!r}")
    variant = _nonnegative_int(record["variant"], "mirror record.variant", maximum=2**16 - 1)
    input_text = _string(record["input_text"], "mirror record.input_text")
    target_text = _string(record["target_text"], "mirror record.target_text")
    input_hash = _sha256(record["input_sha256"], "mirror record.input_sha256")
    target_hash = _sha256(record["target_sha256"], "mirror record.target_sha256")
    if sha256_bytes(input_text.encode("utf-8")) != input_hash:
        raise SchemaError(f"{pair_id}: input_sha256 does not match input_text")
    if sha256_bytes(target_text.encode("utf-8")) != target_hash:
        raise SchemaError(f"{pair_id}: target_sha256 does not match target_text")
    _validate_source(record["source"], "mirror record.source", target_hash)
    _validate_register(record["register"], "mirror record.register")
    _validate_content(record["content_mirror"], "mirror record.content_mirror")
    _validate_generation(record["generation"], "mirror record.generation")
    expected_pair_id = mirror_pair_id(
        target_hash,
        record["register"]["id"],
        record["generation"]["generator_contract_sha256"],
        variant,
        record["schema_version"],
    )
    if pair_id != expected_pair_id:
        raise SchemaError(f"{pair_id}: pair_id mismatch; expected {expected_pair_id}")
    _validate_quality(record["quality"], "mirror record.quality")
    if record["disposition"] not in DISPOSITIONS:
        raise SchemaError(f"mirror record.disposition is invalid: {record['disposition']!r}")
    _validate_reviews(record["reviews"], "mirror record.reviews")
    return record


@dataclass(frozen=True)
class PairDocument:
    path: Path
    record: dict[str, Any]
    immutable_sha256: str

    @property
    def pair_id(self) -> str:
        return self.record["pair_id"]


def immutable_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: copy.deepcopy(value) for key, value in record.items() if key not in MUTABLE_FIELDS}


def immutable_sha256(record: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(immutable_record(record)))


def pair_directory(run_dir: str | Path) -> Path:
    run = Path(run_dir).resolve(strict=False)
    canonical = run / "mirrors" / "pairs"
    if canonical.is_dir():
        return canonical
    raise SchemaError(f"canonical mirror pair directory is missing: {canonical}")


def _load_run_manifest(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    path = Path(run_dir).resolve(strict=False) / "mirrors" / "run-manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SchemaError(f"cannot parse canonical mirror run manifest {path}: {exc}") from exc
    manifest = _object(value, _RUN_MANIFEST_KEYS, "mirror run manifest")
    if manifest["schema_version"] != 1:
        raise SchemaError("unsupported mirror run manifest.schema_version")
    for key in (
        "corpus_sha256",
        "register_map_sha256",
        "split_manifest_sha256",
        "extraction_prompt_sha256",
        "drafter_prompt_sha256",
        "generator_config_sha256",
        "generator_contract_sha256",
    ):
        _sha256(manifest[key], f"mirror run manifest.{key}")
    for key in (
        "run_id",
        "extraction_prompt_id",
        "drafter_prompt_id",
        "backend",
        "model",
    ):
        _string(manifest[key], f"mirror run manifest.{key}")
    for key in ("backend_version", "model_revision"):
        _optional_string(manifest[key], f"mirror run manifest.{key}")
    _iso_datetime(manifest["created_at"], "mirror run manifest.created_at")
    generation = _object(
        manifest["generation"], _RUN_GENERATION_KEYS, "mirror run manifest.generation"
    )
    _nonnegative_int(generation["variant"], "mirror run manifest.generation.variant")
    _nonnegative_int(
        generation["concurrency"], "mirror run manifest.generation.concurrency", positive=True
    )
    for key in ("max_items", "max_failures"):
        _optional_nonnegative_int(generation[key], f"mirror run manifest.generation.{key}")
    for key in ("lexical_copy_ceiling", "min_length_ratio", "max_length_ratio"):
        number = _optional_number(generation[key], f"mirror run manifest.generation.{key}")
        if number is None:
            raise SchemaError(f"mirror run manifest.generation.{key} must be a finite number")
    if not 0 <= generation["lexical_copy_ceiling"] <= 1:
        raise SchemaError("mirror run manifest.generation.lexical_copy_ceiling is invalid")
    if not 0 < generation["min_length_ratio"] <= generation["max_length_ratio"]:
        raise SchemaError("mirror run manifest generation length ratios are invalid")
    return path, value


def load_pair_documents(run_dir: str | Path) -> list[PairDocument]:
    directory = pair_directory(run_dir)
    _run_manifest_path, run_manifest = _load_run_manifest(run_dir)
    generator_contract_sha256 = run_manifest["generator_contract_sha256"]
    unexpected = sorted(
        path.name
        for path in directory.iterdir()
        if path.is_symlink() or not path.is_file() or path.suffix != ".json"
    )
    if unexpected:
        raise SchemaError(
            f"unexpected entries in canonical pair directory {directory}: {', '.join(unexpected)}"
        )
    documents: list[PairDocument] = []
    seen: set[str] = set()
    for path in sorted(directory.glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SchemaError(f"cannot parse canonical pair {path}: {exc}") from exc
        record = validate_mirror_record(value, path=path)
        pair_id = record["pair_id"]
        if record["generation"]["generator_contract_sha256"] != generator_contract_sha256:
            raise SchemaError(
                f"{pair_id}: generator contract hash disagrees with mirror run manifest"
            )
        if pair_id in seen:
            raise SchemaError(f"duplicate pair_id: {pair_id}")
        seen.add(pair_id)
        documents.append(PairDocument(path, record, immutable_sha256(record)))
    if not documents:
        raise SchemaError(f"no canonical mirror records found in {directory}")
    return documents


def update_mutable_fields(
    document: PairDocument,
    *,
    quality: dict[str, Any] | None = None,
    disposition: str | None = None,
    reviews: list[dict[str, Any]] | None = None,
) -> PairDocument:
    current = validate_mirror_record(
        json.loads(document.path.read_text(encoding="utf-8")), path=document.path
    )
    if immutable_sha256(current) != document.immutable_sha256:
        raise SchemaError(f"immutable fields changed concurrently for {document.pair_id}")
    updated = copy.deepcopy(current)
    if quality is not None:
        updated["quality"] = quality
    if disposition is not None:
        updated["disposition"] = disposition
    if reviews is not None:
        updated["reviews"] = reviews
    validate_mirror_record(updated, path=document.path)
    if immutable_sha256(updated) != document.immutable_sha256:
        raise SchemaError(f"attempted immutable field update for {document.pair_id}")
    atomic_write_json(document.path, updated)
    return PairDocument(document.path, updated, document.immutable_sha256)


@dataclass(frozen=True)
class SplitAssignment:
    paragraph_id: str
    work_id: str
    component_id: str
    split: str


def discover_split_manifest(run_dir: str | Path, explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        candidate = Path(explicit).resolve(strict=False)
        if not candidate.is_file():
            raise SchemaError(f"split manifest is missing: {candidate}")
        return candidate
    run = Path(run_dir).resolve(strict=False)
    candidates = (
        run / "artifacts" / "split-manifest.jsonl",
        run / "split-manifest.jsonl",
        run / "mirrors" / "split-manifest.jsonl",
    )
    matches = [path for path in candidates if path.is_file()]
    if not matches:
        joined = ", ".join(str(path) for path in candidates)
        raise SchemaError(f"verified split manifest is required; checked: {joined}")
    if len(matches) > 1:
        digests = {sha256_file(path) for path in matches}
        if len(digests) != 1:
            raise SchemaError(
                "multiple split manifests disagree: " + ", ".join(str(path) for path in matches)
            )
    return matches[0]


def validate_split_manifest_provenance(run_dir: str | Path, split_manifest: str | Path) -> None:
    _mirror_manifest, value = _load_run_manifest(run_dir)
    expected = _sha256(
        value.get("split_manifest_sha256"),
        "mirror run manifest.split_manifest_sha256",
    )
    actual = sha256_file(split_manifest)
    if actual != expected:
        raise SchemaError(
            f"split manifest hash mismatch: run records {expected}, current file is {actual}"
        )


def load_split_assignments(path: str | Path) -> dict[str, SplitAssignment]:
    source = Path(path)
    assignments: dict[str, SplitAssignment] = {}
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaError(f"invalid split JSONL at {source}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise SchemaError(f"{source}:{line_number}: split row must be an object")
            required = ("paragraph_id", "work_id", "component_id", "split")
            missing = [key for key in required if key not in row]
            if missing:
                raise SchemaError(f"{source}:{line_number}: split row missing {', '.join(missing)}")
            paragraph_id, work_id, component_id = (
                _string(row[key], f"{source}:{line_number}.{key}") for key in required[:3]
            )
            split = row["split"]
            if split not in SPLITS:
                raise SchemaError(f"{source}:{line_number}: invalid split {split!r}")
            assignment = SplitAssignment(paragraph_id, work_id, component_id, split)
            existing = assignments.get(paragraph_id)
            if existing is not None and existing != assignment:
                raise SchemaError(f"conflicting split rows for paragraph_id {paragraph_id}")
            assignments[paragraph_id] = assignment
    if not assignments:
        raise SchemaError(f"split manifest is empty: {source}")
    return assignments


def validate_split_integrity(
    documents: list[PairDocument], assignments: dict[str, SplitAssignment]
) -> None:
    group_splits: dict[tuple[str, str], str] = {}
    for document in documents:
        record = document.record
        source = record["source"]
        paragraph_id = source["paragraph_id"]
        assignment = assignments.get(paragraph_id)
        if assignment is None:
            raise SchemaError(f"{document.pair_id}: paragraph absent from split manifest")
        if assignment.work_id != source["work_id"]:
            raise SchemaError(
                f"{document.pair_id}: work_id disagrees with split manifest "
                f"({source['work_id']!r} != {assignment.work_id!r})"
            )
        if assignment.split != record["split"]:
            raise SchemaError(
                f"{document.pair_id}: split disagrees with split manifest "
                f"({record['split']!r} != {assignment.split!r})"
            )
        groups = {
            ("work", source["work_id"]),
            ("component", assignment.component_id),
            ("paragraph", paragraph_id),
            ("target", record["target_sha256"]),
        }
        for group in groups:
            existing = group_splits.setdefault(group, record["split"])
            if existing != record["split"]:
                raise SchemaError(
                    f"split leakage: {group[0]} {group[1]!r} occurs in "
                    f"both {existing!r} and {record['split']!r}"
                )


def pair_set_sha256(pair_artifacts: list[dict[str, str]]) -> str:
    """Mirror Rust generation-manifest artifact ordering and framing exactly."""
    material = bytearray()
    for artifact in pair_artifacts:
        material.extend(artifact["pair_id"].encode("utf-8"))
        material.append(0)
        material.extend(artifact["path"].encode("utf-8"))
        material.append(0)
        material.extend(artifact["sha256"].encode("utf-8"))
        material.extend(b"\n")
    return sha256_bytes(bytes(material))


def verify_generation_manifest(
    run_dir: str | Path,
    documents: list[PairDocument],
    *,
    verify_pair_bytes: bool = True,
) -> Path:
    run = Path(run_dir).resolve(strict=False)
    path = run / "mirrors" / "generation-manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SchemaError(f"cannot parse generation manifest {path}: {exc}") from exc
    required = {
        "schema_version",
        "run_id",
        "run_manifest_sha256",
        "generator_contract_sha256",
        "pair_set_sha256",
        "pair_count",
        "pending_quality",
        "needs_review",
        "accepted",
        "rejected",
        "registers",
        "pairs",
    }
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise SchemaError(f"unsupported generation manifest: {path}")
    if set(value) != required:
        raise SchemaError(f"generation manifest fields do not match schema: {path}")
    if value.get("pair_count") != len(documents):
        raise SchemaError(
            f"generation manifest pair_count mismatch: {value.get('pair_count')} != {len(documents)}"
        )
    run_manifest_path, run_manifest = _load_run_manifest(run)
    expected_run = sha256_file(run_manifest_path)
    if value.get("run_manifest_sha256") != expected_run:
        raise SchemaError("generation manifest run_manifest_sha256 is stale")
    generator_contract = _sha256(
        value.get("generator_contract_sha256"),
        "generation manifest.generator_contract_sha256",
    )
    if generator_contract != run_manifest["generator_contract_sha256"]:
        raise SchemaError("generation manifest generator contract is stale")
    if not isinstance(value.get("run_id"), str) or not value["run_id"].strip():
        raise SchemaError("generation manifest.run_id must be a nonempty string")
    if not isinstance(value.get("registers"), dict):
        raise SchemaError("generation manifest.registers must be an object")
    for key in ("pair_count", "pending_quality", "needs_review", "accepted", "rejected"):
        _nonnegative_int(value.get(key), f"generation manifest.{key}")
    pairs = value.get("pairs")
    if not isinstance(pairs, list):
        raise SchemaError("generation manifest.pairs must be an array")
    expected_documents = {document.pair_id: document for document in documents}
    artifacts: list[dict[str, str]] = []
    for index, raw in enumerate(pairs):
        artifact = _object(
            raw, {"pair_id", "path", "sha256"}, f"generation manifest.pairs[{index}]"
        )
        pair_id = _string(artifact["pair_id"], f"generation manifest.pairs[{index}].pair_id")
        if _PAIR_ID_RE.fullmatch(pair_id) is None or pair_id not in expected_documents:
            raise SchemaError(f"generation manifest contains unknown pair_id: {pair_id!r}")
        expected_path = f"pairs/{pair_id}.json"
        if artifact["path"] != expected_path:
            raise SchemaError(f"generation manifest path mismatch for {pair_id}")
        digest = _sha256(artifact["sha256"], f"generation manifest.pairs[{index}].sha256")
        if verify_pair_bytes and digest != sha256_file(expected_documents[pair_id].path):
            raise SchemaError(f"generation manifest pair byte hash mismatch for {pair_id}")
        artifacts.append({"pair_id": pair_id, "path": expected_path, "sha256": digest})
    if [artifact["pair_id"] for artifact in artifacts] != sorted(expected_documents):
        raise SchemaError("generation manifest pairs must be unique and sorted by pair_id")
    expected_pair_set = pair_set_sha256(artifacts)
    if value.get("pair_set_sha256") != expected_pair_set:
        raise SchemaError("generation manifest pair_set_sha256 does not match pair artifacts")
    if verify_pair_bytes:
        observed_counts = {disposition: 0 for disposition in DISPOSITIONS}
        for document in documents:
            observed_counts[document.record["disposition"]] += 1
        for disposition in DISPOSITIONS:
            if value[disposition] != observed_counts[disposition]:
                raise SchemaError(f"generation manifest {disposition} count mismatch")
    return path


def pair_state_rows(documents: list[PairDocument]) -> list[dict[str, Any]]:
    return [
        {
            "pair_id": document.pair_id,
            "pair_file_sha256": sha256_file(document.path),
            "immutable_sha256": document.immutable_sha256,
            "quality_sha256": sha256_bytes(canonical_json_bytes(document.record["quality"])),
            "disposition": document.record["disposition"],
        }
        for document in sorted(documents, key=lambda item: item.pair_id)
    ]


def _state_manifest_matches(value: Any, documents: list[PairDocument], label: str) -> None:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise SchemaError(f"unsupported {label}")
    if value.get("pair_count") != len(documents):
        raise SchemaError(f"{label} pair_count mismatch")
    if value.get("pairs") != pair_state_rows(documents):
        raise SchemaError(f"{label} does not match current canonical pair bytes/dispositions")


def _validate_quality_manifest(value: Any) -> dict[str, Any]:
    manifest = _object(value, _QUALITY_MANIFEST_KEYS, "quality manifest")
    if manifest["schema_version"] != 1:
        raise SchemaError("unsupported quality manifest.schema_version")
    if manifest["quality_contract_version"] != "mirror-quality-v1":
        raise SchemaError("unsupported quality manifest contract")
    for key in (
        "quality_config_sha256",
        "quality_code_sha256",
        "calibration_sha256",
        "generation_manifest_sha256",
        "split_manifest_sha256",
    ):
        _sha256(manifest[key], f"quality manifest.{key}")
    threshold = _optional_number(
        manifest["near_contamination_threshold"],
        "quality manifest.near_contamination_threshold",
    )
    if threshold is None or not 0 < threshold <= 1:
        raise SchemaError("quality manifest.near_contamination_threshold must be in (0, 1]")
    _nonnegative_int(manifest["pair_count"], "quality manifest.pair_count")
    if not isinstance(manifest["pairs"], list):
        raise SchemaError("quality manifest.pairs must be an array")
    if not isinstance(manifest["retention"], dict):
        raise SchemaError("quality manifest.retention must be an object")
    return manifest


def _validate_review_manifest(value: Any) -> dict[str, Any]:
    manifest = _object(value, _REVIEW_MANIFEST_KEYS, "review manifest")
    if manifest["schema_version"] != 1:
        raise SchemaError("unsupported review manifest.schema_version")
    if manifest["review_contract_version"] != "mirror-review-v1":
        raise SchemaError("unsupported review manifest contract")
    for key in ("quality_manifest_sha256", "review_source_sha256", "review_code_sha256"):
        _sha256(manifest[key], f"review manifest.{key}")
    _nonnegative_int(manifest["pair_count"], "review manifest.pair_count")
    if not isinstance(manifest["pairs"], list):
        raise SchemaError("review manifest.pairs must be an array")
    return manifest


def load_quality_manifest(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    path = Path(run_dir).resolve(strict=False) / "mirrors" / "quality-manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SchemaError(f"cannot parse quality manifest {path}: {exc}") from exc
    return path, _validate_quality_manifest(value)


def verify_pair_state_manifest(
    run_dir: str | Path,
    documents: list[PairDocument],
    *,
    split_manifest: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Authorize current mutable state through quality or its review successor."""

    run = Path(run_dir).resolve(strict=False)
    quality_path, quality = load_quality_manifest(run)
    generation_path = run / "mirrors" / "generation-manifest.json"
    split_path = discover_split_manifest(run, split_manifest)
    if quality.get("generation_manifest_sha256") != sha256_file(generation_path):
        raise SchemaError("quality manifest does not match the current generation manifest")
    if quality.get("split_manifest_sha256") != sha256_file(split_path):
        raise SchemaError("quality manifest does not match the current split manifest")
    try:
        _state_manifest_matches(quality, documents, "quality manifest")
        return quality_path, quality
    except SchemaError as quality_error:
        review_path = run / "mirrors" / "review-manifest.json"
        if not review_path.is_file():
            raise quality_error
        try:
            review = _validate_review_manifest(json.loads(review_path.read_text(encoding="utf-8")))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SchemaError(f"cannot parse review manifest {review_path}: {exc}") from exc
        if review.get("quality_manifest_sha256") != sha256_file(quality_path):
            raise SchemaError("review manifest is not based on the current quality manifest")
        _state_manifest_matches(review, documents, "review manifest")
        return review_path, review


def write_quality_manifest(
    run_dir: str | Path,
    documents: list[PairDocument],
    *,
    quality_config_sha256: str,
    quality_code_sha256: str,
    split_manifest: str | Path,
    verified_generation_sha256: str,
    calibration_sha256: str,
    near_contamination_threshold: float,
    retention: dict[str, Any],
) -> Path:
    run = Path(run_dir).resolve(strict=False)
    generation_path = run / "mirrors" / "generation-manifest.json"
    if sha256_file(generation_path) != verified_generation_sha256:
        raise SchemaError("generation manifest changed after pre-mutation verification")
    path = run / "mirrors" / "quality-manifest.json"
    value = {
        "schema_version": 1,
        "quality_contract_version": "mirror-quality-v1",
        "quality_config_sha256": quality_config_sha256,
        "quality_code_sha256": quality_code_sha256,
        "calibration_sha256": calibration_sha256,
        "near_contamination_threshold": near_contamination_threshold,
        "generation_manifest_sha256": sha256_file(generation_path),
        "split_manifest_sha256": sha256_file(split_manifest),
        "pair_count": len(documents),
        "pairs": pair_state_rows(documents),
        "retention": retention,
    }
    atomic_write_json(path, value)
    return path


def write_review_manifest(
    run_dir: str | Path,
    documents: list[PairDocument],
    *,
    review_source_sha256: str,
    review_code_sha256: str,
) -> Path:
    run = Path(run_dir).resolve(strict=False)
    quality_path = run / "mirrors" / "quality-manifest.json"
    if not quality_path.is_file():
        raise SchemaError(f"quality manifest is required before review: {quality_path}")
    path = run / "mirrors" / "review-manifest.json"
    value = {
        "schema_version": 1,
        "review_contract_version": "mirror-review-v1",
        "quality_manifest_sha256": sha256_file(quality_path),
        "review_source_sha256": review_source_sha256,
        "review_code_sha256": review_code_sha256,
        "pair_count": len(documents),
        "pairs": pair_state_rows(documents),
    }
    atomic_write_json(path, value)
    return path
