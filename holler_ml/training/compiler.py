"""Deterministic compiler from canonical mirrors to provider JSONL."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from holler_ml.training.quality import QualityError, contamination_reasons
from holler_ml.training.revision_contract import (
    REVISION_CONTRACT_VERSION,
    training_messages_with_description,
)
from holler_ml.training.schema import (
    PairDocument,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_bytes,
    discover_split_manifest,
    load_pair_documents,
    load_quality_manifest,
    load_split_assignments,
    sha256_bytes,
    sha256_file,
    validate_split_integrity,
    validate_split_manifest_provenance,
    verify_pair_state_manifest,
)

COMPILER_CONTRACT_VERSION = "mirror-compiler-v1"
DATASET_MANIFEST_SCHEMA_VERSION = 1
_SAFE_REGISTER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


class CompilerError(ValueError):
    """Canonical pairs cannot be assembled without violating a dataset invariant."""


@dataclass(frozen=True)
class CompilerConfig:
    minimum_examples_per_register: int = 10
    require_human_review: bool = False
    allow_statutory_exception: bool = False

    def validate(self) -> None:
        if self.minimum_examples_per_register < 1:
            raise CompilerError("minimum_examples_per_register must be positive")

    @property
    def digest(self) -> str:
        payload = json.dumps(
            {
                "contract": COMPILER_CONTRACT_VERSION,
                "minimum_examples_per_register": self.minimum_examples_per_register,
                "require_human_review": self.require_human_review,
                "allow_statutory_exception": self.allow_statutory_exception,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _code_sha256() -> str:
    names = ("compiler.py", "revision_contract.py", "schema.py")
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _rights_allowed(record: dict, config: CompilerConfig) -> bool:
    rights = record["source"]["rights"]
    basis = rights["basis"]
    if basis == "public_domain":
        return True
    if basis in {"licensed", "user_owned"}:
        return rights["redistribution_allowed"] is True and rights["commercial_use_allowed"] is True
    if basis == "statutory_exception":
        return config.allow_statutory_exception and bool(rights["evidence_reference"])
    return False


def _jsonl_bytes(rows: list[dict]) -> bytes:
    return b"".join(canonical_json_bytes(row) for row in rows)


def _input_pairs_sha256(documents: list[PairDocument]) -> str:
    digest = hashlib.sha256()
    for document in sorted(documents, key=lambda item: item.pair_id):
        file_digest = sha256_file(document.path)
        digest.update(document.pair_id.encode("utf-8"))
        digest.update(bytes.fromhex(file_digest))
    return digest.hexdigest()


def _provenance_row(document: PairDocument, component_id: str) -> dict:
    record = document.record
    return {
        "pair_id": document.pair_id,
        "split": record["split"],
        "variant": record["variant"],
        "input_sha256": record["input_sha256"],
        "target_sha256": record["target_sha256"],
        "source": record["source"],
        "source_component_id": component_id,
        "register": record["register"],
        "generation": record["generation"],
        "quality": record["quality"],
        "reviews": record["reviews"],
        "immutable_sha256": document.immutable_sha256,
    }


@dataclass(frozen=True)
class AssemblySummary:
    output_dir: Path
    registers: int
    pairs: int
    files: int
    manifest_sha256: str


def assemble_run(
    run_dir: str | Path,
    config: CompilerConfig = CompilerConfig(),
    *,
    split_manifest: str | Path | None = None,
    output_dir: str | Path | None = None,
    strict: bool = False,
) -> AssemblySummary:
    """Compile accepted human-target pairs; publish the global manifest last."""

    config.validate()
    run = Path(run_dir).resolve(strict=False)
    destination = (
        Path(output_dir).resolve(strict=False) if output_dir is not None else run / "datasets"
    )
    documents = load_pair_documents(run)
    state_manifest_path, _state_manifest = verify_pair_state_manifest(
        run, documents, split_manifest=split_manifest
    )
    _quality_manifest_path, quality_manifest = load_quality_manifest(run)
    split_path = discover_split_manifest(run, split_manifest)
    validate_split_manifest_provenance(run, split_path)
    assignments = load_split_assignments(split_path)
    validate_split_integrity(documents, assignments)
    try:
        corpus_reasons = contamination_reasons(
            documents, quality_manifest["near_contamination_threshold"]
        )
    except QualityError as exc:
        raise CompilerError(f"dataset contamination check failed: {exc}") from exc

    unresolved = [
        document.pair_id
        for document in documents
        if document.record["disposition"] in {"pending_quality", "needs_review"}
    ]
    if strict and unresolved:
        raise CompilerError(
            f"strict assembly rejects {len(unresolved)} unresolved/manual-review pair(s): "
            + ", ".join(unresolved[:5])
        )

    register_metadata: dict[str, dict] = {}
    accepted_by_register: dict[str, list[PairDocument]] = defaultdict(list)
    for document in documents:
        record = document.record
        register = record["register"]
        register_id = register["id"]
        if _SAFE_REGISTER_RE.fullmatch(register_id) is None:
            raise CompilerError(f"unsafe register id for output path: {register_id!r}")
        existing = register_metadata.setdefault(register_id, register)
        if existing != register:
            raise CompilerError(f"inconsistent metadata for register {register_id}")
        if record["disposition"] != "accepted":
            continue
        if reasons := corpus_reasons.get(document.pair_id):
            raise CompilerError(
                f"accepted pair {document.pair_id} violates duplicate gates: " + ", ".join(reasons)
            )
        if not record["quality"]["passed"]:
            raise CompilerError(
                f"accepted pair {document.pair_id} has not passed deterministic quality gates"
            )
        if record["quality"]["reasons"] or record["quality"]["calibration_sha256"] is None:
            raise CompilerError(
                f"accepted pair {document.pair_id} has inconsistent quality provenance"
            )
        stylometric_delta = record["quality"]["stylometric_delta"]
        if stylometric_delta is None or stylometric_delta <= 0:
            raise CompilerError(
                f"accepted pair {document.pair_id} lacks a positive train-derived "
                "register-profile delta"
            )
        if record["quality"]["calibration_sha256"] != quality_manifest["calibration_sha256"]:
            raise CompilerError(
                f"accepted pair {document.pair_id} calibration disagrees with quality manifest"
            )
        if record["reviews"] and not record["reviews"][-1]["accepted"]:
            raise CompilerError(
                f"accepted pair {document.pair_id} contradicts its latest human review"
            )
        if config.require_human_review and (
            not record["reviews"] or not record["reviews"][-1]["accepted"]
        ):
            raise CompilerError(f"accepted pair {document.pair_id} lacks an accepted human review")
        if not _rights_allowed(record, config):
            basis = record["source"]["rights"]["basis"]
            raise CompilerError(
                f"pair {document.pair_id} has no permitted provider-assembly rights ({basis})"
            )
        accepted_by_register[register_id].append(document)

    calibrations = {
        document.record["quality"]["calibration_sha256"]
        for documents in accepted_by_register.values()
        for document in documents
    }
    if len(calibrations) > 1:
        raise CompilerError("accepted pairs mix multiple quality calibration/config digests")
    quality_calibration_sha256 = next(iter(calibrations), None)

    for register_id in sorted(register_metadata):
        train_count = sum(
            document.record["split"] == "train"
            for document in accepted_by_register.get(register_id, [])
        )
        if train_count < config.minimum_examples_per_register:
            raise CompilerError(
                f"register {register_id} has {train_count} accepted training pair(s); "
                f"minimum is {config.minimum_examples_per_register}"
            )

    # Split integrity already prohibits a target hash from spanning test/train.
    # Retain this direct oracle at the compiler boundary, where a future
    # grouping regression would otherwise contaminate provider output.
    train_targets = {
        document.record["target_sha256"]
        for documents in accepted_by_register.values()
        for document in documents
        if document.record["split"] == "train"
    }
    test_targets = {
        document.record["target_sha256"]
        for documents in accepted_by_register.values()
        for document in documents
        if document.record["split"] == "test"
    }
    overlap = sorted(train_targets & test_targets)
    if overlap:
        raise CompilerError(f"test target contamination in training output: {overlap[0]}")

    input_pairs_digest = _input_pairs_sha256(documents)
    code_digest = _code_sha256()
    source_run_manifest = run / "mirrors" / "run-manifest.json"
    source_run_manifest_sha = sha256_file(source_run_manifest)
    files: list[dict] = []
    global_registers: list[dict] = []
    accepted_total = 0

    # All validation above precedes the first output write. Each file is
    # atomically replaced, then the global manifest is replaced last as the
    # commit marker for the complete generation.
    for register_id in sorted(register_metadata):
        register = register_metadata[register_id]
        selected = sorted(accepted_by_register[register_id], key=lambda item: item.pair_id)
        split_entries: dict[str, dict] = {}
        provenance = []
        register_dir = destination / register_id
        for split in ("train", "validation", "test"):
            split_documents = [
                document for document in selected if document.record["split"] == split
            ]
            rows = [
                {
                    "messages": training_messages_with_description(
                        document.record["register"]["name"],
                        document.record["register"]["description"],
                        document.record["input_text"],
                        document.record["target_text"],
                    )
                }
                for document in split_documents
            ]
            payload = _jsonl_bytes(rows)
            output = register_dir / f"{split}.jsonl"
            atomic_write_bytes(output, payload)
            digest = sha256_bytes(payload)
            relative = output.relative_to(destination).as_posix()
            split_entries[split] = {
                "path": relative,
                "sha256": digest,
                "count": len(rows),
                "pair_ids": [document.pair_id for document in split_documents],
                "target_sha256": [document.record["target_sha256"] for document in split_documents],
            }
            files.append({"path": relative, "sha256": digest, "count": len(rows)})
            accepted_total += len(rows)
            for document in split_documents:
                assignment = assignments[document.record["source"]["paragraph_id"]]
                provenance.append(_provenance_row(document, assignment.component_id))

        register_manifest = {
            "schema_version": DATASET_MANIFEST_SCHEMA_VERSION,
            "compiler_contract_version": COMPILER_CONTRACT_VERSION,
            "revision_contract_version": REVISION_CONTRACT_VERSION,
            "register": register,
            "compiler_config_sha256": config.digest,
            "compiler_code_sha256": code_digest,
            "quality_calibration_sha256": quality_calibration_sha256,
            "input_pairs_sha256": input_pairs_digest,
            "pair_state_manifest": {
                "path": str(state_manifest_path),
                "sha256": sha256_file(state_manifest_path),
            },
            "split_manifest": {
                "path": str(split_path),
                "sha256": sha256_file(split_path),
            },
            "splits": split_entries,
            "pairs": sorted(provenance, key=lambda row: row["pair_id"]),
        }
        sidecar = register_dir / "manifest.json"
        sidecar_payload = canonical_json_bytes(register_manifest)
        atomic_write_bytes(sidecar, sidecar_payload)
        sidecar_relative = sidecar.relative_to(destination).as_posix()
        sidecar_digest = sha256_bytes(sidecar_payload)
        files.append({"path": sidecar_relative, "sha256": sidecar_digest})
        global_registers.append(
            {
                "id": register_id,
                "name": register["name"],
                "manifest": sidecar_relative,
                "manifest_sha256": sidecar_digest,
                "counts": {
                    split: split_entries[split]["count"]
                    for split in ("train", "validation", "test")
                },
            }
        )

    global_manifest = {
        "schema_version": DATASET_MANIFEST_SCHEMA_VERSION,
        "compiler_contract_version": COMPILER_CONTRACT_VERSION,
        "revision_contract_version": REVISION_CONTRACT_VERSION,
        "compiler_config_sha256": config.digest,
        "compiler_code_sha256": code_digest,
        "quality_calibration_sha256": quality_calibration_sha256,
        "input_pairs_sha256": input_pairs_digest,
        "pair_state_manifest": {
            "path": str(state_manifest_path),
            "sha256": sha256_file(state_manifest_path),
        },
        "source_run_manifest_sha256": source_run_manifest_sha,
        "split_manifest": {"path": str(split_path), "sha256": sha256_file(split_path)},
        "registers": global_registers,
        "files": sorted(files, key=lambda row: row["path"]),
        "counts": {"registers": len(global_registers), "accepted_pairs": accepted_total},
    }
    manifest_path = destination / "manifest.json"
    atomic_write_json(manifest_path, global_manifest)
    verify_dataset_manifest(manifest_path)
    return AssemblySummary(
        output_dir=destination,
        registers=len(global_registers),
        pairs=accepted_total,
        files=len(files),
        manifest_sha256=sha256_file(manifest_path),
    )


def verify_dataset_manifest(path: str | Path) -> dict:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompilerError(f"cannot read dataset manifest {source}: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise CompilerError(f"unsupported dataset manifest: {source}")
    files = value.get("files")
    if not isinstance(files, list):
        raise CompilerError(f"dataset manifest has no files array: {source}")
    root = source.parent.resolve()
    seen: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise CompilerError(f"invalid dataset file entry in {source}")
        relative = Path(entry["path"])
        candidate = (root / relative).resolve(strict=False)
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise CompilerError(f"dataset path escapes output root: {relative}") from exc
        if entry["path"] in seen:
            raise CompilerError(f"duplicate dataset path: {entry['path']}")
        seen.add(entry["path"])
        expected = entry.get("sha256")
        if not isinstance(expected, str) or sha256_file(candidate) != expected:
            raise CompilerError(f"dataset digest mismatch: {candidate}")
    return value


__all__ = [
    "AssemblySummary",
    "CompilerConfig",
    "CompilerError",
    "assemble_run",
    "verify_dataset_manifest",
]
