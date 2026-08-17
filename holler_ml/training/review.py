"""Explicit, pair-ID-keyed human review exchange for canonical mirrors."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from holler_ml.training.schema import (
    PairDocument,
    discover_split_manifest,
    load_pair_documents,
    load_split_assignments,
    update_mutable_fields,
    validate_split_integrity,
    validate_split_manifest_provenance,
    verify_pair_state_manifest,
    write_review_manifest,
)

REVIEW_RUBRIC_VERSION = "mirror-review-v1"
REVIEW_COLUMNS = (
    "pair_id",
    "register_id",
    "register_name",
    "split",
    "work_id",
    "paragraph_id",
    "input_text",
    "target_text",
    "quality_reasons",
    "decision",
    "issue_codes",
    "notes",
    "reviewer",
    "reviewed_at",
    "rubric_version",
)


class ReviewError(ValueError):
    """A review exchange is incomplete, ambiguous, or unsafe to apply."""


def _risk_key(document: PairDocument) -> tuple:
    quality = document.record["quality"]
    similarity = quality["semantic_similarity"]
    overlap = quality["lexical_overlap"]
    ratio = quality["length_ratio"]
    return (
        document.record["disposition"] != "needs_review",
        -len(quality["reasons"]),
        similarity if similarity is not None else 2.0,
        -(overlap if overlap is not None else -1.0),
        -(abs(ratio - 1.0) if ratio is not None else -1.0),
        document.pair_id,
    )


def select_review_sample(
    documents: list[PairDocument], *, sample_size: int = 50, seed: str = "hoot-review-v1"
) -> list[PairDocument]:
    """Cover every register/work, then fill deterministically by risk and keyed hash."""

    if sample_size < 1:
        raise ReviewError("sample_size must be positive")
    selected: dict[str, PairDocument] = {}
    by_risk = sorted(documents, key=_risk_key)
    for field, nested in (("register", "id"), ("source", "work_id")):
        seen: set[str] = set()
        for document in by_risk:
            value = document.record[field][nested]
            if value not in seen:
                selected[document.pair_id] = document
                seen.add(value)
    for document in by_risk:
        if document.record["disposition"] == "needs_review":
            selected[document.pair_id] = document
    target_size = max(sample_size, len(selected))
    remaining_slots = target_size - len(selected)
    # Reserve half of discretionary capacity for the worst deterministic
    # metrics, then fill the rest with a reproducible keyed random sample.
    worst_count = (remaining_slots + 1) // 2
    for document in by_risk:
        if document.pair_id in selected:
            continue
        if worst_count <= 0:
            break
        selected[document.pair_id] = document
        worst_count -= 1
    remaining = [document for document in documents if document.pair_id not in selected]
    remaining.sort(
        key=lambda document: hashlib.sha256(
            f"{seed}:{document.pair_id}".encode("utf-8")
        ).hexdigest()
    )
    for document in remaining:
        if len(selected) >= target_size:
            break
        selected[document.pair_id] = document
    return [selected[pair_id] for pair_id in sorted(selected)]


def export_review_sample(
    run_dir: str | Path,
    output: str | Path,
    *,
    sample_size: int = 50,
    seed: str = "hoot-review-v1",
    split_manifest: str | Path | None = None,
) -> int:
    documents = load_pair_documents(run_dir)
    verify_pair_state_manifest(run_dir, documents, split_manifest=split_manifest)
    split_path = discover_split_manifest(run_dir, split_manifest)
    validate_split_manifest_provenance(run_dir, split_path)
    assignments = load_split_assignments(split_path)
    validate_split_integrity(documents, assignments)
    selected = select_review_sample(documents, sample_size=sample_size, seed=seed)
    destination = Path(output)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=REVIEW_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for document in selected:
        record = document.record
        latest = record["reviews"][-1] if record["reviews"] else None
        writer.writerow(
            {
                "pair_id": document.pair_id,
                "register_id": record["register"]["id"],
                "register_name": record["register"]["name"],
                "split": record["split"],
                "work_id": record["source"]["work_id"],
                "paragraph_id": record["source"]["paragraph_id"],
                "input_text": record["input_text"],
                "target_text": record["target_text"],
                "quality_reasons": "|".join(record["quality"]["reasons"]),
                "decision": (
                    "accepted" if latest and latest["accepted"] else "rejected" if latest else ""
                ),
                "issue_codes": "|".join(latest["issue_codes"]) if latest else "",
                "notes": latest["notes"] if latest and latest["notes"] else "",
                "reviewer": latest["reviewer"] if latest else "",
                "reviewed_at": latest["reviewed_at"] if latest else "",
                "rubric_version": latest["rubric_version"] if latest else REVIEW_RUBRIC_VERSION,
            }
        )
    from holler_ml.training.schema import atomic_write_bytes

    atomic_write_bytes(destination, buffer.getvalue().encode("utf-8"))
    return len(selected)


@dataclass(frozen=True)
class ReviewImportSummary:
    rows: int
    changed: int
    accepted: int
    rejected: int


def _parse_review_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ReviewError(f"review CSV has no header: {path}")
        missing = sorted(set(REVIEW_COLUMNS) - set(reader.fieldnames))
        if missing:
            raise ReviewError(f"review CSV is missing columns: {', '.join(missing)}")
        rows = list(reader)
    seen: set[str] = set()
    for line_number, row in enumerate(rows, 2):
        pair_id = row["pair_id"].strip()
        if not pair_id:
            raise ReviewError(f"{path}:{line_number}: pair_id is required")
        if pair_id in seen:
            raise ReviewError(f"{path}:{line_number}: duplicate pair_id {pair_id}")
        seen.add(pair_id)
    return rows


def apply_reviews(run_dir: str | Path, review_csv: str | Path) -> ReviewImportSummary:
    documents = load_pair_documents(run_dir)
    verify_pair_state_manifest(run_dir, documents)
    by_id = {document.pair_id: document for document in documents}
    rows = _parse_review_csv(Path(review_csv))
    prepared: list[tuple[PairDocument, dict, str, bool]] = []
    accepted = 0
    rejected = 0
    for row in rows:
        pair_id = row["pair_id"].strip()
        document = by_id.get(pair_id)
        if document is None:
            raise ReviewError(f"review references unknown pair_id: {pair_id}")
        decision = row["decision"].strip().casefold()
        if decision not in {"accepted", "rejected"}:
            raise ReviewError(f"{pair_id}: decision must be accepted or rejected")
        reviewer = row["reviewer"].strip()
        reviewed_at = row["reviewed_at"].strip()
        rubric = row["rubric_version"].strip()
        if not reviewer or not reviewed_at or not rubric:
            raise ReviewError(f"{pair_id}: reviewer, reviewed_at, and rubric_version are required")
        if decision == "accepted" and not document.record["quality"]["passed"]:
            raise ReviewError(f"{pair_id}: human review cannot override failed deterministic gates")
        review = {
            "reviewer": reviewer,
            "reviewed_at": reviewed_at,
            "rubric_version": rubric,
            "accepted": decision == "accepted",
            "issue_codes": sorted(
                {value.strip() for value in row["issue_codes"].split("|") if value.strip()}
            ),
            "notes": row["notes"].strip() or None,
        }
        # Reuse strict schema validation for timestamp and field types before
        # mutating any pair file.
        candidate = dict(document.record)
        candidate["reviews"] = [*document.record["reviews"], review]
        candidate["disposition"] = decision
        from holler_ml.training.schema import validate_mirror_record

        validate_mirror_record(candidate, path=document.path)
        identity = (review["reviewer"], review["reviewed_at"])
        matches = [
            existing
            for existing in document.record["reviews"]
            if (existing["reviewer"], existing["reviewed_at"]) == identity
        ]
        if matches and matches[0] != review:
            raise ReviewError(
                f"{document.pair_id}: conflicting review for reviewer/timestamp {identity}"
            )
        prepared.append((document, review, decision, bool(matches)))
        accepted += decision == "accepted"
        rejected += decision == "rejected"

    changed = 0
    for document, review, disposition, already_present in prepared:
        reviews = list(document.record["reviews"])
        if already_present:
            if document.record["disposition"] != disposition:
                update_mutable_fields(document, disposition=disposition)
                changed += 1
            continue
        reviews.append(review)
        update_mutable_fields(document, reviews=reviews, disposition=disposition)
        changed += 1
    current_documents = load_pair_documents(run_dir)
    source_path = Path(review_csv)
    review_code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    from holler_ml.training.schema import sha256_file

    write_review_manifest(
        run_dir,
        current_documents,
        review_source_sha256=sha256_file(source_path),
        review_code_sha256=review_code,
    )
    return ReviewImportSummary(len(rows), changed, accepted, rejected)


__all__ = [
    "REVIEW_COLUMNS",
    "REVIEW_RUBRIC_VERSION",
    "ReviewError",
    "ReviewImportSummary",
    "apply_reviews",
    "export_review_sample",
    "select_review_sample",
]
