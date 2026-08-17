"""Leakage-resistant, deterministic corpus splitting.

Splits are assigned to connected components of complete works. Exact duplicate
paragraphs and high-overlap passages connect their works, so related prose
cannot land on opposite sides of the evaluation boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_TOKEN_RE = re.compile(r"[\w']+", re.UNICODE)


@dataclass(frozen=True)
class SplitConfig:
    seed: str = "hoot-split-v1"
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    near_duplicate_threshold: float = 0.85
    shingle_size: int = 5
    candidate_keys: int = 8

    def validate(self) -> None:
        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be between 0 and 1")
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in [0, 1)")
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train and validation fractions must leave a test split")
        if not 0.0 <= self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be in [0, 1]")
        if self.shingle_size < 1 or self.candidate_keys < 1:
            raise ValueError("shingle_size and candidate_keys must be positive")


class _UnionFind:
    def __init__(self, values: Iterable[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            next_value = self.parent[value]
            self.parent[value] = root
            value = next_value
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        # A stable root keeps the output independent of input ordering.
        low, high = sorted((left_root, right_root))
        self.parent[high] = low


def _normalized_tokens(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_RE.findall(text)]


def _shingles(text: str, size: int) -> frozenset[str]:
    tokens = _normalized_tokens(text)
    if not tokens:
        return frozenset()
    if len(tokens) < size:
        return frozenset({" ".join(tokens)})
    return frozenset(
        " ".join(tokens[index : index + size]) for index in range(len(tokens) - size + 1)
    )


def _candidate_keys(shingles: frozenset[str], count: int) -> tuple[str, ...]:
    hashes = sorted(hashlib.sha256(value.encode("utf-8")).hexdigest() for value in shingles)
    return tuple(hashes[:count])


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _component_split(component_id: str, config: SplitConfig) -> str:
    digest = hashlib.sha256(f"{config.seed}:{component_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10_000
    train_end = round(config.train_fraction * 10_000)
    validation_end = round((config.train_fraction + config.validation_fraction) * 10_000)
    if bucket < train_end:
        return "train"
    if bucket < validation_end:
        return "validation"
    return "test"


def assign_grouped_splits(records: list[dict], config: SplitConfig = SplitConfig()) -> list[dict]:
    """Return records annotated with `component_id` and `split`.

    Required input fields are `work_id`, `paragraph_id`, `text`, and
    `text_sha256`. One paragraph ID may occur only once.
    """

    config.validate()
    required = {"work_id", "paragraph_id", "text", "text_sha256"}
    paragraph_ids: set[str] = set()
    work_ids: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"record {index} must be an object")
        missing = sorted(required - record.keys())
        if missing:
            raise ValueError(f"record {index} is missing fields: {', '.join(missing)}")
        paragraph_id = str(record["paragraph_id"])
        text = record["text"]
        text_sha256 = record["text_sha256"]
        if not isinstance(text, str) or not text:
            raise ValueError(f"record {index}.text must be a nonempty string")
        if not isinstance(text_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", text_sha256):
            raise ValueError(f"record {index}.text_sha256 must be a lowercase SHA-256 digest")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != text_sha256:
            raise ValueError(f"record {index}.text_sha256 does not match text")
        if paragraph_id in paragraph_ids:
            raise ValueError(f"duplicate paragraph_id: {paragraph_id}")
        paragraph_ids.add(paragraph_id)
        work_ids.add(str(record["work_id"]))

    union_find = _UnionFind(sorted(work_ids))

    # Exact duplicates connect all containing works. Recompute a normalized
    # digest instead of trusting external metadata alone.
    exact_owner: dict[str, str] = {}
    prepared: list[tuple[str, str, frozenset[str]]] = []
    for record in sorted(records, key=lambda item: str(item["paragraph_id"])):
        work_id = str(record["work_id"])
        text = str(record["text"])
        normalized = " ".join(_normalized_tokens(text))
        exact_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if owner := exact_owner.get(exact_hash):
            union_find.union(owner, work_id)
        else:
            exact_owner[exact_hash] = work_id
        prepared.append(
            (str(record["paragraph_id"]), work_id, _shingles(text, config.shingle_size))
        )

    # Candidate indexing keeps the near-duplicate comparison sparse. Final
    # union decisions use exact shingle Jaccard, not the candidate hash.
    buckets: dict[str, list[tuple[str, frozenset[str]]]] = {}
    for _paragraph_id, work_id, shingles in prepared:
        candidates: dict[str, frozenset[str]] = {}
        for key in _candidate_keys(shingles, config.candidate_keys):
            for candidate_work, candidate_shingles in buckets.get(key, []):
                if candidate_work != work_id:
                    candidates[candidate_work] = candidate_shingles
        for candidate_work, candidate_shingles in sorted(candidates.items()):
            if _jaccard(shingles, candidate_shingles) >= config.near_duplicate_threshold:
                union_find.union(work_id, candidate_work)
        for key in _candidate_keys(shingles, config.candidate_keys):
            buckets.setdefault(key, []).append((work_id, shingles))

    components: dict[str, list[str]] = {}
    for work_id in sorted(work_ids):
        components.setdefault(union_find.find(work_id), []).append(work_id)

    work_assignment: dict[str, tuple[str, str]] = {}
    for members in components.values():
        material = "\0".join(sorted(members))
        component_id = "component_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
        split = _component_split(component_id, config)
        for work_id in members:
            work_assignment[work_id] = (component_id, split)

    output = []
    for record in sorted(records, key=lambda item: str(item["paragraph_id"])):
        component_id, split = work_assignment[str(record["work_id"])]
        output.append({**record, "component_id": component_id, "split": split})
    return output


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            records.append(value)
    return records


def read_records(path: Path) -> list[dict]:
    """Read a corpus export JSON array or JSONL without guessing row shape."""

    if path.suffix.casefold() == ".jsonl":
        return read_jsonl(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"{path}: expected a JSON array of objects")
    return value


def write_jsonl_atomic(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            parent_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            parent_fd = None
        if parent_fd is not None:
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
    finally:
        temporary.unlink(missing_ok=True)
