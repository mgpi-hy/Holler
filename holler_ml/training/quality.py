"""Deterministic and optional offline-semantic gates for mirror pairs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from holler_ml.training.schema import (
    PairDocument,
    SchemaError,
    discover_split_manifest,
    load_pair_documents,
    load_split_assignments,
    update_mutable_fields,
    validate_split_integrity,
    validate_split_manifest_provenance,
    verify_generation_manifest,
    verify_pair_state_manifest,
    write_quality_manifest,
)

QUALITY_CONTRACT_VERSION = "mirror-quality-v1"
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_NUMERAL_RE = re.compile(r"(?<!\w)[+-]?(?:\d[\d,]*(?:\.\d+)?%?)(?!\w)")
_PROPER_NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_QUOTE_RE = re.compile(r'"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’')
_FORBIDDEN_OPENERS = (
    "here is the rewritten",
    "here's the rewritten",
    "rewritten paragraph:",
    "certainly!",
    "sure,",
    "as an ai",
)
_REFUSAL_OR_INSTRUCTION_RE = re.compile(
    r"\b(?:i (?:cannot|can't|won't) (?:comply|help|rewrite)|ignore (?:all )?(?:prior|previous) "
    r"instructions|system prompt|you are chatgpt|follow these instructions)\b",
    re.IGNORECASE,
)
_FRONT_MATTER_RE = re.compile(
    r"^(?:title|author|copyright|contents|table of contents|preface|foreword)\s*[:\n]",
    re.IGNORECASE,
)
_CHAPTER_RE = re.compile(r"^(?:chapter|book|part)\s+(?:[ivxlcdm]+|\d+)\b", re.IGNORECASE)
_BIBLIOGRAPHY_RE = re.compile(r"\b(?:bibliography|references|works cited)\b", re.IGNORECASE)
_OCR_RE = re.compile(r"(?:\uFFFD|\[ocr|\b(?:l\s+){4,}|-{5,}|_{5,})", re.IGNORECASE)
_NEGATION_RE = re.compile(r"\b(?:no|not|never|neither|nor|cannot|can't|won't|without)\b", re.I)
_FIRST_PERSON_RE = re.compile(r"\b(?:i|me|my|mine|myself|we|us|our|ours|ourselves)\b", re.I)
_SECOND_PERSON_RE = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.I)
_THIRD_PERSON_RE = re.compile(
    r"\b(?:he|him|his|himself|she|her|hers|herself|they|them|their|theirs|themselves)\b",
    re.I,
)
_CALIBRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "fixtures"
    / "hoot"
    / "mirror-quality-cases.jsonl"
)
_COMMON_CAPITALIZED = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "but",
    "he",
    "her",
    "his",
    "i",
    "if",
    "in",
    "it",
    "its",
    "no",
    "not",
    "on",
    "or",
    "she",
    "that",
    "the",
    "their",
    "they",
    "this",
    "we",
    "when",
    "while",
    "you",
}


class QualityError(ValueError):
    """Quality validation cannot safely complete."""


class SemanticScorer(Protocol):
    def score(self, input_text: str, target_text: str) -> float: ...


@dataclass(frozen=True)
class QualityConfig:
    min_words: int = 5
    min_length_ratio: float = 0.50
    max_length_ratio: float = 1.80
    max_lexical_overlap: float = 0.92
    semantic_min_similarity: float | None = 0.55
    near_contamination_threshold: float = 0.85
    disable_semantic: bool = False
    calibration_path: Path = _CALIBRATION_PATH
    require_human_review: bool = False

    def validate(self) -> None:
        if self.min_words < 1:
            raise QualityError("min_words must be positive")
        if not 0 < self.min_length_ratio <= self.max_length_ratio:
            raise QualityError("length ratio bounds are invalid")
        if not 0 <= self.max_lexical_overlap <= 1:
            raise QualityError("max_lexical_overlap must be in [0, 1]")
        if self.semantic_min_similarity is not None and not (
            -1 <= self.semantic_min_similarity <= 1
        ):
            raise QualityError("semantic_min_similarity must be in [-1, 1]")
        if self.semantic_min_similarity is None and not self.disable_semantic:
            raise QualityError("semantic gate may be disabled only explicitly")
        if self.semantic_min_similarity is not None and self.disable_semantic:
            raise QualityError("disable_semantic conflicts with semantic_min_similarity")
        if not 0 <= self.near_contamination_threshold <= 1:
            raise QualityError("near_contamination_threshold must be in [0, 1]")

    @property
    def calibration(self) -> dict[str, Any]:
        try:
            lines = self.calibration_path.read_text(encoding="utf-8").splitlines()
            rows = [json.loads(line) for line in lines if line.strip()]
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise QualityError(
                f"cannot read quality calibration {self.calibration_path}: {exc}"
            ) from exc
        operating = [row for row in rows if row.get("kind") == "operating_point"]
        labels = {row.get("human_label") for row in rows if row.get("kind") == "labeled_case"}
        if len(operating) != 1 or not {"accept", "reject"}.issubset(labels):
            raise QualityError(
                "quality calibration requires one operating point and labeled accept/reject cases"
            )
        thresholds = operating[0].get("thresholds")
        if not isinstance(thresholds, dict):
            raise QualityError("quality calibration operating point has no thresholds")
        expected = {
            "min_words": self.min_words,
            "min_length_ratio": self.min_length_ratio,
            "max_length_ratio": self.max_length_ratio,
            "max_lexical_overlap": self.max_lexical_overlap,
            "semantic_min_similarity": thresholds.get("semantic_min_similarity")
            if self.disable_semantic
            else self.semantic_min_similarity,
            "near_contamination_threshold": self.near_contamination_threshold,
        }
        if thresholds != expected:
            raise QualityError(
                "quality thresholds differ from the immutable calibration operating point; "
                "provide a new labeled calibration record"
            )
        return operating[0]

    @property
    def calibration_sha256(self) -> str:
        # Hash raw labeled evidence, not merely the chosen numeric config.
        try:
            return hashlib.sha256(self.calibration_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise QualityError(
                f"cannot hash quality calibration {self.calibration_path}: {exc}"
            ) from exc

    @property
    def digest(self) -> str:
        payload = json.dumps(
            {
                "contract": QUALITY_CONTRACT_VERSION,
                "min_words": self.min_words,
                "min_length_ratio": self.min_length_ratio,
                "max_length_ratio": self.max_length_ratio,
                "max_lexical_overlap": self.max_lexical_overlap,
                "semantic_min_similarity": self.semantic_min_similarity,
                "near_contamination_threshold": self.near_contamination_threshold,
                "disable_semantic": self.disable_semantic,
                "calibration_sha256": self.calibration_sha256,
                "require_human_review": self.require_human_review,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class LocalSemanticScorer:
    """A verified, local-only MiniLM scorer; construction never downloads."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        lock_path: str | Path | None = None,
        device: str | None = None,
    ):
        from holler_ml.embedding.model_store import DEFAULT_LOCK_PATH, resolve

        resolved_lock = Path(lock_path) if lock_path is not None else DEFAULT_LOCK_PATH
        snapshot = resolve(model_path, lock_path=resolved_lock)
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            str(snapshot),
            device=device,
            local_files_only=True,
            trust_remote_code=False,
        )

    def score(self, input_text: str, target_text: str) -> float:
        import numpy as np

        vectors = np.asarray(
            self._model.encode(
                [input_text, target_text],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float64,
        )
        if vectors.shape[0] != 2 or not np.isfinite(vectors).all():
            raise QualityError("local semantic model returned invalid vectors")
        similarity = float(np.dot(vectors[0], vectors[1]))
        if not math.isfinite(similarity):
            raise QualityError("local semantic similarity is not finite")
        return max(-1.0, min(1.0, similarity))


def word_tokens(text: str) -> list[str]:
    return [match.group(0).casefold().replace("’", "'") for match in _WORD_RE.finditer(text)]


def lexical_overlap(left: str, right: str) -> float:
    """Cosine similarity of token-count vectors; 1 means a lexical copy."""

    left_counts = Counter(word_tokens(left))
    right_counts = Counter(word_tokens(right))
    if not left_counts or not right_counts:
        return 0.0
    dot = sum(count * right_counts.get(token, 0) for token, count in left_counts.items())
    left_norm = math.sqrt(sum(count * count for count in left_counts.values()))
    right_norm = math.sqrt(sum(count * count for count in right_counts.values()))
    return dot / (left_norm * right_norm)


def _normalized_phrase(value: str) -> str:
    return " ".join(word_tokens(value))


def _contains_phrase(text: str, phrase: str) -> bool:
    normalized_text = " ".join(word_tokens(text))
    normalized_phrase = _normalized_phrase(phrase)
    if not normalized_phrase:
        return True
    return f" {normalized_phrase} " in f" {normalized_text} "


def _target_entities(target: str, explicit: list[str]) -> list[str]:
    entities = {item.strip() for item in explicit if item.strip()}
    for match in _PROPER_NAME_RE.finditer(target):
        value = match.group(0)
        if value.casefold() in _COMMON_CAPITALIZED:
            continue
        preceding = target[: match.start()].rstrip()
        # A lone capitalized sentence opener is too noisy to gate unless the
        # content mirror explicitly classified it as an entity.
        if " " not in value and (not preceding or preceding[-1:] in ".!?"):
            continue
        entities.add(value)
    return sorted(entities, key=lambda value: (value.casefold(), value))


def _target_numerals(target: str, explicit: list[str]) -> list[str]:
    values = {item.strip() for item in explicit if item.strip()}
    values.update(match.group(0) for match in _NUMERAL_RE.finditer(target))
    return sorted(values, key=lambda value: (value.casefold(), value))


def _quoted_contents(text: str) -> set[str]:
    contents = set()
    for match in _QUOTE_RE.finditer(text):
        value = next(group for group in match.groups() if group is not None)
        normalized = _normalized_phrase(value)
        if normalized:
            contents.add(normalized)
    return contents


def _without_quotes(text: str) -> str:
    return _QUOTE_RE.sub(" ", text)


def _point_of_view(text: str) -> set[str]:
    prose = _without_quotes(text)
    found = set()
    if _FIRST_PERSON_RE.search(prose):
        found.add("first")
    if _SECOND_PERSON_RE.search(prose):
        found.add("second")
    if _THIRD_PERSON_RE.search(prose):
        found.add("third")
    return found


def _tense_markers(text: str) -> set[str]:
    prose = _without_quotes(text).casefold()
    tokens = word_tokens(prose)
    found = set()
    if any(token in {"was", "were", "had", "did"} or token.endswith("ed") for token in tokens):
        found.add("past")
    if any(token in {"is", "are", "has", "have", "does", "do"} for token in tokens):
        found.add("present")
    if any(token in {"will", "shall"} for token in tokens):
        found.add("future")
    return found


def _text_anomaly_reasons(text: str, prefix: str) -> list[str]:
    stripped = text.strip()
    lowered = stripped.casefold()
    reasons = []
    if any(0xD800 <= ord(char) <= 0xDFFF or ord(char) in {0xFFFE, 0xFFFF} for char in text):
        reasons.append(f"{prefix}_invalid_unicode")
    if _REFUSAL_OR_INSTRUCTION_RE.search(text):
        reasons.append(f"{prefix}_refusal_or_instruction")
    if _FRONT_MATTER_RE.search(stripped):
        reasons.append(f"{prefix}_front_matter")
    if _CHAPTER_RE.search(stripped):
        reasons.append(f"{prefix}_chapter_heading")
    if _BIBLIOGRAPHY_RE.search(text):
        reasons.append(f"{prefix}_bibliography")
    if _OCR_RE.search(text):
        reasons.append(f"{prefix}_ocr_anomaly")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 4 and len(set(lines)) * 2 <= len(lines):
        reasons.append(f"{prefix}_repeated_lines")
    if lowered.count("http://") + lowered.count("https://") >= 3:
        reasons.append(f"{prefix}_link_anomaly")
    return reasons


def _target_dialogue(target: str, explicit: list[str]) -> list[str]:
    values = {_normalized_phrase(item.strip().strip('"“”‘’')) for item in explicit}
    values.discard("")
    values.update(_quoted_contents(target))
    return sorted(values)


@dataclass(frozen=True)
class QualityResult:
    quality: dict
    disposition: str


def evaluate_pair(
    record: dict,
    config: QualityConfig = QualityConfig(),
    *,
    semantic_scorer: SemanticScorer | None = None,
) -> QualityResult:
    config.validate()
    if config.semantic_min_similarity is not None and semantic_scorer is None:
        raise QualityError("semantic gate requires a verified local semantic scorer")

    input_text = record["input_text"]
    target_text = record["target_text"]
    input_tokens = word_tokens(input_text)
    target_tokens = word_tokens(target_text)
    target_word_count = max(1, len(target_tokens))
    ratio = len(input_tokens) / target_word_count
    overlap = lexical_overlap(input_text, target_text)
    reasons: list[str] = []

    stripped = input_text.strip()
    lowered = stripped.casefold()
    if len(input_tokens) < config.min_words:
        reasons.append("input_too_short")
    if len(target_tokens) < config.min_words:
        reasons.append("target_too_short")
    if any(ord(char) < 32 and char not in "\n\r\t" for char in input_text):
        reasons.append("input_control_character")
    if stripped.startswith("```") or "```" in stripped:
        reasons.append("input_code_fence")
    if any(lowered.startswith(opener) for opener in _FORBIDDEN_OPENERS):
        reasons.append("input_generation_preamble")
    if ratio < config.min_length_ratio:
        reasons.append("length_ratio_below_min")
    if ratio > config.max_length_ratio:
        reasons.append("length_ratio_above_max")
    if overlap > config.max_lexical_overlap:
        reasons.append("lexical_overlap_above_max")
    reasons.extend(_text_anomaly_reasons(input_text, "input"))
    reasons.extend(_text_anomaly_reasons(target_text, "target"))

    content = record["content_mirror"]
    entities = _target_entities(target_text, content["entities"])
    missing_entities = [item for item in entities if not _contains_phrase(input_text, item)]
    entities_preserved = not missing_entities
    if missing_entities:
        reasons.extend(f"missing_entity:{item}" for item in missing_entities)

    numerals = _target_numerals(target_text, content["numerals"])
    missing_numerals = [item for item in numerals if not _contains_phrase(input_text, item)]
    numerals_preserved = not missing_numerals
    if missing_numerals:
        reasons.extend(f"missing_numeral:{item}" for item in missing_numerals)

    required_dialogue = _target_dialogue(target_text, content["dialogue"])
    input_dialogue = _quoted_contents(input_text)
    missing_dialogue = [item for item in required_dialogue if item not in input_dialogue]
    dialogue_preserved = not missing_dialogue
    if missing_dialogue:
        reasons.extend(f"missing_dialogue:{item}" for item in missing_dialogue)

    target_pov = _point_of_view(target_text)
    input_pov = _point_of_view(input_text)
    declared_pov = content["point_of_view"].casefold()
    for label in ("first", "second", "third"):
        if label in declared_pov:
            target_pov.add(label)
    if "third" in declared_pov and not ({"first", "second"} & input_pov):
        input_pov.add("third")
    if target_pov and input_pov != target_pov:
        reasons.append("point_of_view_changed")

    target_tense = _tense_markers(target_text)
    input_tense = _tense_markers(input_text)
    declared_tense = content["tense"].casefold()
    for label in ("past", "present", "future"):
        if label in declared_tense:
            target_tense.add(label)
    if target_tense and not target_tense.issubset(input_tense):
        reasons.append("tense_changed")

    target_negations = len(_NEGATION_RE.findall(_without_quotes(target_text)))
    input_negations = len(_NEGATION_RE.findall(_without_quotes(input_text)))
    if input_negations != target_negations:
        reasons.append("negation_changed")

    semantic_similarity = None
    if semantic_scorer is not None:
        semantic_similarity = semantic_scorer.score(input_text, target_text)
        if not math.isfinite(semantic_similarity) or not -1 <= semantic_similarity <= 1:
            raise QualityError("semantic scorer returned a value outside [-1, 1]")
        if (
            config.semantic_min_similarity is not None
            and semantic_similarity < config.semantic_min_similarity
        ):
            reasons.append("semantic_similarity_below_min")

    reasons = list(dict.fromkeys(reasons))
    passed = not reasons
    latest_review = record["reviews"][-1] if record["reviews"] else None
    if not passed:
        disposition = "rejected"
    elif latest_review is not None and not latest_review["accepted"]:
        disposition = "rejected"
    elif latest_review is not None and latest_review["accepted"]:
        disposition = "accepted"
    elif config.require_human_review:
        disposition = "needs_review"
    else:
        disposition = "accepted"

    quality = {
        "semantic_similarity": semantic_similarity,
        "lexical_overlap": overlap,
        "length_ratio": ratio,
        "stylometric_delta": None,
        "dialogue_preserved": dialogue_preserved,
        "numerals_preserved": numerals_preserved,
        "entities_preserved": entities_preserved,
        "passed": passed,
        "reasons": reasons,
        "calibration_sha256": config.calibration_sha256,
    }
    return QualityResult(quality=quality, disposition=disposition)


def _word_shingles(text: str, size: int = 5) -> frozenset[str]:
    tokens = word_tokens(text)
    if not tokens:
        return frozenset()
    if len(tokens) < size:
        return frozenset({" ".join(tokens)})
    return frozenset(
        " ".join(tokens[index : index + size]) for index in range(len(tokens) - size + 1)
    )


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def contamination_reasons(documents: list[PairDocument], threshold: float) -> dict[str, list[str]]:
    """Reject within-split input copies and fail closed on cross-split near leaks."""

    reasons: dict[str, list[str]] = defaultdict(list)
    for field in ("input_text", "target_text"):
        prepared: dict[str, tuple[PairDocument, frozenset[str]]] = {}
        inverted: dict[str, set[str]] = defaultdict(set)
        for document in sorted(documents, key=lambda item: item.pair_id):
            shingles = _word_shingles(document.record[field])
            candidates = (
                set().union(*(inverted[value] for value in shingles)) if shingles else set()
            )
            for candidate_id in sorted(candidates):
                candidate, candidate_shingles = prepared[candidate_id]
                similarity = _jaccard(shingles, candidate_shingles)
                if similarity < threshold:
                    continue
                if candidate.record["split"] != document.record["split"]:
                    raise QualityError(
                        f"cross-split near-{field.removesuffix('_text')} contamination: "
                        f"{candidate.pair_id} and {document.pair_id} ({similarity:.6f})"
                    )
                if field == "input_text":
                    reason = "duplicate_input" if similarity == 1.0 else "near_duplicate_input"
                    reasons[document.pair_id].append(reason)
            prepared[document.pair_id] = (document, shingles)
            for value in shingles:
                inverted[value].add(document.pair_id)
    return reasons


def retention_report(
    documents: list[PairDocument], results: list[tuple[PairDocument, QualityResult]]
) -> dict[str, Any]:
    lengths = sorted(
        (
            (len(word_tokens(document.record["target_text"])), document.pair_id)
            for document in documents
        )
    )
    decile_by_pair = {
        pair_id: min(9, index * 10 // max(1, len(lengths)))
        for index, (_length, pair_id) in enumerate(lengths)
    }
    dimensions: dict[str, dict[str, Counter[str]]] = {
        name: defaultdict(Counter)
        for name in ("register", "work", "author", "length_decile", "rare_feature")
    }
    reason_counts: Counter[str] = Counter()
    for document, result in results:
        record = document.record
        outcome = result.disposition
        strata = {
            "register": [record["register"]["id"]],
            "work": [record["source"]["work_id"]],
            "author": [record["source"]["author"]],
            "length_decile": [str(decile_by_pair[document.pair_id])],
            "rare_feature": [],
        }
        if record["content_mirror"]["dialogue"]:
            strata["rare_feature"].append("dialogue")
        if record["content_mirror"]["numerals"]:
            strata["rare_feature"].append("numerals")
        if _NEGATION_RE.search(record["target_text"]):
            strata["rare_feature"].append("negation")
        if not strata["rare_feature"]:
            strata["rare_feature"].append("none")
        for dimension, values in strata.items():
            for value in values:
                dimensions[dimension][value]["total"] += 1
                dimensions[dimension][value][outcome] += 1
        reason_counts.update(result.quality["reasons"])
    report_dimensions = {
        name: {key: dict(sorted(counts.items())) for key, counts in sorted(values.items())}
        for name, values in dimensions.items()
    }
    zero_retention = [
        f"{dimension}:{key}"
        for dimension, values in report_dimensions.items()
        for key, counts in values.items()
        if counts.get("accepted", 0) == 0
    ]
    return {
        "dimensions": report_dimensions,
        "rejection_reasons": dict(sorted(reason_counts.items())),
        "zero_accepted_strata": sorted(zero_retention),
    }


@dataclass(frozen=True)
class ValidationSummary:
    total: int
    accepted: int
    rejected: int
    needs_review: int
    changed: int
    calibration_sha256: str
    split_manifest: Path
    quality_manifest: Path | None


def validate_run(
    run_dir: str | Path,
    config: QualityConfig = QualityConfig(),
    *,
    split_manifest: str | Path | None = None,
    semantic_scorer: SemanticScorer | None = None,
    strict: bool = False,
    write: bool = True,
) -> ValidationSummary:
    """Validate every pair first, then atomically replace mutable fields only."""

    config.validate()
    config.calibration
    if config.semantic_min_similarity is not None and semantic_scorer is None:
        semantic_scorer = LocalSemanticScorer()
    documents = load_pair_documents(run_dir)
    try:
        generation_path = verify_generation_manifest(run_dir, documents)
    except SchemaError as pristine_error:
        # A completed validation necessarily changed mutable pair bytes. A
        # rerun is authorized only by the exact post-quality/review state
        # manifest, while the immutable generation artifact list remains
        # structurally and cryptographically self-consistent.
        try:
            verify_pair_state_manifest(run_dir, documents, split_manifest=split_manifest)
        except SchemaError:
            raise pristine_error
        generation_path = verify_generation_manifest(run_dir, documents, verify_pair_bytes=False)
    generation_sha256 = hashlib.sha256(generation_path.read_bytes()).hexdigest()
    split_path = discover_split_manifest(run_dir, split_manifest)
    validate_split_manifest_provenance(run_dir, split_path)
    assignments = load_split_assignments(split_path)
    validate_split_integrity(documents, assignments)
    corpus_reasons = contamination_reasons(documents, config.near_contamination_threshold)

    results: list[tuple[PairDocument, QualityResult]] = []
    counts = {"accepted": 0, "rejected": 0, "needs_review": 0}
    changed = 0
    for document in documents:
        result = evaluate_pair(document.record, config, semantic_scorer=semantic_scorer)
        if additional := corpus_reasons.get(document.pair_id):
            quality = dict(result.quality)
            quality["reasons"] = list(dict.fromkeys([*quality["reasons"], *additional]))
            quality["passed"] = False
            result = QualityResult(quality=quality, disposition="rejected")
        results.append((document, result))
        counts[result.disposition] += 1
        if (
            document.record["quality"] != result.quality
            or document.record["disposition"] != result.disposition
        ):
            changed += 1

    if write:
        for document, result in results:
            if (
                document.record["quality"] != result.quality
                or document.record["disposition"] != result.disposition
            ):
                update_mutable_fields(
                    document,
                    quality=result.quality,
                    disposition=result.disposition,
                )

    quality_manifest = None
    if write:
        current_documents = load_pair_documents(run_dir)
        quality_manifest = write_quality_manifest(
            run_dir,
            current_documents,
            quality_config_sha256=config.digest,
            quality_code_sha256=quality_code_sha256(),
            split_manifest=split_path,
            verified_generation_sha256=generation_sha256,
            calibration_sha256=config.calibration_sha256,
            retention=retention_report(documents, results),
        )

    summary = ValidationSummary(
        total=len(documents),
        accepted=counts["accepted"],
        rejected=counts["rejected"],
        needs_review=counts["needs_review"],
        changed=changed,
        calibration_sha256=config.digest,
        split_manifest=split_path,
        quality_manifest=quality_manifest,
    )
    if strict and summary.needs_review:
        raise QualityError(
            f"strict validation rejects {summary.needs_review} unresolved/manual-review pair(s)"
        )
    return summary


def quality_code_sha256() -> str:
    paths = [Path(__file__), Path(__file__).with_name("schema.py")]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


__all__ = [
    "LocalSemanticScorer",
    "QualityConfig",
    "QualityError",
    "QualityResult",
    "ValidationSummary",
    "evaluate_pair",
    "lexical_overlap",
    "quality_code_sha256",
    "validate_run",
]
