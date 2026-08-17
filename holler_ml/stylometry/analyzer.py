from __future__ import annotations

import math
import statistics
import sys

# ---------------------------------------------------------------------------
# Feature name registry (canonical order)
# ---------------------------------------------------------------------------

FEATURE_NAMES: list[str] = [
    # Sentence-level stats
    "sentence_count",
    "sentence_length_mean",
    "sentence_length_median",
    "sentence_length_variance",
    "sentence_length_min",
    "sentence_length_max",
    # Vocabulary richness
    "ttr",
    "mtld",
    "yulesK",
    "hapax_ratio",
    "mattr",
    "hdd",
    # Syntactic complexity
    "mean_dependency_distance",
    "max_parse_tree_depth",
    "subordination_ratio",
    "clause_count_per_sentence",
    # Punctuation frequencies (per sentence)
    "semicolons_per_sentence",
    "colons_per_sentence",
    "commas_per_sentence",
    "parentheses_per_sentence",
    "question_marks_per_sentence",
    "exclamation_marks_per_sentence",
    "dashes_per_sentence",
    # Rhythm metrics
    "mean_syllables_per_word",
    "sentence_rhythm_variance",
    # Readability / POS via TextDescriptives
    "readability_flesch_kincaid",
    "readability_coleman_liau",
    "pos_noun_ratio",
    "pos_verb_ratio",
    "pos_adj_ratio",
    "pos_adv_ratio",
    "lexical_density",
]

assert len(FEATURE_NAMES) == 32, f"Expected 32 features, got {len(FEATURE_NAMES)}"

# ---------------------------------------------------------------------------
# Lazy-loaded globals
# ---------------------------------------------------------------------------

_nlp = None  # spaCy pipeline


def _get_nlp():
    """Load spaCy + TextDescriptives on first call."""
    global _nlp
    if _nlp is not None:
        return _nlp

    import spacy
    import textdescriptives as td  # noqa: F401  (registers components)

    try:
        nlp = spacy.load("en_core_web_sm", disable=["ner"])
    except OSError as exc:
        print(
            "ERROR: spaCy model 'en_core_web_sm' not found. "
            "Run: python -m spacy download en_core_web_sm",
            file=sys.stderr,
        )
        raise exc

    # Add textdescriptives components we actually use
    for component in ("readability",):
        if component not in nlp.pipe_names:
            try:
                nlp.add_pipe(f"textdescriptives/{component}")
            except Exception as exc:
                print(
                    f"WARNING: Could not add textdescriptives/{component}: {exc}",
                    file=sys.stderr,
                )

    _nlp = nlp
    return _nlp


# ---------------------------------------------------------------------------
# Syllable counting
# ---------------------------------------------------------------------------


def _syllable_fallback(word: str) -> int:
    """Count syllables by vowel clusters for words not in CMUdict."""
    word = word.lower().strip()
    if not word:
        return 1
    count = 0
    prev_vowel = False
    for char in word:
        is_vowel = char in "aeiouy"
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    # Handle silent e
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def _count_syllables(word: str) -> int:
    """Count syllables using pysyllables, falling back to heuristic."""
    try:
        from pysyllables import get_syllable_count

        result = get_syllable_count(word)
        if result is not None and result > 0:
            return result
    except Exception:
        pass
    return _syllable_fallback(word)


# ---------------------------------------------------------------------------
# Tree depth helper
# ---------------------------------------------------------------------------


def _tree_depth(token) -> int:
    """Recursive depth of a parse tree rooted at token."""
    children = list(token.children)
    if not children:
        return 0
    return 1 + max(_tree_depth(child) for child in children)


# ---------------------------------------------------------------------------
# Dependency distance
# ---------------------------------------------------------------------------


def _mean_dep_distance(doc) -> float:
    non_root = [t for t in doc if t.dep_ != "ROOT"]
    if not non_root:
        return 0.0
    total = sum(abs(t.i - t.head.i) for t in non_root)
    return total / len(non_root)


# ---------------------------------------------------------------------------
# LexicalRichness wrapper
# ---------------------------------------------------------------------------

_CLAUSE_DEPS = {"csubj", "ccomp", "xcomp", "advcl", "acl", "relcl"}
_CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}


def _lex_richness_features(text: str) -> dict[str, float]:
    """Compute LexicalRichness metrics. Returns dict with 0.0 on any failure."""
    result = {
        "ttr": 0.0,
        "mtld": 0.0,
        "yulesK": 0.0,
        "hapax_ratio": 0.0,
        "mattr": 0.0,
        "hdd": 0.0,
    }
    try:
        from lexicalrichness import LexicalRichness

        lr = LexicalRichness(text)
        if lr.words < 2:
            return result

        # TTR
        try:
            result["ttr"] = lr.ttr
        except Exception:
            pass

        # MTLD
        try:
            result["mtld"] = lr.mtld(threshold=0.72)
        except Exception:
            pass

        # Yule's K
        try:
            result["yulesK"] = lr.yulek
        except Exception:
            pass

        # Hapax ratio
        try:
            hapax = lr.hapaxes()
            types = lr.terms
            result["hapax_ratio"] = len(hapax) / types if types > 0 else 0.0
        except Exception:
            pass

        # MATTR
        try:
            window = min(25, lr.words)
            if window >= 2:
                result["mattr"] = lr.mattr(window_size=window)
        except Exception:
            pass

        # HD-D
        try:
            if lr.words >= 42:
                result["hdd"] = lr.hdd(draws=42)
        except Exception:
            pass

    except Exception as exc:
        print(f"WARNING: LexicalRichness failed: {exc}", file=sys.stderr)

    return result


# ---------------------------------------------------------------------------
# Readability helpers (TextDescriptives fallback)
# ---------------------------------------------------------------------------


def _fk_grade(text: str, doc) -> float:
    """Flesch-Kincaid grade level from TextDescriptives or manual formula."""
    try:
        metrics = doc._.readability
        val = metrics.get("flesch_kincaid_grade", None)
        if val is not None and math.isfinite(val):
            return float(val)
    except Exception:
        pass

    # Manual fallback
    try:
        words = [t for t in doc if not t.is_space and not t.is_punct]
        sentences = list(doc.sents)
        if not words or not sentences:
            return 0.0
        asl = len(words) / len(sentences)
        asw = sum(_count_syllables(t.text) for t in words) / len(words)
        return 0.39 * asl + 11.8 * asw - 15.59
    except Exception:
        return 0.0


def _coleman_liau(text: str, doc) -> float:
    """Coleman-Liau index from TextDescriptives or manual formula."""
    try:
        metrics = doc._.readability
        val = metrics.get("coleman_liau_index", None)
        if val is not None and math.isfinite(val):
            return float(val)
    except Exception:
        pass

    # Manual fallback
    try:
        words = [t for t in doc if not t.is_space and not t.is_punct]
        sentences = list(doc.sents)
        if not words or not sentences:
            return 0.0
        letters = sum(len(t.text) for t in words)
        L = (letters / len(words)) * 100
        S = (len(sentences) / len(words)) * 100
        return 0.0588 * L - 0.296 * S - 15.8
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Core analysis function
# ---------------------------------------------------------------------------


def _sanitize(val: float) -> float:
    """Replace NaN/Inf with 0.0."""
    if not math.isfinite(val):
        print(f"WARNING: non-finite value {val!r} replaced with 0.0", file=sys.stderr)
        return 0.0
    return float(val)


def analyze_paragraph(text: str) -> list[float]:
    """
    Analyze a single paragraph and return a feature vector.

    Returns a list of floats in FEATURE_NAMES order.
    Returns all zeros if text is too short (< 5 words).
    """
    zeros = [0.0] * len(FEATURE_NAMES)

    # Minimal word count check
    rough_words = text.split()
    if len(rough_words) < 5:
        print(
            f"WARNING: text too short ({len(rough_words)} words), returning zeros.",
            file=sys.stderr,
        )
        return zeros

    nlp = _get_nlp()
    doc = nlp(text)

    sentences = list(doc.sents)
    sent_lengths = [len([t for t in s if not t.is_space]) for s in sentences]

    # Filter out empty sentences
    sent_lengths = [length for length in sent_lengths if length > 0]
    if not sent_lengths:
        return zeros

    n_sents = len(sent_lengths)

    # ---- Sentence stats ----
    sentence_count = float(n_sents)
    sentence_length_mean = statistics.mean(sent_lengths)
    sentence_length_median = statistics.median(sent_lengths)
    sentence_length_variance = statistics.variance(sent_lengths) if n_sents > 1 else 0.0
    sentence_length_min = float(min(sent_lengths))
    sentence_length_max = float(max(sent_lengths))

    # ---- Vocabulary richness ----
    lex = _lex_richness_features(text)

    # ---- Syntactic complexity ----
    mean_dep_dist = _mean_dep_distance(doc)

    # Max parse tree depth across all sentences
    max_depth = 0
    for sent in sentences:
        roots = [t for t in sent if t.dep_ == "ROOT"]
        for root in roots:
            d = _tree_depth(root)
            if d > max_depth:
                max_depth = d

    # Subordination ratio
    all_tokens = [t for t in doc if not t.is_space]
    n_tokens = len(all_tokens)
    subord_count = sum(1 for t in all_tokens if t.dep_ in ("mark",) or t.pos_ == "SCONJ")
    subordination_ratio = subord_count / n_tokens if n_tokens > 0 else 0.0

    # Clause count per sentence
    clause_deps_found = [t for t in all_tokens if t.dep_ in _CLAUSE_DEPS]
    clause_count_per_sentence = len(clause_deps_found) / n_sents if n_sents > 0 else 0.0

    # ---- Punctuation ----
    punct_text = text

    def _per_sent(count: int) -> float:
        return count / n_sents if n_sents > 0 else 0.0

    semicolons_per_sentence = _per_sent(punct_text.count(";"))
    colons_per_sentence = _per_sent(punct_text.count(":"))
    commas_per_sentence = _per_sent(punct_text.count(","))
    # parentheses: count open parens (pairs)
    paren_pairs = min(punct_text.count("("), punct_text.count(")"))
    parentheses_per_sentence = _per_sent(paren_pairs)
    question_marks_per_sentence = _per_sent(punct_text.count("?"))
    exclamation_marks_per_sentence = _per_sent(punct_text.count("!"))
    dash_count = punct_text.count("-") + punct_text.count("\u2014")  # hyphen + em dash
    dashes_per_sentence = _per_sent(dash_count)

    # ---- Rhythm ----
    word_tokens = [t for t in all_tokens if not t.is_punct and t.text.strip()]
    if word_tokens:
        syl_counts = [_count_syllables(t.text) for t in word_tokens]
        mean_syllables_per_word = statistics.mean(syl_counts)
    else:
        mean_syllables_per_word = 0.0

    # Sentence rhythm variance: CV of per-sentence mean syllable density
    if n_sents > 1:
        per_sent_syl = []
        for sent in sentences:
            wtoks = [t for t in sent if not t.is_punct and not t.is_space and t.text.strip()]
            if wtoks:
                per_sent_syl.append(statistics.mean([_count_syllables(t.text) for t in wtoks]))
        if len(per_sent_syl) > 1:
            mean_ps = statistics.mean(per_sent_syl)
            std_ps = statistics.stdev(per_sent_syl)
            sentence_rhythm_variance = std_ps / mean_ps if mean_ps > 0 else 0.0
        else:
            sentence_rhythm_variance = 0.0
    else:
        sentence_rhythm_variance = 0.0

    # ---- Readability / POS ----
    readability_flesch_kincaid = _fk_grade(text, doc)
    readability_coleman_liau = _coleman_liau(text, doc)

    noun_count = sum(1 for t in all_tokens if t.pos_ == "NOUN")
    verb_count = sum(1 for t in all_tokens if t.pos_ == "VERB")
    adj_count = sum(1 for t in all_tokens if t.pos_ == "ADJ")
    adv_count = sum(1 for t in all_tokens if t.pos_ == "ADV")
    content_count = sum(1 for t in all_tokens if t.pos_ in _CONTENT_POS)

    pos_noun_ratio = noun_count / n_tokens if n_tokens > 0 else 0.0
    pos_verb_ratio = verb_count / n_tokens if n_tokens > 0 else 0.0
    pos_adj_ratio = adj_count / n_tokens if n_tokens > 0 else 0.0
    pos_adv_ratio = adv_count / n_tokens if n_tokens > 0 else 0.0
    lexical_density = content_count / n_tokens if n_tokens > 0 else 0.0

    # ---- Assemble vector ----
    raw = [
        sentence_count,
        sentence_length_mean,
        sentence_length_median,
        sentence_length_variance,
        sentence_length_min,
        sentence_length_max,
        lex["ttr"],
        lex["mtld"],
        lex["yulesK"],
        lex["hapax_ratio"],
        lex["mattr"],
        lex["hdd"],
        mean_dep_dist,
        float(max_depth),
        subordination_ratio,
        clause_count_per_sentence,
        semicolons_per_sentence,
        colons_per_sentence,
        commas_per_sentence,
        parentheses_per_sentence,
        question_marks_per_sentence,
        exclamation_marks_per_sentence,
        dashes_per_sentence,
        mean_syllables_per_word,
        sentence_rhythm_variance,
        readability_flesch_kincaid,
        readability_coleman_liau,
        pos_noun_ratio,
        pos_verb_ratio,
        pos_adj_ratio,
        pos_adv_ratio,
        lexical_density,
    ]

    # Pad/truncate to exactly 32 (should never be needed given the assert above)
    assert len(raw) == len(FEATURE_NAMES), (
        f"Feature vector length {len(raw)} != {len(FEATURE_NAMES)}"
    )

    return [_sanitize(v) for v in raw]


def analyze_paragraphs(
    paragraphs: list[dict],
    batch_size: int = 50,
) -> list[dict]:
    """
    Analyze a list of paragraph dicts.

    Each input dict must have "id" and "text" keys.
    Returns list of dicts with "id", "features", "feature_names".
    """
    results = []
    total = len(paragraphs)

    for batch_start in range(0, total, batch_size):
        batch = paragraphs[batch_start : batch_start + batch_size]
        for i, para in enumerate(batch):
            idx = batch_start + i + 1
            print(f"Processing paragraph {idx}/{total}...", file=sys.stderr)
            features = analyze_paragraph(para["text"])
            results.append(
                {
                    "id": para["id"],
                    "features": features,
                    "feature_names": FEATURE_NAMES,
                }
            )

    return results
