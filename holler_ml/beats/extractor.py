"""Beat extraction from corpus works via Claude CLI.

Reads complete works (reassembled from paragraphs), sends them to Claude
for structural annotation, and outputs beat sequences as JSON per work.

For long works (> MAX_PARAGRAPHS), extracts from a representative sample:
beginning, middle, and end sections with overlap.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from holler_ml.schema import HOLLER_ML_SCHEMA_VERSION

# Maximum paragraphs to send in a single Claude call.
# ~500 paragraphs * ~150 words = ~75K words = ~100K tokens.
# Well within Claude's context window with room for the response.
MAX_PARAGRAPHS = 500

# Beat types matching the Rust BeatType enum in story.rs
KINETIC_BEATS = [
    "CharacterIntroduced",
    "DesireEstablished",
    "ObstacleEncountered",
    "AttemptAndFailure",
    "Reversal",
    "Escalation",
    "Climax",
    "Aftermath",
]

STATIC_BEATS = [
    "Recognition",
    "Deepening",
    "Recursion",
    "Intensification",
    "Dissolution",
]

ALL_BEAT_TYPES = KINETIC_BEATS + STATIC_BEATS
DEFAULT_BEAT_MODEL = "opus"

EXTRACTION_PROMPT = """\
Read the following work and identify its narrative beats.

A beat is a moment where the reader's understanding of the situation shifts.
Not a plot summary; mark where things *change*.

For each beat, provide:
- "beat_type": one of {beat_types}
- "paragraph_index": which paragraph (0-based) this beat occurs in
- "description": 1-sentence description of what shifts
- "layer": "surface" (what happens) or "epistemic" (what the reader understands)

KINETIC beats (for stories with active desire/obstacle):
  CharacterIntroduced, DesireEstablished, ObstacleEncountered,
  AttemptAndFailure, Reversal, Escalation, Climax, Aftermath

STATIC beats (for stories driven by intensification, not progression):
  Recognition, Deepening, Recursion, Intensification, Dissolution

A work may have beats of both kinds. Not all types need to appear.
Use whichever types fit the actual structure.

Also identify:
- "desire_type": one of "Acquisition", "Relief", "Knowledge", "Being"
  (what kind of want drives this work, if any)
- "desire": 1-sentence description of what the protagonist wants (or "" if none)
- "obstacle": 1-sentence description of what prevents them (or "" if none)

Output ONLY a JSON object:
{{
  "desire_type": "...",
  "desire": "...",
  "obstacle": "...",
  "beats": [
    {{"beat_type": "...", "paragraph_index": N, "description": "...", "layer": "..."}}
  ]
}}"""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_work_name(work_name: str) -> str:
    """Map a corpus work identifier to one filename component."""
    return work_name.replace("/", "_").replace("\\", "_")


def reassemble_work(
    paragraphs: list[dict],
    work_name: str,
) -> list[dict]:
    """Extract and order paragraphs for a single work.

    Args:
        paragraphs: Full corpus export (list of {id, text}).
        work_name: Work name prefix (e.g., "blood_meridian").

    Returns:
        List of {id, text, index} dicts, sorted by index.
    """
    pattern = re.compile(rf"^{re.escape(work_name)}_(\d+)$")
    work_paras = []
    for p in paragraphs:
        m = pattern.match(p["id"])
        if m:
            work_paras.append(
                {
                    "id": p["id"],
                    "text": p["text"],
                    "index": int(m.group(1)),
                }
            )
    work_paras.sort(key=lambda x: x["index"])
    return work_paras


def sample_long_work(
    paragraphs: list[dict],
    max_paragraphs: int = MAX_PARAGRAPHS,
) -> tuple[list[dict], list[int]]:
    """Sample beginning, middle, and end of a long work.

    Returns:
        (sampled_paragraphs, original_indices) where original_indices
        maps each sampled paragraph back to its position in the full work.
    """
    n = len(paragraphs)
    if n <= max_paragraphs:
        return paragraphs, list(range(n))

    # Take 40% from start, 20% from middle, 40% from end
    start_count = int(max_paragraphs * 0.4)
    mid_count = int(max_paragraphs * 0.2)
    end_count = max_paragraphs - start_count - mid_count

    start = paragraphs[:start_count]
    mid_begin = (n - mid_count) // 2
    middle = paragraphs[mid_begin : mid_begin + mid_count]
    end = paragraphs[n - end_count :]

    sampled = start + middle + end
    indices = (
        list(range(start_count))
        + list(range(mid_begin, mid_begin + mid_count))
        + list(range(n - end_count, n))
    )
    return sampled, indices


def format_work_text(paragraphs: list[dict]) -> str:
    """Format paragraphs as numbered text for the prompt."""
    lines = []
    for i, p in enumerate(paragraphs):
        lines.append(f"[{i}] {p['text']}")
    return "\n\n".join(lines)


def _find_claude_cli() -> str:
    """Find the claude CLI executable."""
    import os
    import shutil

    # Try PATH first
    found = shutil.which("claude")
    if found:
        return found

    # Common locations on Windows
    candidates = [
        os.path.expanduser("~/AppData/Roaming/npm/claude.cmd"),
        os.path.expanduser("~/AppData/Roaming/npm/claude"),
        "claude.cmd",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c

    raise FileNotFoundError(
        "Could not find 'claude' CLI. Install with: npm install -g @anthropic-ai/claude-code"
    )


def call_claude(
    prompt: str,
    system_prompt: str,
    model: str = DEFAULT_BEAT_MODEL,
) -> str:
    """Call Claude CLI in non-interactive mode.

    Args:
        prompt: User message.
        system_prompt: System prompt.
        model: Model to use (default opus for structural analysis quality).

    Returns:
        Claude's response text.

    Raises:
        RuntimeError: If the CLI call fails.
    """
    claude_bin = _find_claude_cli()

    # Write system prompt to a temp file to avoid shell argument length limits
    import os
    import tempfile

    sys_prompt_file = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".txt",
        delete=False,
        encoding="utf-8",
    )
    sys_prompt_file.write(system_prompt)
    sys_prompt_file.close()

    cmd = [
        claude_bin,
        "-p",
        "--output-format",
        "text",
        "--model",
        model,
        "--system-prompt-file",
        sys_prompt_file.name,
    ]

    # Remove ANTHROPIC_API_KEY from env so Claude CLI uses Max subscription
    # billing instead of (potentially empty) API credits.
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

    print(f"  Calling claude ({model})...", file=sys.stderr)
    result = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        shell=(sys.platform == "win32"),
    )

    # Clean up temp file
    try:
        os.unlink(sys_prompt_file.name)
    except OSError:
        pass

    if result.returncode != 0:
        raise RuntimeError(f"Claude CLI failed (exit {result.returncode}): {result.stderr[:500]}")

    response = result.stdout.strip()
    if not response:
        raise RuntimeError("Claude CLI returned empty response")

    return response


def extract_json_from_response(text: str) -> dict:
    """Extract JSON object from Claude's response, handling markdown fences."""
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code fence
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try finding first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract JSON from response:\n{text[:500]}")


def extract_beats_for_work(
    paragraphs: list[dict],
    work_name: str,
    model: str = DEFAULT_BEAT_MODEL,
) -> dict:
    """Extract beats from a single work.

    Args:
        paragraphs: Ordered paragraphs for this work [{id, text, index}].
        work_name: Name of the work.
        model: Claude model to use.

    Returns:
        Dict with desire_type, desire, obstacle, beats, metadata.
    """
    total_paragraphs = len(paragraphs)
    sampled, original_indices = sample_long_work(paragraphs)
    was_sampled = len(sampled) < total_paragraphs

    if was_sampled:
        print(
            f"  Sampled {len(sampled)}/{total_paragraphs} paragraphs "
            f"(40% start, 20% middle, 40% end)",
            file=sys.stderr,
        )

    work_text = format_work_text(sampled)
    system = EXTRACTION_PROMPT.format(beat_types=", ".join(ALL_BEAT_TYPES))

    # Wrap user message with JSON reminder to prevent prose responses
    user_msg = (
        f"{work_text}\n\n"
        "IMPORTANT: Respond with ONLY a valid JSON object. "
        "No markdown, no prose, no headers. Just the JSON."
    )

    response = call_claude(user_msg, system, model=model)
    result = extract_json_from_response(response)

    # Validate and normalize beats
    beats = []
    for b in result.get("beats", []):
        beat_type = b.get("beat_type", "")
        if beat_type not in ALL_BEAT_TYPES:
            print(
                f"  WARNING: skipping unrecognized beat type '{beat_type}'",
                file=sys.stderr,
            )
            continue

        # Map sampled paragraph index back to original index
        sample_idx = b.get("paragraph_index", 0)
        if 0 <= sample_idx < len(original_indices):
            original_idx = original_indices[sample_idx]
        else:
            original_idx = sample_idx

        normalized_position = original_idx / max(total_paragraphs - 1, 1)

        layer = b.get("layer", "surface")
        if layer not in ("surface", "epistemic"):
            layer = "surface"

        beats.append(
            {
                "beat_type": beat_type,
                "paragraph_index": original_idx,
                "normalized_position": round(normalized_position, 4),
                "description": b.get("description", ""),
                "layer": layer,
            }
        )

    # Sort by position
    beats.sort(key=lambda x: x["normalized_position"])

    return {
        "work": work_name,
        "total_paragraphs": total_paragraphs,
        "sampled": was_sampled,
        "desire_type": result.get("desire_type", ""),
        "desire": result.get("desire", ""),
        "obstacle": result.get("obstacle", ""),
        "beats": beats,
    }


def _process_single_work(
    corpus: list[dict],
    work_name: str,
    para_count: int,
    output_dir: Path,
    model: str,
    source_corpus_sha256: str,
    index: int,
    total: int,
) -> dict:
    """Process a single work. Called from thread pool or serial loop."""
    print(
        f"\n[{index}/{total}] {work_name} ({para_count} paragraphs)",
        file=sys.stderr,
    )

    out_path = output_dir / f"{_safe_work_name(work_name)}_beats.json"
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("model") != model:
            raise RuntimeError(
                f"existing extraction for {work_name!r} uses a different or unknown model"
            )
        if existing.get("source_corpus_sha256") != source_corpus_sha256:
            raise RuntimeError(
                f"existing extraction for {work_name!r} comes from a different corpus"
            )
        print("  Verified existing extraction, skipping provider call.", file=sys.stderr)
        return existing

    work_paras = reassemble_work(corpus, work_name)
    if not work_paras:
        raise RuntimeError("no paragraphs found for discovered work")

    try:
        result = extract_beats_for_work(work_paras, work_name, model=model)
        result["model"] = model
        result["source_corpus_sha256"] = source_corpus_sha256

        _write_json(out_path, result)
        print(
            f"  Extracted {len(result['beats'])} beats (desire_type={result['desire_type']})",
            file=sys.stderr,
        )
        return result
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        raise RuntimeError(str(exc)) from exc


def _write_json(path: Path, data: dict) -> None:
    """Write JSON atomically so interrupted runs cannot leave valid-looking summaries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(temp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def extract_all_beats(
    corpus_path: str | Path,
    output_dir: str | Path,
    model: str = DEFAULT_BEAT_MODEL,
    works: list[str] | None = None,
    max_workers: int = 1,
    allow_partial: bool = False,
) -> list[dict]:
    """Extract beats from all works in the corpus.

    Args:
        corpus_path: Path to corpus_export.json.
        output_dir: Directory to write per-work beat JSONs.
        model: Claude model to use.
        works: Optional list of work names to process (default: all).
        max_workers: Number of parallel Claude calls (default: 1).
        allow_partial: Acknowledge failures and write a partial summary instead
            of failing the batch. Partial summaries cannot be materialized into
            runtime beat templates.

    Returns:
        List of per-work beat dicts.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "_summary.json"
    # A previous successful summary must never survive a failed retry and make
    # the incomplete directory look materializable.
    summary_path.unlink(missing_ok=True)

    print(f"Loading corpus from {corpus_path}...", file=sys.stderr)
    source_corpus_sha256 = _sha256_file(Path(corpus_path))
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Discover works
    work_names: dict[str, int] = {}
    for p in corpus:
        m = re.match(r"(.+)_(\d{4,})$", p["id"])
        if m:
            name = m.group(1)
            work_names[name] = work_names.get(name, 0) + 1
    safe_names = [_safe_work_name(name) for name in work_names]
    if len(safe_names) != len(set(safe_names)):
        raise ValueError("work names collide after filesystem-safe normalization")

    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    failures: list[dict[str, str]] = []
    if works:
        requested = sorted(set(works))
        for missing in sorted(set(requested) - set(work_names)):
            failures.append({"work": missing, "error": "requested work not found in corpus"})
        work_names = {w: c for w, c in work_names.items() if w in works}

    work_list = sorted(work_names.items(), key=lambda x: x[1])
    total = len(work_list)
    print(f"Found {total} works to process (max_workers={max_workers})", file=sys.stderr)

    results: list[dict] = []

    if max_workers <= 1:
        # Serial mode
        for i, (work_name, para_count) in enumerate(work_list):
            try:
                result = _process_single_work(
                    corpus,
                    work_name,
                    para_count,
                    output_dir,
                    model,
                    source_corpus_sha256,
                    i + 1,
                    total,
                )
                results.append(result)
            except Exception as exc:
                failures.append({"work": work_name, "error": str(exc)})
    else:
        # Parallel mode
        futures = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for i, (work_name, para_count) in enumerate(work_list):
                future = pool.submit(
                    _process_single_work,
                    corpus,
                    work_name,
                    para_count,
                    output_dir,
                    model,
                    source_corpus_sha256,
                    i + 1,
                    total,
                )
                futures[future] = work_name

            for future in as_completed(futures):
                work_name = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as exc:
                    failures.append({"work": work_name, "error": str(exc)})

    results.sort(key=lambda result: result["work"])
    failures.sort(key=lambda failure: failure["work"])

    failures_path = output_dir / "_failures.json"
    failure_report = {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "status": "failed" if failures else "complete",
        "failures": failures,
    }
    _write_json(failures_path, failure_report)

    if failures and not allow_partial:
        failed_works = ", ".join(failure["work"] for failure in failures)
        raise RuntimeError(
            f"beat extraction failed for {len(failures)} work(s): {failed_works}; "
            f"details: {failures_path}"
        )

    # Write summary
    summary = {
        "schema_version": HOLLER_ML_SCHEMA_VERSION,
        "status": "partial" if failures else "complete",
        "works_requested": total + sum(
            failure["error"] == "requested work not found in corpus" for failure in failures
        ),
        "works_processed": len(results),
        "total_beats": sum(len(r["beats"]) for r in results),
        "model": model,
        "source_corpus_sha256": source_corpus_sha256,
        "failures": failures,
        "works": [
            {
                "work": r["work"],
                "beats": len(r["beats"]),
                "desire_type": r["desire_type"],
            }
            for r in results
        ],
    }
    _write_json(summary_path, summary)

    print(
        f"\nDone. {len(results)} works, {sum(len(r['beats']) for r in results)} total beats.",
        file=sys.stderr,
    )
    return results
