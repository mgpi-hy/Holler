import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts import lora_select_assemble as assemble


def _candidate(path, paragraph_id, original):
    path.write_text(
        json.dumps(
            {
                "paragraph_id": paragraph_id,
                "original_text": original,
                "candidates": [],
            }
        )
    )


def _args(output="output", limit=1):
    return SimpleNamespace(output=output, limit=limit, concurrency=1)


def test_limit_preserves_unprocessed_originals(tmp_path, monkeypatch):
    candidates = tmp_path / "candidates"
    project = tmp_path / "project"
    candidates.mkdir()
    project.mkdir()
    _candidate(candidates / "1.json", "p1", "original one")
    _candidate(candidates / "2.json", "p2", "original two")
    _candidate(candidates / "3.json", "p3", "original three")
    (project / "paragraph_index.ron").write_text(
        '[ParagraphId("p1"), ParagraphId("p2"), ParagraphId("p3")]'
    )

    async def selected(path, _semaphore):
        data = json.loads(path.read_text())
        return {"id": data["paragraph_id"], "pick": "A", "text": "selected one"}

    monkeypatch.setattr(assemble, "HOLLER_ROOT", tmp_path)
    monkeypatch.setattr(assemble, "LORA_DIR", candidates)
    monkeypatch.setattr(assemble, "BEBOP4", project)
    monkeypatch.setattr(assemble, "process_one", selected)

    asyncio.run(assemble.run(_args()))

    assert (tmp_path / "output/story.txt").read_text() == (
        "selected one\n\noriginal two\n\noriginal three\n"
    )
    report = json.loads((tmp_path / "output/selection_report.json").read_text())
    assert report["total"] == 1
    assert report["assembled_total"] == 3
    assert report["original_fallbacks"] == 2


def test_missing_original_aborts_before_writing_story(tmp_path, monkeypatch):
    candidates = tmp_path / "candidates"
    project = tmp_path / "project"
    candidates.mkdir()
    project.mkdir()
    _candidate(candidates / "1.json", "p1", "original one")
    (project / "paragraph_index.ron").write_text('[ParagraphId("p1"), ParagraphId("missing")]')

    async def selected(path, _semaphore):
        data = json.loads(path.read_text())
        return {"id": data["paragraph_id"], "pick": "O", "text": data["original_text"]}

    monkeypatch.setattr(assemble, "HOLLER_ROOT", tmp_path)
    monkeypatch.setattr(assemble, "LORA_DIR", candidates)
    monkeypatch.setattr(assemble, "BEBOP4", project)
    monkeypatch.setattr(assemble, "process_one", selected)

    with pytest.raises(RuntimeError, match="missing"):
        asyncio.run(assemble.run(_args()))

    assert not (tmp_path / "output/story.txt").exists()
