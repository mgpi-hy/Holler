"""Integrity and offline-boundary tests for the pinned embedding model store."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from holler_ml.embedding.model_store import (
    ModelStoreError,
    fetch,
    load_lock,
    resolve,
    verify,
)

PINNED_REVISION = "1" * 40


def _write_lock(path: Path, files: dict[str, bytes], *, revision: str = PINNED_REVISION) -> Path:
    rows = []
    for name, content in files.items():
        rows.append(
            "\n".join(
                [
                    "[[files]]",
                    f'path = "{name}"',
                    f"size = {len(content)}",
                    f'sha256 = "{hashlib.sha256(content).hexdigest()}"',
                ]
            )
        )
    path.write_text(
        "\n".join(
            [
                "schema_version = 1",
                'model_id = "example/model"',
                f'revision = "{revision}"',
                "dimension = 3",
                "max_wordpieces = 8",
                'backend = "torch"',
                "normalized = false",
                "",
                *rows,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _write_snapshot(path: Path, files: dict[str, bytes]) -> Path:
    for name, content in files.items():
        destination = path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    return path


def test_verify_accepts_exact_local_snapshot(tmp_path: Path) -> None:
    files = {"config.json": b"{}\n", "weights.bin": b"locked weights"}
    lock_path = _write_lock(tmp_path / "manifest.toml", files)
    snapshot = _write_snapshot(tmp_path / "snapshot", files)

    lock = verify(snapshot, lock_path=lock_path)

    assert lock.model_id == "example/model"
    assert lock.revision == PINNED_REVISION


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", "missing files"),
        ("extra", "unexpected files"),
        ("wrong-size", "size mismatch"),
        ("wrong-hash", "SHA-256 mismatch"),
    ],
)
def test_verify_rejects_snapshot_drift(tmp_path: Path, mutation: str, message: str) -> None:
    files = {"config.json": b"abcd"}
    lock_path = _write_lock(tmp_path / "manifest.toml", files)
    snapshot = _write_snapshot(tmp_path / "snapshot", files)
    if mutation == "missing":
        (snapshot / "config.json").unlink()
    elif mutation == "extra":
        (snapshot / "unexpected.txt").write_text("surprise", encoding="utf-8")
    elif mutation == "wrong-size":
        (snapshot / "config.json").write_bytes(b"abc")
    else:
        (snapshot / "config.json").write_bytes(b"wxyz")

    with pytest.raises(ModelStoreError, match=message):
        verify(snapshot, lock_path=lock_path)


def test_resolve_offline_cache_miss_is_actionable(tmp_path: Path) -> None:
    lock_path = _write_lock(tmp_path / "manifest.toml", {"config.json": b"{}"})

    with pytest.raises(ModelStoreError, match="fetch --allow-download"):
        resolve(lock_path=lock_path, repository_snapshot=tmp_path / "absent")


def test_load_lock_rejects_mutable_revision(tmp_path: Path) -> None:
    lock_path = _write_lock(tmp_path / "manifest.toml", {"config.json": b"{}"}, revision="main")

    with pytest.raises(ModelStoreError, match="full lowercase 40-character commit SHA"):
        load_lock(lock_path)


def test_explicit_path_takes_precedence_over_repository_snapshot(tmp_path: Path) -> None:
    files = {"config.json": b"{}"}
    lock_path = _write_lock(tmp_path / "manifest.toml", files)
    explicit = _write_snapshot(tmp_path / "explicit", files)

    chosen = resolve(
        explicit,
        lock_path=lock_path,
        repository_snapshot=tmp_path / "missing-default",
    )

    assert chosen == explicit.resolve()


def test_fetch_requires_explicit_network_permission(tmp_path: Path) -> None:
    lock_path = _write_lock(tmp_path / "manifest.toml", {"config.json": b"{}"})

    with pytest.raises(ModelStoreError, match="explicit allow_download=True"):
        fetch(tmp_path / "snapshot", lock_path=lock_path)


def test_interrupted_fetch_leaves_no_partial_snapshot(tmp_path: Path) -> None:
    files = {"config.json": b"{}", "weights.bin": b"weights"}
    lock_path = _write_lock(tmp_path / "manifest.toml", files)
    target = tmp_path / "snapshot"

    def interrupted_download(_url: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"partial")
        raise OSError("connection dropped")

    with patch("holler_ml.embedding.model_store._download_file", side_effect=interrupted_download):
        with pytest.raises(OSError, match="connection dropped"):
            fetch(target, allow_download=True, lock_path=lock_path)

    assert not target.exists()
    assert list(tmp_path.glob(".snapshot.fetch-*")) == []


def test_fetch_verifies_then_atomically_installs(tmp_path: Path) -> None:
    files = {"nested/config.json": b"{}", "weights.bin": b"weights"}
    lock_path = _write_lock(tmp_path / "manifest.toml", files)
    target = tmp_path / "snapshot"

    def local_download(url: str, destination: Path) -> None:
        name = url.rsplit("/", 1)[-1]
        content = files["weights.bin" if name == "weights.bin" else "nested/config.json"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)

    with patch("holler_ml.embedding.model_store._download_file", side_effect=local_download):
        installed = fetch(target, allow_download=True, lock_path=lock_path)

    assert installed == target.resolve()
    verify(installed, lock_path=lock_path)
