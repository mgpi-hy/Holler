"""Pinned, integrity-checked storage for HOLLER's embedding model.

The embedding runtime never resolves a mutable Hub branch.  Network access is
confined to the explicit ``fetch --allow-download`` command; normal callers
verify and load a repository-local snapshot only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = REPOSITORY_ROOT / "models" / "embedding" / "manifest.toml"
DEFAULT_MODEL_PATH = REPOSITORY_ROOT / "models" / "embedding" / "all-MiniLM-L6-v2"
_PINNED_REVISION_RE = re.compile(r"[0-9a-f]{40}")


class ModelStoreError(RuntimeError):
    """The locked model is absent, unsafe, or does not match its manifest."""


@dataclass(frozen=True)
class LockedFile:
    """One byte-exact file in a model snapshot."""

    path: str
    size: int
    sha256: str
    source: str = "upstream"
    source_path: str | None = None

    @property
    def download_path(self) -> str:
        return self.source_path or self.path


@dataclass(frozen=True)
class ModelLock:
    """Validated contents of ``models/embedding/manifest.toml``."""

    schema_version: int
    model_id: str
    revision: str
    dimension: int
    max_wordpieces: int
    backend: str
    normalized: bool
    files: tuple[LockedFile, ...]
    path: Path

    @property
    def digest(self) -> str:
        return sha256_file(self.path)


def sha256_file(path: Path) -> str:
    """Hash a file without loading model weights into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative_path(value: str, *, field: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ModelStoreError(f"{field} must be a safe relative POSIX path: {value!r}")
    return path.as_posix()


def load_lock(path: str | Path = DEFAULT_LOCK_PATH) -> ModelLock:
    """Load and strictly validate a model lock.

    A production lock must use a full 40-character commit SHA.  Branches and
    tags are rejected even if they currently resolve to the expected bytes.
    """
    lock_path = Path(path).resolve()
    try:
        with lock_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ModelStoreError(f"cannot read model lock {lock_path}: {exc}") from exc

    revision = raw.get("revision")
    if not isinstance(revision, str) or not _PINNED_REVISION_RE.fullmatch(revision):
        raise ModelStoreError(
            "embedding model revision must be a full lowercase 40-character commit SHA"
        )

    raw_files = raw.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ModelStoreError("embedding model lock must contain at least one [[files]] row")

    files: list[LockedFile] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_files):
        if not isinstance(item, dict):
            raise ModelStoreError(f"files[{index}] must be a table")
        try:
            relative_path = _safe_relative_path(str(item["path"]), field=f"files[{index}].path")
            size = int(item["size"])
            checksum = str(item["sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelStoreError(f"invalid files[{index}] row: {exc}") from exc
        if relative_path in seen:
            raise ModelStoreError(f"duplicate locked model path: {relative_path}")
        if size < 0:
            raise ModelStoreError(f"negative size for locked model file: {relative_path}")
        if not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ModelStoreError(f"invalid SHA-256 for locked model file: {relative_path}")

        source = str(item.get("source", "upstream"))
        if source not in {"upstream", "repository"}:
            raise ModelStoreError(f"unsupported source {source!r} for {relative_path}")
        source_path = item.get("source_path")
        if source_path is not None:
            source_path = _safe_relative_path(str(source_path), field=f"files[{index}].source_path")
        files.append(
            LockedFile(
                path=relative_path,
                size=size,
                sha256=checksum,
                source=source,
                source_path=source_path,
            )
        )
        seen.add(relative_path)

    try:
        schema_version = int(raw["schema_version"])
        dimension = int(raw["dimension"])
        max_wordpieces = int(raw["max_wordpieces"])
        model_id = str(raw["model_id"])
        backend = str(raw["backend"])
        normalized = raw["normalized"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelStoreError(f"invalid model lock header: {exc}") from exc
    if schema_version != 1:
        raise ModelStoreError(f"unsupported model lock schema_version: {schema_version}")
    if dimension <= 0 or max_wordpieces <= 0:
        raise ModelStoreError("model dimension and max_wordpieces must be positive")
    if not isinstance(normalized, bool):
        raise ModelStoreError("model normalized value must be true or false")

    return ModelLock(
        schema_version=schema_version,
        model_id=model_id,
        revision=revision,
        dimension=dimension,
        max_wordpieces=max_wordpieces,
        backend=backend,
        normalized=normalized,
        files=tuple(files),
        path=lock_path,
    )


def verify(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    *,
    lock: ModelLock | None = None,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
) -> ModelLock:
    """Verify that a local snapshot contains exactly the locked bytes."""
    snapshot = Path(model_path).resolve()
    expected_lock = lock or load_lock(lock_path)
    if not snapshot.is_dir():
        raise ModelStoreError(
            f"verified embedding snapshot is unavailable at {snapshot}; "
            "run `python -m holler_ml.embedding.model_store fetch --allow-download`"
        )

    expected_paths = {entry.path for entry in expected_lock.files}
    actual_paths = {
        child.relative_to(snapshot).as_posix()
        for child in snapshot.rglob("*")
        if child.is_file() or child.is_symlink()
    }
    missing = sorted(expected_paths - actual_paths)
    extra = sorted(actual_paths - expected_paths)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing files: {', '.join(missing)}")
        if extra:
            parts.append(f"unexpected files: {', '.join(extra)}")
        raise ModelStoreError(f"model snapshot does not match lock ({'; '.join(parts)})")

    for entry in expected_lock.files:
        candidate = snapshot / entry.path
        if candidate.is_symlink() or not candidate.is_file():
            raise ModelStoreError(f"locked model path is not a regular file: {entry.path}")
        actual_size = candidate.stat().st_size
        if actual_size != entry.size:
            raise ModelStoreError(
                f"size mismatch for {entry.path}: expected {entry.size}, got {actual_size}"
            )
        actual_hash = sha256_file(candidate)
        if actual_hash != entry.sha256:
            raise ModelStoreError(
                f"SHA-256 mismatch for {entry.path}: expected {entry.sha256}, got {actual_hash}"
            )
    return expected_lock


def resolve(
    explicit_path: str | Path | None = None,
    *,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    repository_snapshot: str | Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Resolve an explicit snapshot first, otherwise the repository snapshot.

    Resolution is intentionally offline-only.  A missing snapshot never causes
    an implicit download.
    """
    candidate = Path(explicit_path) if explicit_path is not None else Path(repository_snapshot)
    verify(candidate, lock_path=lock_path)
    return candidate.resolve()


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "HOLLER-model-store/1"})
    try:
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            destination.open("wb") as out,
        ):
            shutil.copyfileobj(response, out, length=1024 * 1024)
            out.flush()
            os.fsync(out.fileno())
    except (OSError, urllib.error.URLError) as exc:
        raise ModelStoreError(f"failed to download {url}: {exc}") from exc


def fetch(
    destination: str | Path = DEFAULT_MODEL_PATH,
    *,
    allow_download: bool = False,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
) -> Path:
    """Download and atomically install the exact locked snapshot."""
    if not allow_download:
        raise ModelStoreError("network model fetch requires explicit allow_download=True")

    lock = load_lock(lock_path)
    target = Path(destination).resolve()
    if target.exists():
        verify(target, lock=lock)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)

    temporary: Path | None = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.fetch-", dir=target.parent)
    )
    try:
        for entry in lock.files:
            assert temporary is not None
            output = temporary / entry.path
            if entry.source == "repository":
                source = REPOSITORY_ROOT / entry.download_path
                if not source.is_file():
                    raise ModelStoreError(f"repository model support file is missing: {source}")
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, output)
            else:
                upstream_path = urllib.parse.quote(entry.download_path, safe="/")
                url = (
                    f"https://huggingface.co/{lock.model_id}/resolve/"
                    f"{lock.revision}/{upstream_path}"
                )
                _download_file(url, output)
        verify(temporary, lock=lock)
        os.replace(temporary, target)
        temporary = None
        return target
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage HOLLER's pinned embedding model")
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_parser = subparsers.add_parser("verify", help="verify a local model snapshot")
    verify_parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)

    resolve_parser = subparsers.add_parser("resolve", help="print the verified local path")
    resolve_parser.add_argument("--model-path", type=Path)

    fetch_parser = subparsers.add_parser("fetch", help="fetch the exact locked snapshot")
    fetch_parser.add_argument("--destination", type=Path, default=DEFAULT_MODEL_PATH)
    fetch_parser.add_argument(
        "--allow-download",
        action="store_true",
        help="explicitly permit network access",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "verify":
            lock = verify(args.model_path, lock_path=args.lock)
            output = Path(args.model_path).resolve()
        elif args.command == "resolve":
            output = resolve(args.model_path, lock_path=args.lock)
            lock = load_lock(args.lock)
        else:
            output = fetch(
                args.destination,
                allow_download=args.allow_download,
                lock_path=args.lock,
            )
            lock = load_lock(args.lock)
    except ModelStoreError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "model_id": lock.model_id,
                "revision": lock.revision,
                "path": str(output),
                "verified": True,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
