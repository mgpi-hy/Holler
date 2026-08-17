"""No-side-effect contracts for retired HOOT compatibility scripts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PYTHON_SCRIPTS = (
    "restructure_v2_to_v3.py",
    "train_loras.py",
    "train_loras_v2.py",
    "poll_training.py",
    "poll_training_v2.py",
    "manage_endpoints_v2.py",
    "manage_endpoints_v3.py",
)


def _poisoned_environment(tmp_path: Path) -> tuple[dict[str, str], Path]:
    marker = tmp_path / "provider-imported"
    (tmp_path / "together.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "Path(os.environ['PROVIDER_IMPORT_MARKER']).write_text('imported')\n"
        "raise RuntimeError('provider SDK must not be imported')\n"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tmp_path)
    environment["PROVIDER_IMPORT_MARKER"] = str(marker)
    environment["TOGETHER_API_KEY"] = "must-not-be-read-or-used"
    return environment, marker


@pytest.mark.parametrize("script_name", PYTHON_SCRIPTS)
def test_import_is_provider_free(script_name: str, tmp_path: Path) -> None:
    environment, marker = _poisoned_environment(tmp_path)
    script = ROOT / "scripts" / script_name
    code = (
        "import importlib.util, pathlib, sys; "
        "path = pathlib.Path(sys.argv[1]); "
        "spec = importlib.util.spec_from_file_location('legacy_script', path); "
        "module = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(module)"
    )

    result = subprocess.run(
        [sys.executable, "-c", code, str(script)],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("script_name", PYTHON_SCRIPTS)
def test_default_invocation_only_prints_migration(
    script_name: str, tmp_path: Path
) -> None:
    environment, marker = _poisoned_environment(tmp_path)

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script_name)],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "retired compatibility entry point" in result.stdout
    assert "python -m holler_ml.hoot" in result.stdout
    assert not marker.exists()
    assert list(tmp_path.iterdir()) == [tmp_path / "together.py"]


def test_retired_synth_default_is_read_only(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/run_synth_v2.sh")],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "retired compatibility entry point" in result.stdout
    assert "python -m holler_ml.hoot" in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("script_name", ("train_loras.py", "train_loras_v2.py"))
def test_paid_training_requires_separate_acknowledgement(
    script_name: str, tmp_path: Path
) -> None:
    environment, marker = _poisoned_environment(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / script_name),
            "--manifest",
            "dataset-manifest.json",
            "--submit",
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--submit requires --acknowledge-paid-provider-actions" in result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("script_name", ("train_loras.py", "train_loras_v2.py"))
def test_verified_manifest_delegation_is_dry_run_by_default(
    script_name: str, tmp_path: Path
) -> None:
    capture = tmp_path / "cargo-arguments"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    cargo = fake_bin / "cargo"
    cargo.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$CAPTURE\"\n")
    cargo.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}{os.pathsep}{environment['PATH']}"
    environment["CAPTURE"] = str(capture)

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / script_name),
            "--manifest",
            "dataset-manifest.json",
            "--registry",
            "adapters.ron",
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text().splitlines()
    assert arguments == [
        "run",
        "--release",
        "-p",
        "holler-lora",
        "--",
        "train",
        "--manifest",
        "dataset-manifest.json",
        "--registry",
        "adapters.ron",
    ]
    assert "--submit" not in arguments


@pytest.mark.parametrize(
    "script_name", ("manage_endpoints_v2.py", "manage_endpoints_v3.py")
)
def test_legacy_endpoint_action_requires_mutation_acknowledgement(
    script_name: str, tmp_path: Path
) -> None:
    environment, marker = _poisoned_environment(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / script_name),
            "--legacy-execute",
            "create",
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "--legacy-execute requires --acknowledge-endpoint-mutation" in result.stderr
    assert not marker.exists()


def test_retired_synth_requires_both_legacy_flags(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/run_synth_v2.sh"), "--legacy-execute"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--acknowledge-provider-costs" in result.stdout
    assert list(tmp_path.iterdir()) == []
