"""System-Python front-door reentry under KAMERTON_GPU_AUTHORITY and early-verb guards."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from kamerton_build import cli, execution, gpu_authority

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable
from tools.quality.tests.shared_tools.shared_tools_support import quality_environment

_USAGE = 2
_REENTERED_PROBE = """#!{python}
import json, os, sys
from pathlib import Path
Path({record!r}).write_text(
    json.dumps(
        {{
            "argv": sys.argv[1:],
            "authority": os.environ.get("KAMERTON_GPU_AUTHORITY"),
            "authority_log": os.environ.get("KAMERTON_GPU_AUTHORITY_LOG"),
        }}
    ),
    encoding="utf-8",
)
print(json.dumps({{"data": {{"reentered": True}}, "errors": []}}))
"""


@contextmanager
def _work_root_outside_checkout(tmp_path: Path) -> Iterator[Path]:
    """Return a workspace directory strictly outside ROOT even when TMPDIR is checkout-nested."""
    checkout_root = ROOT.resolve()
    if not tmp_path.resolve().is_relative_to(checkout_root):
        yield tmp_path
        return
    base_dir = next(
        (
            candidate
            for candidate in (Path("/tmp"), Path("/var/tmp"))
            if candidate.is_dir()
            and os.access(candidate, os.W_OK | os.X_OK)
            and not candidate.resolve().is_relative_to(checkout_root)
        ),
        None,
    )
    if base_dir is None:
        raise RuntimeError(f"no writable temp directory exists outside checkout {checkout_root}")
    with tempfile.TemporaryDirectory(prefix="kamerton-reentry-", dir=base_dir) as temp_dir:
        yield Path(temp_dir)


def _isolated_system_python_bin(tmp_path: Path) -> tuple[Path, Path]:
    """Build a bin directory whose `python3` invokes the real host interpreter with `-I -S`."""
    sh = fixture_executable("sh")
    system_python = fixture_executable("python3")
    bin_dir = tmp_path / "system-bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "python3"
    wrapper.write_text(f'#!{sh}\nexec "{system_python}" -I -S "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    return bin_dir, sh


def _block_venv_resource_import(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def refuse_venv_only(name: str, package: str | None = None) -> object:
        if name == "kamerton_quality.resource_classification":
            raise ModuleNotFoundError("No module named 'rfc8785'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", refuse_venv_only)


@pytest.mark.parametrize(
    ("command_args", "expected_marker"),
    (
        pytest.param(
            ["check", "--family", "mojo", "--comparison-ref", "main", "--gpu-priority", "10"],
            "--family",
            id="scoped-mojo",
        ),
        pytest.param(
            [
                "check",
                "--changed",
                "--comparison-ref",
                "a" * 40,
                "--development-output",
                "build/dev",
                "--gpu-priority",
                "10",
            ],
            "--changed",
            id="integrated-changed",
        ),
    ),
)
def test_should_reenter_quality_host_from_system_python_when_gpu_authority_is_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command_args: list[str],
    expected_marker: str,
) -> None:
    # Given: the real ./kamerton entrypoint under isolated system Python (without rfc8785).
    with _work_root_outside_checkout(tmp_path) as work_root:
        checkout = work_root / "checkout"
        checkout.mkdir()
        repository(checkout)
        bin_dir, sh = _isolated_system_python_bin(work_root)
        probe = subprocess.run(
            [str(bin_dir / "python3"), "-c", "import rfc8785"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode != 0 and "No module named 'rfc8785'" in probe.stderr
        record = work_root / "reentered.json"
        stub_venv_python = work_root / "stub-venv-python"
        stub_venv_python.write_text(
            _REENTERED_PROBE.format(python=fixture_executable("python3"), record=str(record)),
            encoding="utf-8",
        )
        stub_venv_python.chmod(0o755)
        quality_environment(monkeypatch, checkout, stub_venv_python)
        shared_root = checkout.parent / f"{checkout.name}-shared-tools"
        lock = work_root / "gpu.lock"
        lock.write_text("", encoding="utf-8")
        authority_log = work_root / "gpu.lock.log"
        child_env = {
            "PATH": f"{bin_dir}:{sh.parent}",
            "HOME": str(work_root),
            "KAMERTON_SHARED_TOOLS_ROOT": str(shared_root),
            gpu_authority.SWITCH: str(lock),
            gpu_authority.LOG_SWITCH: str(authority_log),
        }
        # When: ./kamerton check runs from system Python with GPU authority and --gpu-priority.
        completed = subprocess.run(
            [str(ROOT / "kamerton"), *command_args, "--repository-root", str(checkout), "--json"],
            cwd=ROOT,
            env=child_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        # Then: reentry succeeds without rfc8785 and forwards authority, log, and --gpu-priority.
        assert completed.returncode == 0, completed.stderr + completed.stdout
        assert "No module named 'rfc8785'" not in completed.stderr
        envelope = json.loads(completed.stdout)
        assert envelope["status"] == "success" and envelope["data"] == {"reentered": True}
        received = json.loads(record.read_text(encoding="utf-8"))
        argv = received["argv"]
        assert argv[0].endswith("kamerton_build/entry.py")
        assert expected_marker in argv
        priority_index = argv.index("--gpu-priority")
        assert argv[priority_index + 1] == "10"
        assert received["authority"] == str(lock)
        assert received["authority_log"] == str(authority_log)


@pytest.mark.parametrize(
    "case",
    (
        pytest.param(
            (
                ["check", "--generated", "--gpu-priority", "10"],
                "unset",
                "need KAMERTON_GPU_AUTHORITY",
            ),
            id="generated-priority-without-switch",
        ),
        pytest.param(
            (
                ["check", "--generated", "--gpu-priority", "1000000"],
                "valid",
                "--gpu-priority must lie within",
            ),
            id="generated-priority-out-of-range",
        ),
        pytest.param(
            (
                ["check", "--generated", "--gpu-time-limit", "-5"],
                "valid",
                "--gpu-time-limit must be a positive",
            ),
            id="generated-negative-time-limit",
        ),
        pytest.param(
            (["check", "--generated"], "relative", "must name an absolute lock file path"),
            id="generated-relative-authority",
        ),
        pytest.param(
            (["check", "--generated"], "missing", "does not exist"),
            id="generated-missing-lock-file",
        ),
        pytest.param(
            (["check", "--generated"], "inherited", "open, as under a wrapper"),
            id="generated-inherited-lock-holder",
        ),
        pytest.param(
            (
                ["format", "--gpu-priority", "10"],
                "valid",
                "unrecognized arguments: --gpu-priority 10",
            ),
            id="format-rejects-gpu-priority",
        ),
        pytest.param(
            (
                ["setup", "--gpu-priority", "10"],
                "valid",
                "unrecognized arguments: --gpu-priority 10",
            ),
            id="setup-rejects-gpu-priority",
        ),
        pytest.param(
            (["setup", "--family", "julia"], "valid", "is not covered by the GPU authority"),
            id="setup-julia-requires-wrapper",
        ),
    ),
)
def test_should_preserve_early_verb_refusals_when_gpu_options_or_authority_are_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: tuple[list[str], str, str],
) -> None:
    # Given: a checkout running without venv packages and one invalid early-return invocation.
    argv, authority_mode, expected_fragment = case
    repository(tmp_path)
    _block_venv_resource_import(monkeypatch)
    monkeypatch.setattr(execution, "selected_quality_host", lambda _root: False)
    lock = tmp_path / "gpu.lock"
    lock.write_text("", encoding="utf-8")
    if authority_mode == "unset":
        monkeypatch.delenv(gpu_authority.SWITCH, raising=False)
    elif authority_mode == "relative":
        monkeypatch.setenv(gpu_authority.SWITCH, "relative-gpu.lock")
    elif authority_mode == "missing":
        monkeypatch.setenv(gpu_authority.SWITCH, str(tmp_path / "missing.lock"))
    else:
        monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    # When: the early-return verb runs through cli.main.
    if authority_mode == "inherited":
        with lock.open("r+", encoding="utf-8"):
            code = cli.main([*argv, "--repository-root", str(tmp_path), "--json"])
    else:
        code = cli.main([*argv, "--repository-root", str(tmp_path), "--json"])
    envelope = json.loads(capsys.readouterr().out)
    # Then: every pre-existing usage/guard refusal still fails closed with exit 2.
    assert code == _USAGE
    assert envelope["status"] == "failed"
    assert expected_fragment in envelope["errors"][0]["message"]


def test_should_allow_valid_generated_check_from_system_python_when_gpu_authority_is_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a valid lock file and system Python without venv packages.
    repository(tmp_path)
    _block_venv_resource_import(monkeypatch)
    monkeypatch.setattr(execution, "selected_quality_host", lambda _root: False)
    lock = tmp_path / "gpu.lock"
    lock.write_text("", encoding="utf-8")
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    # When: check --generated runs with a valid priority under the active authority.
    code = cli.main(
        [
            "check",
            "--generated",
            "--gpu-priority",
            "10",
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: generated-file verification succeeds cleanly without importing venv packages.
    assert code == 0
    assert envelope["status"] == "success"
    assert envelope["data"] == {"generated_files": "current", "release_evidence": False}
