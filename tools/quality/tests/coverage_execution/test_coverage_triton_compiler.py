"""Actual cold-launch C compiler activation without opening the closed child PATH."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_quality.coverage_cpp import coverage_cpp_environment
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_environment, coverage_environment_hosts
from kamerton_quality.gate_registry import RegistryError


def _repository(directory: Path) -> Path:
    source = Path(__file__).resolve().parents[4]
    decision = directory / "spec/decisions/COV-001.json"
    decision.parent.mkdir(parents=True)
    decision.write_bytes((source / "spec/decisions/COV-001.json").read_bytes())
    return directory


def test_should_compile_a_real_cold_extension_when_the_closed_child_has_no_path_compiler(
    tmp_path: Path,
) -> None:
    # Given: the old closed PATH cannot expose a C compiler, as the retained shipping run found.
    root = _repository(tmp_path)
    empty = tmp_path / "empty-path"
    empty.mkdir()
    closed = {"PATH": str(empty), "TMPDIR": str(tmp_path), "LC_ALL": "C.UTF-8"}
    before = subprocess.run(
        [
            sys.executable,
            "-c",
            "import shutil,sys; sys.exit(0 if shutil.which('gcc') or shutil.which('clang') else 1)",
        ],
        env=closed,
        capture_output=True,
        check=False,
        timeout=30,
    )
    source = tmp_path / "extension.c"
    source.write_text(
        "enum Control { zero, one };\n"
        "int triton_compiler_control(void) { enum Control value = zero; value++; return value; }\n",
        encoding="utf-8",
    )

    # When: the existing Triton child derives its compiler and performs an actual shared link.
    child = coverage_environment.python_triton_child(root, closed)
    output = tmp_path / "extension.so"
    after = subprocess.run(
        [child["CC"], str(source), "-O3", "-shared", "-fPIC", "-o", str(output)],
        env=child,
        capture_output=True,
        check=False,
        timeout=30,
    )

    # Then: the discriminating baseline fails, real compilation passes, and PATH stays empty.
    assert before.returncode == 1
    assert after.returncode == 0, after.stderr
    assert output.read_bytes().startswith(b"\x7fELF")
    assert child["PATH"] == closed["PATH"] and not tuple(empty.iterdir())
    assert Path(child["CC"]).is_absolute()


def test_should_match_ordinary_and_covered_compiler_selection_when_the_row_is_prepared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the same closed base and literal registered Triton cache selection.
    root = _repository(tmp_path)
    closed = {"PATH": "", "TMPDIR": str(tmp_path)}
    monkeypatch.setattr(
        coverage_observations, "_closed_test_environment", lambda *_args, **_kwargs: closed
    )
    command = (
        "env",
        "TRITON_CACHE_DIR=build/coverage/python_triton/triton-cache",
        ".venv/bin/python",
        "-m",
        "pytest",
    )

    # When: ordinary execution and the coverage launch project the identical language child.
    _, ordinary = coverage_observations.ordinary_test_command(root, command, coverage=False)
    covered = coverage_environment.python_triton_child(root, closed, prepare=False)

    # Then: internally selected CC, fresh-cache locator and the closed PATH match exactly.
    assert ordinary == covered
    assert set(ordinary) == {*closed, "CC", "TRITON_CACHE_DIR"}


@pytest.mark.parametrize(
    "caller_value",
    (
        pytest.param("/substituted-compiler", id="caller-compiler-path"),
        pytest.param("", id="caller-empty-compiler"),
    ),
)
def test_should_reject_an_injected_compiler_when_the_closed_base_already_contains_cc(
    tmp_path: Path,
    caller_value: str,
) -> None:
    # Given: CC is supplied rather than internally derived from the existing pinned ROCm host.
    closed = {"PATH": "", "CC": caller_value}

    # When: the Triton-specific projection sees the injected value.
    with pytest.raises(
        coverage_environment.DotnetEnvironmentError, match="internally selected only"
    ):
        coverage_environment.python_triton_child(tmp_path, closed)

    # Then: no compiler, cache or child was prepared.
    assert not (tmp_path / "build").exists()


def test_should_reject_a_substituted_host_when_the_resolved_compiler_escapes_rocm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the pin is unchanged but a resolved executable points outside the authenticated root.
    root = _repository(tmp_path)
    monkeypatch.setattr(
        coverage_cpp_environment, "_resolved_executable", lambda *_args: tmp_path / "compiler"
    )

    # When: the existing host-root check resolves the Triton compiler.
    with pytest.raises(RegistryError, match="escapes the authenticated ROCm root"):
        coverage_environment_hosts.triton_c_compiler(root)

    # Then: it cannot qualify a compiler selected by caller PATH or a redirected tool link.
    assert not (tmp_path / "build").exists()


def test_should_reject_version_drift_when_the_existing_clang_pin_does_not_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the real selected compiler would report a version different from the existing pin.
    root = _repository(tmp_path)
    monkeypatch.setattr(coverage_cpp_environment, "_version", lambda *_args: "different AMD clang")

    # When: the actual host version is checked through the existing C++ parser.
    with pytest.raises(RegistryError, match="differs from the existing AMD clang pin"):
        coverage_environment_hosts.triton_c_compiler(root)

    # Then: this is refused before creating a cache or launching numerical work.
    assert not (tmp_path / "build").exists()


def test_should_reject_undeclared_cc_when_the_triton_child_policy_omits_its_source(
    tmp_path: Path,
) -> None:
    # Given: the existing policy is changed to remove the authenticated compiler declaration.
    root = _repository(tmp_path)
    decision = json.loads((root / "spec/decisions/COV-001.json").read_bytes())
    environment = decision["execution"]["environment"]
    environment[coverage_environment.PYTHON_TRITON_CHILD_ID]["authenticated_local_values"] = {}

    # When: policy validation requires exactly the internally derived compiler source.
    with pytest.raises(
        coverage_environment.DotnetEnvironmentError, match="authenticated Triton C compiler"
    ):
        coverage_environment._require_python_triton_child(environment)

    # Then: the otherwise unchanged cache and base declarations cannot hide the missing host rule.
    assert (
        "TRITON_CACHE_DIR"
        in environment[coverage_environment.PYTHON_TRITON_CHILD_ID]["added_authenticated_roots"]
    )
