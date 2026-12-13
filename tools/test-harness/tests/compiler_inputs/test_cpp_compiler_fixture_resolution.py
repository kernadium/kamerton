"""Fail-closed resolution controls for the C++ compiler test fixtures."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from compiler_inputs import cpp_compiler_fixture


def test_should_resolve_rocm_clang_from_rocm_path_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an explicit absolute ROCM_PATH containing lib/llvm/bin/clang++.
    compiler = tmp_path / "rocm-sdk/lib/llvm/bin/clang++"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("#!/bin/sh\n")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm-sdk"))
    # When: the ROCm compiler locator runs.
    resolved = cpp_compiler_fixture.rocm_clangxx()
    # Then: the explicit ROCM_PATH compiler is returned without probing a default root.
    assert resolved == compiler


@pytest.mark.parametrize(
    ("value", "expected_message"),
    [
        pytest.param("", "existing absolute directory", id="empty-rocm-path"),
        pytest.param("relative/rocm", "existing absolute directory", id="relative-rocm-path"),
        pytest.param("missing-compiler", "ROCm HIP compiler is unavailable", id="missing-compiler"),
    ],
)
def test_should_fail_closed_when_rocm_path_cannot_supply_clang(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    expected_message: str,
) -> None:
    # Given: an invalid or incomplete ROCM_PATH with no lib/llvm/bin/clang++.
    configured = str(tmp_path / "empty-rocm") if value == "missing-compiler" else value
    monkeypatch.setenv("ROCM_PATH", configured)
    # When: the ROCm compiler locator runs.
    # Then: it raises AssertionError instead of calling pytest.skip.
    with pytest.raises(AssertionError, match=expected_message):
        cpp_compiler_fixture.rocm_clangxx()


def test_should_fail_closed_when_no_cpp_compiler_is_available_under_closed_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: closed PATH, no staged host locator, and an empty ROCM_PATH directory.
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "absent-rocm"))
    monkeypatch.setattr(cpp_compiler_fixture, "_REPOSITORY", tmp_path)
    # When: the C++ fixture compiler locator runs.
    # Then: it fails closed with AssertionError instead of skipping tests silently.
    with pytest.raises(AssertionError, match="ROCm HIP compiler is unavailable"):
        cpp_compiler_fixture.resolve_cpp_compiler()


def test_should_append_staged_build_tools_when_path_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: closed PATH, a caller override (CXXFLAGS), and staged cmake/ninja tools.
    staged_bin = tmp_path / "staged-bin"
    staged_bin.mkdir()
    for tool in ("cmake", "ninja"):
        executable = staged_bin / tool
        executable.write_text("#!/bin/sh\n", encoding="utf-8")
        executable.chmod(0o755)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(cpp_compiler_fixture, "_staged_host_tool", lambda name: staged_bin / name)
    caller = {"PATH": str(tmp_path / "empty-path"), "CXXFLAGS": "-DTEST_OVERRIDE=1"}
    # When: the CMake configure environment helper builds a child environment.
    resolved = cpp_compiler_fixture.configure_environment(caller)
    # Then: caller overrides and PATH order survive while cmake/ninja resolve from staged_bin.
    assert resolved["CXXFLAGS"] == "-DTEST_OVERRIDE=1"
    assert resolved["PATH"].split(os.pathsep) == [str(tmp_path / "empty-path"), str(staged_bin)]
    assert shutil.which("cmake", path=resolved["PATH"]) == str(staged_bin / "cmake")
    assert shutil.which("ninja", path=resolved["PATH"]) == str(staged_bin / "ninja")


def test_should_fail_closed_when_configure_environment_cannot_locate_cmake_under_closed_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: closed PATH and a repository root with no staged host-tool locator.
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(cpp_compiler_fixture, "_REPOSITORY", tmp_path)
    # When: configure_environment attempts to resolve cmake/ninja.
    # Then: it fails closed with AssertionError rather than leaving a broken PATH.
    with pytest.raises(AssertionError, match="required host tool 'cmake' is unavailable"):
        cpp_compiler_fixture.configure_environment({"PATH": ""})
