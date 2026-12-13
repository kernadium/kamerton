"""Fail-closed ROCm SDK resolution in hardware_limits/cmake/strict_gates.cmake."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from kamerton_build.adapters import cpp

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_STRICT_GATES = ROOT / "tools/test-harness/probes/hardware_limits/cmake/strict_gates.cmake"


def _configure(
    directory: Path,
    rocm_path: str | None,
    *extra: str,
) -> subprocess.CompletedProcess[str]:
    """Configure a no-language CMake wrapper that invokes hardware_limits_strict_gates()."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\n"
        "project(StrictGatesLocationProbe NONE)\n"
        f'include("{_STRICT_GATES.as_posix()}")\n'
        "hardware_limits_strict_gates()\n",
        encoding="utf-8",
    )
    build = directory / "build"
    environment = {name: value for name, value in os.environ.items() if name != "ROCM_PATH"}
    if rocm_path is not None:
        environment["ROCM_PATH"] = rocm_path
    return subprocess.run(
        [
            str(fixture_executable("cmake")),
            "-S",
            str(directory),
            "-B",
            str(build),
            "-G",
            "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={fixture_executable('ninja')}",
            *extra,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _cache(build_directory: Path) -> dict[str, str]:
    return {
        line.split(":", 1)[0]: line.split("=", 1)[1]
        for line in (build_directory / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith(("#", "//")) and ":" in line and "=" in line
    }


@pytest.mark.parametrize(
    ("use_alias", "pass_cached_root"),
    (
        pytest.param(False, False, id="env-selected-root"),
        pytest.param(True, False, id="env-selected-alias"),
        pytest.param(True, True, id="matching-cached-and-env"),
    ),
)
def test_should_resolve_clang_tidy_from_selected_sdk_when_strict_gates_runs(
    tmp_path: Path,
    use_alias: bool,
    pass_cached_root: bool,
) -> None:
    # Given: the installed ROCm SDK, optionally reached through a symlink alias and cache pin.
    root = cpp.rocm_root(os.environ)
    selected = tmp_path / "rocm-alias"
    selected.symlink_to(root, target_is_directory=True)
    rocm_env = str(selected if use_alias else root)
    extra = (f"-DKAMERTON_ROCM_ROOT={root}",) if pass_cached_root else ()
    # When: hardware_limits_strict_gates() resolves clang-tidy from the selected SDK.
    completed = _configure(tmp_path / "project", rocm_env, *extra)
    # Then: configuration succeeds, binds the canonical SDK clang-tidy, and leaves no tool cached.
    assert completed.returncode == 0, completed.stdout + completed.stderr
    build_dir = tmp_path / "project/build"
    cache = _cache(build_dir)
    ninja = (build_dir / "build.ninja").read_text(encoding="utf-8")
    assert "HARDWARE_LIMITS_CLANG_TIDY" not in cache
    assert "HARDWARE_LIMITS_CLANG_FORMAT" not in cache
    assert str(root / "lib/llvm/bin/clang-tidy") in ninja
    assert "/usr/bin/clang-format" in ninja


@pytest.mark.parametrize(
    "stale_kind",
    (
        pytest.param("symlink-alias", id="stale-alias-cache"),
        pytest.param("other-sdk-path", id="stale-unpinned-cache"),
    ),
)
def test_should_reresolve_cached_clang_tidy_when_reconfiguring_stale_build_cache(
    tmp_path: Path,
    stale_kind: str,
) -> None:
    # Given: an existing build cache recording stale tool paths without KAMERTON_ROCM_ROOT.
    root = cpp.rocm_root(os.environ)
    project = tmp_path / "project"
    first = _configure(project, str(root))
    assert first.returncode == 0, first.stdout + first.stderr
    build_dir = project / "build"
    cache_path = build_dir / "CMakeCache.txt"
    if stale_kind == "symlink-alias":
        alias = tmp_path / "rocm-alias"
        alias.symlink_to(root, target_is_directory=True)
        stale_tidy = alias / "lib/llvm/bin/clang-tidy"
    else:
        stale_tidy = tmp_path / "previous-sdk/lib/llvm/bin/clang-tidy"
    stale_format = tmp_path / "stale-clang-format"
    lines = [
        line
        for line in cache_path.read_text(encoding="utf-8").splitlines()
        if not line.startswith(
            ("KAMERTON_ROCM_ROOT:", "HARDWARE_LIMITS_CLANG_TIDY:", "HARDWARE_LIMITS_CLANG_FORMAT:")
        )
    ]
    lines.append(f"HARDWARE_LIMITS_CLANG_TIDY:FILEPATH={stale_tidy}")
    lines.append(f"HARDWARE_LIMITS_CLANG_FORMAT:FILEPATH={stale_format}")
    cache_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert _cache(build_dir)["HARDWARE_LIMITS_CLANG_TIDY"] == str(stale_tidy)
    assert _cache(build_dir)["HARDWARE_LIMITS_CLANG_FORMAT"] == str(stale_format)
    # When: reconfiguring the existing build directory with ROCM_PATH pointing to the active SDK.
    reconfigured = _configure(project, str(root))
    # Then: reconfiguration succeeds, clears stale tool caches, and binds the pinned tools.
    assert reconfigured.returncode == 0, reconfigured.stdout + reconfigured.stderr
    refreshed = _cache(build_dir)
    ninja = (build_dir / "build.ninja").read_text(encoding="utf-8")
    assert "HARDWARE_LIMITS_CLANG_TIDY" not in refreshed
    assert "HARDWARE_LIMITS_CLANG_FORMAT" not in refreshed
    assert str(root / "lib/llvm/bin/clang-tidy") in ninja
    assert "/usr/bin/clang-format" in ninja
    assert str(stale_tidy) not in ninja
    assert str(stale_format) not in ninja


@pytest.mark.parametrize(
    ("case", "expected_message"),
    (
        pytest.param(
            "empty-rocm-path",
            "ROCM_PATH must name an existing absolute SDK directory; no fallback is used",
            id="empty-rocm-path",
        ),
        pytest.param(
            "relative-rocm-path",
            "ROCM_PATH must name an existing absolute SDK directory; no fallback is used",
            id="relative-rocm-path",
        ),
        pytest.param(
            "missing-rocm-path",
            "ROCM_PATH must name an existing absolute SDK directory; no fallback is used",
            id="missing-rocm-path",
        ),
        pytest.param(
            "empty-cached-root",
            "ROCM_PATH must name an existing absolute SDK directory; no fallback is used",
            id="empty-cached-root",
        ),
        pytest.param(
            "mismatched-cached-root",
            "ROCM_PATH differs from the cached SDK; configure with --fresh",
            id="mismatched-cached-root",
        ),
        pytest.param(
            "escaping-clang-tidy",
            "The selected SDK clang-tidy escapes ROCM_PATH",
            id="escaping-clang-tidy",
        ),
    ),
)
def test_should_refuse_invalid_or_escaping_sdk_when_strict_gates_runs(
    tmp_path: Path,
    case: str,
    expected_message: str,
) -> None:
    # Given: one invalid, mismatched, or escaping ROCm SDK configuration.
    root = cpp.rocm_root(os.environ)
    rocm_env: str | None = str(root)
    extra: tuple[str, ...] = ()
    if case == "empty-rocm-path":
        rocm_env = ""
    elif case == "relative-rocm-path":
        rocm_env = "relative/rocm"
    elif case == "missing-rocm-path":
        rocm_env = str(tmp_path / "does-not-exist")
    elif case == "empty-cached-root":
        rocm_env = str(root)
        extra = ("-DKAMERTON_ROCM_ROOT=",)
    elif case == "mismatched-cached-root":
        other = tmp_path / "other-sdk"
        other.mkdir()
        rocm_env = str(other)
        extra = (f"-DKAMERTON_ROCM_ROOT={root}",)
    else:
        escaping = tmp_path / "escaping-sdk"
        tidy_dir = escaping / "lib/llvm/bin"
        tidy_dir.mkdir(parents=True)
        (tidy_dir / "clang-tidy").symlink_to(root / "lib/llvm/bin/clang-tidy")
        rocm_env = str(escaping)
    # When: hardware_limits_strict_gates() validates the SDK selection.
    completed = _configure(tmp_path / "project", rocm_env, *extra)
    # Then: configuration fails closed with the exact diagnostic refusal message.
    assert completed.returncode != 0
    assert expected_message in completed.stdout + completed.stderr
