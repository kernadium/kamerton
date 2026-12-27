"""A build that reuses its configuration makes the same objects and binaries as a fresh build."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from kamerton_build import configure_reuse, native_rows

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

BUILD = "build/tiny"
_CONFIGURES = 2  # the first build and the fresh one; the touched rebuild reuses
CONFIGURE = [
    "cmake",
    "--fresh",
    "-S",
    "src/cpp/tiny",
    "-B",
    BUILD,
    "-G",
    "Ninja",
    "-DCMAKE_BUILD_TYPE=Release",
]
_CMAKELISTS = """cmake_minimum_required(VERSION 3.28)
project(Tiny CXX)
set(CMAKE_CXX_ARCHIVE_CREATE "<CMAKE_AR> qcD <TARGET> <LINK_FLAGS> <OBJECTS>")
set(CMAKE_CXX_ARCHIVE_FINISH "<CMAKE_RANLIB> -D <TARGET>")
include("${CMAKE_SOURCE_DIR}/../configuration/cmake/producer_metadata.cmake")
add_library(tiny_lib STATIC lib.cpp)
add_executable(tiny main.cpp)
target_link_libraries(tiny PRIVATE tiny_lib)
kamerton_cpp_cache_inputs("${CMAKE_BINARY_DIR}/compiler-cache-inputs.txt")
# Stand-in for the producer hook's configure record; the reuse check only needs it to exist.
file(WRITE "${CMAKE_BINARY_DIR}/compiler-configure-inputs.json" "{}")
"""


def _toolchain_path() -> str:
    """Resolve cmake, ninja, and c++ via PATH or staged host locator; fail closed if absent."""
    directories: list[str] = []
    for tool in ("cmake", "ninja", "c++"):
        directory = str(fixture_executable(tool).parent)
        if directory not in directories:
            directories.append(directory)
    return os.pathsep.join(directories)


def _repository(base: Path) -> Path:
    root = base / "repo"
    (root / "src/cpp/tiny").mkdir(parents=True)
    (root / "src/cpp/configuration/cmake").mkdir(parents=True)
    shutil.copy(
        ROOT / "src/cpp/configuration/cmake/producer_metadata.cmake",
        root / "src/cpp/configuration/cmake/producer_metadata.cmake",
    )
    (root / "src/cpp/tiny/CMakeLists.txt").write_text(_CMAKELISTS)
    (root / "src/cpp/tiny/lib.cpp").write_text("int twice(int v) { return 2 * v; }\n")
    (root / "src/cpp/tiny/main.cpp").write_text(
        "int twice(int);\nint main() { return twice(0); }\n"
    )
    return root


def _run(commands: list[list[str]], root: Path, environment: dict[str, str]) -> list[int]:
    """Stand-in for the logged runner: the same argv, a real process, no log forwarding."""
    return [
        subprocess.run(argv, cwd=root, env=environment, check=False, capture_output=True).returncode
        for argv in commands
    ]


def _outputs(root: Path) -> dict[str, str]:
    found = {}
    for path in sorted((root / BUILD).rglob("*")):
        if path.is_file() and (path.suffix in {".o", ".a"} or path.name == "tiny"):
            found[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def test_should_make_the_same_objects_when_the_configuration_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a tiny C++ project configured and built through the front door's row runner.
    # The front door runs every native command with SOURCE_DATE_EPOCH=0. GNU ranlib still writes
    # the current time into an archive's symbol-table member, so the tiny project passes -D.
    tool_path = _toolchain_path()
    environment = {"PATH": tool_path, "SOURCE_DATE_EPOCH": "0"}
    root = _repository(tmp_path)
    runs: list[list[str]] = []

    def real_run(
        base: Path, argv: list[str], _inputs: object, _stem: Path, _lease: object = None
    ) -> int:
        runs.append(argv)
        return _run([argv], base, environment)[0]

    monkeypatch.setattr(native_rows, "run_logged", real_run)
    monkeypatch.setattr(
        native_rows, "child_environment", lambda *_args, **_slot: {"PATH": tool_path}
    )
    stem = tmp_path / "log"
    build = ["cmake", "--build", BUILD]
    run = native_rows.run_row_reusing_configuration
    assert run(root, CONFIGURE, {}, stem) == 0 and run(root, build, {}, stem) == 0
    # When: a source file is touched and the row runs again, then the whole tree is rebuilt fresh.
    (root / "src/cpp/tiny/lib.cpp").touch()
    assert run(root, CONFIGURE, {}, stem) == 0 and run(root, build, {}, stem) == 0
    reused = _outputs(root)
    configures = [argv for argv in runs if argv == CONFIGURE]
    shutil.rmtree(root / BUILD)
    assert run(root, CONFIGURE, {}, stem) == 0 and run(root, build, {}, stem) == 0
    # Then: CMake configured only for the first and the fresh build, and every object, library and
    # binary of the reused build equals the fresh build's byte for byte.
    assert len(configures) == 1 and runs.count(CONFIGURE) == _CONFIGURES
    assert reused and reused == _outputs(root)
    rows = [
        [bytes.fromhex(field).decode() for field in line.split(":")]
        for line in (root / BUILD / configure_reuse.CACHE_INPUTS).read_text().splitlines()
    ]
    assert ["CMAKE_CXX_COMPILER", "FILEPATH"] in [row[:2] for row in rows]
