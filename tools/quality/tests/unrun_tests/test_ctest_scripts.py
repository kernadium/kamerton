"""Exercise the actual CTest listing without executing the test bodies."""

import os
import subprocess
from pathlib import Path

import pytest
from kamerton_quality.ctest_scripts import unrun_scripts
from kamerton_quality.gate_registry import RegistryError

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable


def test_should_count_only_enabled_scripts_when_ctest_lists_registered_commands(
    tmp_path: Path,
) -> None:
    # Given: three scripts that must not execute while CTest lists the registered commands.
    names = [
        "src/cpp/example/tests/run.cmake",
        "src/cpp/example/tests/disabled.cmake",
        "src/cpp/example/tests/argument.cmake",
        "tools/example/tests/unregistered.cmake",
    ]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('message(FATAL_ERROR "collection must not run tests")\n')
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\nproject(example NONE)\nenable_testing()\n"
        f'add_test(NAME active COMMAND "${{CMAKE_COMMAND}}" -DVALUE=1 -P "{tmp_path / names[0]}")\n'
        f'add_test(NAME disabled COMMAND "${{CMAKE_COMMAND}}" -P "{tmp_path / names[1]}")\n'
        "set_tests_properties(disabled PROPERTIES DISABLED TRUE)\n"
        f'add_test(NAME argument COMMAND "${{CMAKE_COMMAND}}" -E echo -P "{tmp_path / names[2]}")\n'
    )
    cmake = fixture_executable("cmake")
    subprocess.run(
        [str(cmake), "-S", ".", "-B", "build"],
        cwd=tmp_path,
        env={**os.environ, "PATH": str(cmake.parent)},
        check=True,
    )
    row = [str(fixture_executable("ctest")), "--test-dir", "build", "--output-on-failure"]
    # When: the ordinary unfiltered row lists the configured tests.
    missing = unrun_scripts(tmp_path, names, [row])
    # Then: neither a disabled test nor an echoed argument counts; an unknown filter refuses.
    assert missing == sorted(names[1:])
    with pytest.raises(RegistryError, match="Cannot trace CTest selection"):
        unrun_scripts(tmp_path, names, [[*row, "-R", "disabled"]])


def test_should_raise_registry_error_when_ctest_script_json_lacks_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a tracked CMake script test and a malformed CTest JSON output missing 'tests'.
    names = ["src/cpp/example/tests/run.cmake"]
    monkeypatch.setattr(
        "kamerton_quality.ctest_scripts.subprocess.run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(["ctest"], 0, "{}", ""),
    )
    row = [str(fixture_executable("ctest")), "--test-dir", "build", "--output-on-failure"]
    # When: CMake script tracing parses the malformed JSON listing.
    # Then: RegistryError is raised instead of an unhandled KeyError traceback.
    with pytest.raises(RegistryError, match="missing 'tests'"):
        unrun_scripts(tmp_path, names, [row])
