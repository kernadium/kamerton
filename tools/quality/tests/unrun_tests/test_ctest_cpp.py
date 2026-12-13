"""Exercise compiled C++ CTest tracing over real Ninja and Unix Makefiles builds."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from kamerton_quality.ctest_cpp import unrun_cpp
from kamerton_quality.gate_registry import RegistryError

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable


def _cmake(root: Path, *arguments: str) -> None:
    cmake = fixture_executable("cmake")
    subprocess.run(
        [str(cmake), *arguments],
        cwd=root,
        env={**os.environ, "PATH": str(cmake.parent)},
        check=True,
        capture_output=True,
    )


def _write_files(root: Path, files: dict[str, str]) -> list[str]:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return sorted(files)


def _trace_built_ctest(
    root: Path,
    files: dict[str, str],
    *,
    generator_args: Sequence[str] = ("-G", "Ninja"),
) -> list[str]:
    tracked = _write_files(root, files)
    _cmake(root, "-S", ".", "-B", "build", *generator_args)
    _cmake(root, "--build", "build")
    row = [str(fixture_executable("ctest")), "--test-dir", "build", "--output-on-failure"]
    return unrun_cpp(root, tracked, [row])


@pytest.mark.parametrize(
    "generator_args",
    (
        pytest.param(["-G", "Ninja"], id="ninja"),
        pytest.param(["-G", "Unix Makefiles"], id="makefiles"),
    ),
)
def test_should_trace_only_enabled_compiled_cpp_tests_when_ctest_lists_them(
    tmp_path: Path, generator_args: list[str]
) -> None:
    # Given: a configured and built C++ project with an active test, a disabled test,
    # a non-test helper, and an unregistered test file.
    files = {
        "src/cpp/example/tests/active_tests.cpp": "int helper(); int main() { return helper(); }\n",
        "src/cpp/example/tests/extra_tests.cpp": "int helper() { return 0; }\n",
        "src/cpp/example/tests/disabled_tests.cpp": "int main() { return 1; }\n",
        "src/cpp/example/tests/unregistered_tests.cpp": "int main() { return 1; }\n",
        "src/cpp/example/source/support.cpp": "int support_value() { return 42; }\n",
        "CMakeLists.txt": (
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(example LANGUAGES CXX)\n"
            "enable_testing()\n"
            "add_executable(active_bin src/cpp/example/tests/active_tests.cpp"
            " src/cpp/example/tests/extra_tests.cpp)\n"
            "add_test(NAME active_case COMMAND active_bin)\n"
            "add_executable(disabled_bin src/cpp/example/tests/disabled_tests.cpp)\n"
            "add_test(NAME disabled_case COMMAND disabled_bin)\n"
            "set_tests_properties(disabled_case PROPERTIES DISABLED TRUE)\n"
        ),
    }
    # When: the registered CTest row is traced without executing the binaries.
    missing = _trace_built_ctest(tmp_path, files, generator_args=generator_args)
    # Then: active linked test files count as run, while disabled and unregistered tests fail.
    assert missing == [
        "src/cpp/example/tests/disabled_tests.cpp",
        "src/cpp/example/tests/unregistered_tests.cpp",
    ]


def test_should_require_every_doctest_case_when_ctest_filters_a_binary(tmp_path: Path) -> None:
    # Given: two doctest source files whose binaries are invoked with explicit --test-case flags,
    # one covering all its cases (including a split string literal) and one missing a case.
    doctest_stub = (
        "#define JOIN2(left, right) left##right\n"
        "#define JOIN(left, right) JOIN2(left, right)\n"
        "#define TEST_CASE(name) [[maybe_unused]] static void JOIN(case_, __LINE__)()\n"
    )
    files = {
        "src/cpp/example/tests/full_tests.cpp": (
            doctest_stub
            + 'TEST_CASE("Should cover first " "split title") {}\n'
            + 'TEST_CASE("Should cover second title") {}\n'
            + "int main() { return 0; }\n"
        ),
        "src/cpp/example/tests/partial_tests.cpp": (
            doctest_stub
            + 'TEST_CASE("Should run chosen case") {}\n'
            + 'TEST_CASE("Should flag omitted case") {}\n'
            + "int main() { return 0; }\n"
        ),
        "src/cpp/example/tests/wildcard_tests.cpp": (
            doctest_stub
            + 'TEST_CASE("Should refuse wildcard filter") {}\n'
            + "int main() { return 0; }\n"
        ),
        "CMakeLists.txt": (
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(example LANGUAGES CXX)\n"
            "enable_testing()\n"
            "add_executable(full_bin src/cpp/example/tests/full_tests.cpp)\n"
            "add_test(NAME full_one COMMAND full_bin"
            ' "--test-case=Should cover first split title")\n'
            'add_test(NAME full_two COMMAND full_bin "--test-case=Should cover second title")\n'
            "add_executable(partial_bin src/cpp/example/tests/partial_tests.cpp)\n"
            'add_test(NAME partial_one COMMAND partial_bin "--test-case=Should run chosen case")\n'
            "add_executable(wild_bin src/cpp/example/tests/wildcard_tests.cpp)\n"
            'add_test(NAME wild_one COMMAND wild_bin "--test-case=Should*")\n'
        ),
    }
    # When: the filtered CTest entries are traced.
    missing = _trace_built_ctest(tmp_path, files)
    # Then: only the file whose TEST_CASE set is fully covered by exact filters counts as run.
    assert missing == [
        "src/cpp/example/tests/partial_tests.cpp",
        "src/cpp/example/tests/wildcard_tests.cpp",
    ]


def test_should_fail_closed_when_ctest_target_is_unbuilt_or_filtered(tmp_path: Path) -> None:
    # Given: a configured but unbuilt C++ CTest project.
    files = {
        "src/cpp/example/tests/unbuilt_tests.cpp": "int main() { return 0; }\n",
        "CMakeLists.txt": (
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(example LANGUAGES CXX)\n"
            "enable_testing()\n"
            "add_executable(unbuilt_bin src/cpp/example/tests/unbuilt_tests.cpp)\n"
            "add_test(NAME unbuilt_case COMMAND unbuilt_bin)\n"
        ),
    }
    tracked = _write_files(tmp_path, files)
    _cmake(tmp_path, "-S", ".", "-B", "build", "-G", "Ninja")
    row = [str(fixture_executable("ctest")), "--test-dir", "build", "--output-on-failure"]
    # When: tracing runs on an unbuilt executable or a filtered CTest invocation.
    # Then: both raise RegistryError rather than silently skipping tests.
    with pytest.raises(RegistryError, match="unbuilt executable"):
        unrun_cpp(tmp_path, tracked, [row])
    with pytest.raises(RegistryError, match="Cannot trace CTest selection"):
        unrun_cpp(tmp_path, tracked, [[*row, "-R", "unbuilt"]])


def test_should_fail_closed_when_filtered_cpp_file_uses_other_macros_or_dynamic_names(
    tmp_path: Path,
) -> None:
    # Given: --test-case=only_case CTest entries pointing at files that mix TEST_CASE("only_case")
    # with SCENARIO, TEST_CASE_FIXTURE, TEST_CASE_TEMPLATE, or a non-literal TEST_CASE name,
    # alongside a clean file whose only TEST_CASE has "//" in its title and a fake macro string.
    stub = (
        "#define JOIN2(left, right) left##right\n"
        "#define JOIN(left, right) JOIN2(left, right)\n"
        "#define TEST_CASE(name) [[maybe_unused]] static void JOIN(case_, __LINE__)()\n"
        "#define SCENARIO(name) [[maybe_unused]] static void JOIN(scen_, __LINE__)()\n"
        "#define TEST_CASE_FIXTURE(fix, name) [[maybe_unused]] static void JOIN(fix_, __LINE__)()\n"
        "#define TEST_CASE_TEMPLATE(name, typ, ...) "
        "[[maybe_unused]] static void JOIN(tpl_, __LINE__)()\n"
        '#define DYNAMIC_NAME "dynamic"\n'
    )
    files = {
        "src/cpp/example/tests/scenario_tests.cpp": (
            stub + 'TEST_CASE("only_case") {}\nSCENARIO("extra") {}\nint main() { return 0; }\n'
        ),
        "src/cpp/example/tests/fixture_tests.cpp": (
            stub
            + 'TEST_CASE("only_case") {}\nTEST_CASE_FIXTURE(int, "extra") {}\n'
            + "int main() { return 0; }\n"
        ),
        "src/cpp/example/tests/template_tests.cpp": (
            stub
            + 'TEST_CASE("only_case") {}\nTEST_CASE_TEMPLATE("extra", T, float) {}\n'
            + "int main() { return 0; }\n"
        ),
        "src/cpp/example/tests/dynamic_tests.cpp": (
            stub
            + 'TEST_CASE("only_case") {}\nTEST_CASE(DYNAMIC_NAME) {}\nint main() { return 0; }\n'
        ),
        "src/cpp/example/tests/clean_literal_tests.cpp": (
            stub
            + 'TEST_CASE("only_case // literal") {\n'
            + '    const char *text = "SCENARIO(\\"fake\\")";\n'
            + "    (void)text;\n"
            + "}\n"
            + "int main() { return 0; }\n"
        ),
        "CMakeLists.txt": (
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(example LANGUAGES CXX)\n"
            "enable_testing()\n"
            "add_executable(scen_bin src/cpp/example/tests/scenario_tests.cpp)\n"
            'add_test(NAME scen_case COMMAND scen_bin "--test-case=only_case")\n'
            "add_executable(fix_bin src/cpp/example/tests/fixture_tests.cpp)\n"
            'add_test(NAME fix_case COMMAND fix_bin "--test-case=only_case")\n'
            "add_executable(tpl_bin src/cpp/example/tests/template_tests.cpp)\n"
            'add_test(NAME tpl_case COMMAND tpl_bin "--test-case=only_case")\n'
            "add_executable(dyn_bin src/cpp/example/tests/dynamic_tests.cpp)\n"
            'add_test(NAME dyn_case COMMAND dyn_bin "--test-case=only_case")\n'
            "add_executable(clean_bin src/cpp/example/tests/clean_literal_tests.cpp)\n"
            'add_test(NAME clean_case COMMAND clean_bin "--test-case=only_case // literal")\n'
        ),
    }
    # When: the filtered CTest entries are traced.
    missing = _trace_built_ctest(tmp_path, files)
    # Then: untraceable or non-TEST_CASE files fail closed, while the clean file passes.
    assert missing == [
        "src/cpp/example/tests/dynamic_tests.cpp",
        "src/cpp/example/tests/fixture_tests.cpp",
        "src/cpp/example/tests/scenario_tests.cpp",
        "src/cpp/example/tests/template_tests.cpp",
    ]


def test_should_raise_registry_error_when_ctest_json_listing_lacks_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a configured CMake build directory whose ctest JSON output omits the 'tests' key.
    tracked = _write_files(
        tmp_path,
        {
            "src/cpp/example/tests/sample_tests.cpp": "int main() { return 0; }\n",
            "build/build.ninja": "",
        },
    )
    monkeypatch.setattr(
        "kamerton_quality.ctest_cpp.subprocess.run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(["ctest"], 0, "{}", ""),
    )
    row = [str(fixture_executable("ctest")), "--test-dir", "build", "--output-on-failure"]
    # When: C++ CTest tracing reads the malformed JSON listing.
    # Then: RegistryError is raised instead of an unhandled KeyError traceback.
    with pytest.raises(RegistryError, match="missing 'tests' list"):
        unrun_cpp(tmp_path, tracked, [row])
