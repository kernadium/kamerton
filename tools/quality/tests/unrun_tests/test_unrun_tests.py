"""Every test file is run by a registered test row or is on the exceptions list; the rest fails."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest
from kamerton_quality import unrun_tests
from kamerton_quality.gate_registry import RegistryError

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

_MAKE_ROW = ["make", "-f", "src/mojo/Makefile", "test-all"]
_PYTEST_ROW = ["python", "-m", "pytest", "tests"]
_DOTNET_ROW = ["dotnet", "test", "src/dotnet/A.Tests/A.Tests.csproj", "--no-build"]
_JULIA_ROW = ["julia", "src/julia/p/test/runtests.jl"]
_NODE_ROW = ["node", "--test", "web/run.test.mjs"]
_MAKEFILE = """\
# TEST_ROOT := src/mojo/tests/commented_tests.mojo
TESTS := src/mojo/tests/run_tests.mojo
test-all: test-run
\t$(MOJO) build $(TESTS)
\tpython -m unittest discover -v -s src/mojo/tests/py -p test_run.py
\tcc src/mojo/tests/c/run_tests.c
# \tsrc/mojo/tests/commented_tests.mojo
test-run:
\tmojo test src/mojo/tests/other_run_tests.mojo
test-unreached:
\tmojo test src/mojo/tests/unreached_tests.mojo
\tpython -m unittest discover -s src/mojo/tests/py -p test_unreached.py
"""
_FILES = {
    "tests/test_run.py": "def test_a(): pass\n",
    "tests/test_missing.py": "def test_b(): pass\n",
    "tests/odd_name_controls.py": "def test_should_c(): pass\n",
    "tests/support.py": "def helper(): pass\n",
    "src/cpp/example/tests/unregistered.cmake": 'message(FATAL_ERROR "not registered")\n',
    "src/cpp/example/tests/unregistered_tests.cpp": 'TEST_CASE("unregistered") {}\n',
    "src/dotnet/A.Tests/ATests.cs": "using Xunit;\n[Fact] public void A() {}\n",
    "src/dotnet/Other/OtherTests.cs": "using Xunit;\n[Fact] public void B() {}\n",
    "src/julia/p/test/runtests.jl": 'include("run_tests.jl")\n# include("commented_tests.jl")\n'
    '#= include("blocked_tests.jl") =#\ninclude(joinpath(dir, name))\n'
    'include(joinpath(dir, "mixed_tests.jl"))\ninclude(path); println("printed_tests.jl")\n',
    "src/julia/p/test/run_tests.jl": "@test true\n",
    "src/julia/p/test/commented_tests.jl": "@test true\n",
    "src/julia/p/test/blocked_tests.jl": "@test true\n",
    "src/julia/p/test/computed_tests.jl": "@test true\n",
    "src/julia/p/test/mixed_tests.jl": "@test true\n",
    "src/julia/p/test/printed_tests.jl": "@test true\n",
    "src/mojo/Makefile": _MAKEFILE,
    "src/mojo/tests/run_tests.mojo": "def main():\n    pass\n",
    "src/mojo/tests/other_run_tests.mojo": "def main():\n    pass\n",
    "src/mojo/tests/commented_tests.mojo": "def main():\n    pass\n",
    "src/mojo/tests/unreached_tests.mojo": "def main():\n    pass\n",
    "src/mojo/tests/helper_support.mojo": "def helper():\n    pass\n",
    "src/mojo/tests/py/test_run.py": "def test_d(): pass\n",
    "src/mojo/tests/py/test_unreached.py": "def test_e(): pass\n",
    "src/mojo/tests/c/run_tests.c": "int main(void) { return 0; }\n",
    "src/mojo/tests/c/lost_tests.c": "int main(void) { return 0; }\n",
    "src/rust/example/src/unregistered_tests.rs": "#[test]\nfn should_fail_if_unrun() {}\n",
    "web/run.test.mjs": "test();\n",
    "web/lost.test.mjs": "test();\n",
    "vendor/x/tests/test_vendor.py": "def test_v(): pass\n",
}
_UNRUN = [
    "src/cpp/example/tests/unregistered.cmake",
    "src/cpp/example/tests/unregistered_tests.cpp",
    "src/dotnet/Other/OtherTests.cs",
    "src/julia/p/test/blocked_tests.jl",
    "src/julia/p/test/commented_tests.jl",
    "src/julia/p/test/computed_tests.jl",
    "src/julia/p/test/mixed_tests.jl",
    "src/julia/p/test/printed_tests.jl",
    "src/mojo/tests/c/lost_tests.c",
    "src/mojo/tests/commented_tests.mojo",
    "src/mojo/tests/py/test_unreached.py",
    "src/mojo/tests/unreached_tests.mojo",
    "src/rust/example/src/unregistered_tests.rs",
    "tests/odd_name_controls.py",
    "tests/test_missing.py",
    "web/lost.test.mjs",
]


def _repository(
    tmp_path: Path,
    exceptions: list[dict[str, str]] | None = None,
    rows: list[list[str]] | None = None,
    files: Mapping[str, str] | None = None,
    build_rows: list[list[str]] | None = None,
) -> Path:
    gates: dict[str, list[list[str]]] = {
        "test": (
            rows
            if rows is not None
            else [_PYTEST_ROW, _DOTNET_ROW, _JULIA_ROW, _NODE_ROW, _MAKE_ROW]
        )
    }
    if build_rows is not None:
        gates["build"] = build_rows
    registry = {"components": [{"gates": gates}]}
    planted = {
        **_FILES,
        "src/dotnet/A.Tests/A.Tests.csproj": "<Project />",
        **(files or {}),
        "spec/quality-gates.json": json.dumps(registry),
        "spec/unrun-test-exceptions.json": json.dumps(
            {"schema": "unrun-test-exceptions-v1", "exceptions": exceptions or []}
        ),
    }
    for name, text in planted.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    git = str(fixture_executable("git"))
    subprocess.run([git, "init", "-q", str(tmp_path)], check=True)
    subprocess.run([git, "-C", str(tmp_path), "add", "-A"], check=True)
    stage_fixture_git(tmp_path)
    return tmp_path


def _collect_only_the_run_file(_root: Path, _command: object) -> set[str]:
    return {"tests/test_run.py", "tests/support.py"}


def _unrun(findings: list[str]) -> list[str]:
    return [line.removeprefix("UNRUN_TEST_FILE ") for line in findings if "TEST_FILE" in line]


def test_should_report_each_unrun_test_file_when_no_registered_test_row_reaches_it(
    tmp_path: Path,
) -> None:
    # Given: unrun files in every checked language, including a file named only in a comment,
    # a file named only by an unreached make target, a commented-out include and a computed one.
    root = _repository(tmp_path)
    # When: the check runs with a collector that finds only tests/test_run.py.
    findings = unrun_tests.find_findings(root, _collect_only_the_run_file)
    # Then: exactly the unrun files are named, vendor code and helpers are not.
    assert findings == [f"UNRUN_TEST_FILE {name}" for name in _UNRUN]


def test_should_report_every_mojo_and_make_run_python_file_when_no_make_row_is_registered(
    tmp_path: Path,
) -> None:
    # Given: no registered make row, though the Makefile names all of its files.
    root = _repository(tmp_path, rows=[_PYTEST_ROW, _JULIA_ROW])
    # When: the check runs.
    unrun = _unrun(unrun_tests.find_findings(root, _collect_only_the_run_file))
    # Then: no Mojo entry file, C program or unittest file counts as run.
    for name in (
        "src/mojo/tests/run_tests.mojo",
        "src/mojo/tests/other_run_tests.mojo",
        "src/mojo/tests/c/run_tests.c",
        "src/mojo/tests/py/test_run.py",
    ):
        assert name in unrun


@pytest.mark.parametrize(
    ("project", "row"),
    (
        pytest.param(
            '<Project><ItemGroup><Compile Remove="**/*" /></ItemGroup></Project>',
            _DOTNET_ROW,
            id="compile-remove",
        ),
        pytest.param(
            "<Project><PropertyGroup><EnableDefaultCompileItems>false</EnableDefaultCompileItems>"
            "</PropertyGroup></Project>",
            _DOTNET_ROW,
            id="default-items-off",
        ),
        pytest.param("<Project />", [*_DOTNET_ROW, "--filter", "Category=fast"], id="filter"),
        pytest.param("<Project", _DOTNET_ROW, id="unreadable-project"),
    ),
)
def test_should_count_a_dotnet_project_as_unrun_when_the_tool_cannot_trace_what_it_compiles(
    tmp_path: Path, project: str, row: list[str]
) -> None:
    # Given: a registered test project that removes files, turns off default items, is run with
    # a filter, or cannot be parsed.
    root = _repository(tmp_path, rows=[row], files={"src/dotnet/A.Tests/A.Tests.csproj": project})
    # When: the check runs.
    unrun = _unrun(unrun_tests.find_findings(root, _collect_only_the_run_file))
    # Then: its test file counts as not run.
    assert "src/dotnet/A.Tests/ATests.cs" in unrun


def test_should_count_dotnet_project_as_run_when_trait_filters_are_complementary(
    tmp_path: Path,
) -> None:
    # Given: A .NET test project split across Category!=Allocation and Category=Allocation rows.
    complementary = _repository(
        tmp_path / "paired",
        rows=[
            [*_DOTNET_ROW, "--filter", "Category!=Allocation"],
            [*_DOTNET_ROW, "--filter", "Category=Allocation"],
        ],
        files={"src/dotnet/A.Tests/A.Tests.csproj": "<Project />"},
    )
    # When: unrun_tests inspects the registry with complementary trait partitions.
    paired_unrun = _unrun(unrun_tests.find_findings(complementary, _collect_only_the_run_file))
    # Then: exact complementary trait partitions cover the project.
    assert "src/dotnet/A.Tests/ATests.cs" not in paired_unrun


def test_should_flag_dotnet_project_as_unrun_when_trait_filters_are_mismatched(
    tmp_path: Path,
) -> None:
    # Given: A .NET test project with mismatched trait filters on its rows.
    mismatched = _repository(
        tmp_path / "mismatched",
        rows=[
            [*_DOTNET_ROW, "--filter", "Category!=Allocation"],
            [*_DOTNET_ROW, "--filter", "Category=Other"],
        ],
        files={"src/dotnet/A.Tests/A.Tests.csproj": "<Project />"},
    )
    # When: unrun_tests inspects the registry with mismatched trait filters.
    mismatched_unrun = _unrun(unrun_tests.find_findings(mismatched, _collect_only_the_run_file))
    # Then: mismatched pairs fail closed and leave the project unrun.
    assert "src/dotnet/A.Tests/ATests.cs" in mismatched_unrun


def test_should_not_count_a_dotnet_build_row_or_a_commented_link_when_files_are_traced(
    tmp_path: Path,
) -> None:
    # Given: a build row naming the other project, and a link to its file inside a comment.
    rows = [_DOTNET_ROW, ["dotnet", "build", "src/dotnet/Other/Other.csproj"]]
    project = '<Project><!-- <Compile Include="../Other/OtherTests.cs" /> --></Project>'
    root = _repository(
        tmp_path,
        rows=rows,
        files={
            "src/dotnet/A.Tests/A.Tests.csproj": project,
            "src/dotnet/Other/Other.csproj": "<Project />",
        },
    )
    # When: the check runs.
    unrun = _unrun(unrun_tests.find_findings(root, _collect_only_the_run_file))
    # Then: the other project's test file is unrun, the registered project's file is run.
    assert "src/dotnet/Other/OtherTests.cs" in unrun
    assert "src/dotnet/A.Tests/ATests.cs" not in unrun


def test_should_count_a_linked_dotnet_test_file_as_run_when_the_project_includes_it(
    tmp_path: Path,
) -> None:
    # Given: a registered project that links the other test file.
    project = (
        '<Project><ItemGroup><Compile Include="../Other/OtherTests.cs" /></ItemGroup></Project>'
    )
    root = _repository(tmp_path, files={"src/dotnet/A.Tests/A.Tests.csproj": project})
    # When: the check runs.
    unrun = _unrun(unrun_tests.find_findings(root, _collect_only_the_run_file))
    # Then: the linked file counts as run.
    assert "src/dotnet/Other/OtherTests.cs" not in unrun


def test_should_accept_an_exception_when_the_file_is_unrun_and_listed(tmp_path: Path) -> None:
    # Given: two unrun files on the exceptions list.
    root = _repository(
        tmp_path,
        [
            {"path": "tests/test_missing.py", "reason": "Run by a check outside the registry."},
            {"path": "web/lost.test.mjs", "reason": "Kept for a later row."},
        ],
    )
    # When: the check runs.
    unrun = _unrun(unrun_tests.find_findings(root, _collect_only_the_run_file))
    # Then: those two are no longer findings, the others remain.
    assert "tests/test_missing.py" not in unrun and "web/lost.test.mjs" not in unrun
    assert "src/julia/p/test/blocked_tests.jl" in unrun


def test_should_fail_a_stale_exception_when_a_registered_row_runs_the_file_or_it_is_gone(
    tmp_path: Path,
) -> None:
    # Given: an exception for a collected file and one for a deleted file.
    root = _repository(
        tmp_path,
        [
            {"path": "tests/test_run.py", "reason": "No longer needed."},
            {"path": "tests/test_gone.py", "reason": "Deleted."},
        ],
    )
    # When: the check runs.
    findings = unrun_tests.find_findings(root, _collect_only_the_run_file)
    # Then: both exceptions are reported as stale.
    stale = [line.split(":")[0] for line in findings if line.startswith("UNRUN_EXCEPTION_STALE")]
    assert stale == [
        "UNRUN_EXCEPTION_STALE tests/test_gone.py",
        "UNRUN_EXCEPTION_STALE tests/test_run.py",
    ]


def test_should_pass_when_every_unrun_test_file_is_listed_as_an_exception(
    tmp_path: Path,
) -> None:
    # Given: every unrun file across all checked languages is listed as an exception.
    root = _repository(tmp_path, [{"path": name, "reason": "Listed."} for name in _UNRUN])
    # When: the check runs.
    findings = unrun_tests.find_findings(root, _collect_only_the_run_file)
    # Then: no findings remain and the command exits with 0.
    assert findings == []
    assert unrun_tests.main(["--repository-root", str(root)], _collect_only_the_run_file) == 0


def test_should_report_a_failed_trace_and_keep_the_other_findings_when_a_makefile_is_missing(
    tmp_path: Path,
) -> None:
    # Given: a registered make row whose Makefile does not exist.
    row = ["make", "-f", "src/mojo/Missing.mk", "test-all"]
    root = _repository(tmp_path, rows=[_PYTEST_ROW, _DOTNET_ROW, _JULIA_ROW, _NODE_ROW, row])
    # When: the check runs.
    findings = unrun_tests.find_findings(root, _collect_only_the_run_file)
    # Then: the failed traces are findings, the other languages are still reported, and the
    # check fails.
    assert any(line.startswith("UNRUN_TRACE_FAILED mojo") for line in findings)
    assert "UNRUN_TEST_FILE web/lost.test.mjs" in findings
    assert unrun_tests.main(["--repository-root", str(root)], _collect_only_the_run_file) == 1


def test_should_refuse_a_malformed_exceptions_file_when_a_row_lacks_its_reason(
    tmp_path: Path,
) -> None:
    # Given: a row with a path and no reason.
    root = _repository(tmp_path)
    (root / unrun_tests.EXCEPTIONS_PATH).write_text(
        json.dumps({"schema": "unrun-test-exceptions-v1", "exceptions": [{"path": "x"}]})
    )
    # When: the check reads the file.
    # Then: it refuses it.
    with pytest.raises(RegistryError, match="malformed"):
        unrun_tests.find_findings(root, _collect_only_the_run_file)


def test_should_collect_only_what_the_registered_pytest_row_selects_when_it_really_runs(
    tmp_path: Path,
) -> None:
    # Given: a small tree with a collected file, a file deselected by -m, a file excluded by
    # --ignore, and a registered row run with the real pytest.
    files = {
        "tests/test_kept.py": "def test_a(): pass\n",
        "tests/test_marked.py": "import pytest\n@pytest.mark.slow\ndef test_b(): pass\n",
        "tests/skipped/test_ignored.py": "def test_c(): pass\n",
        "pytest.ini": "[pytest]\nmarkers = slow: slow tests\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    row = [sys.executable, "-m", "pytest", "-m", "not slow", "--ignore=tests/skipped", "tests"]
    # When: the collection runs.
    collected = unrun_tests.collect_pytest(tmp_path, row)
    # Then: only the selected file is collected.
    assert collected == {"tests/test_kept.py"}


def test_should_raise_when_the_registered_pytest_row_cannot_collect(tmp_path: Path) -> None:
    # Given: a registered row whose test module does not import.
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_broken.py").write_text("import module_that_does_not_exist\n")
    row = [sys.executable, "-m", "pytest", "tests"]
    # When: the registered row is collected.
    # Then: the trace fails instead of reporting no tests.
    with pytest.raises(RegistryError, match="collection failed"):
        unrun_tests.collect_pytest(tmp_path, row)


def test_should_report_trace_failures_when_ctest_or_cargo_json_omits_tests_or_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a repository whose CTest JSON lacks 'tests' and Cargo metadata lacks target 'kind'.
    rows = [
        _PYTEST_ROW,
        _DOTNET_ROW,
        _JULIA_ROW,
        _NODE_ROW,
        _MAKE_ROW,
        ["ctest", "--test-dir", "build", "--output-on-failure"],
        ["cargo", "test", "--manifest-path", "Cargo.toml"],
    ]
    root = _repository(tmp_path, rows=rows, files={"build/build.ninja": ""})
    bad_cargo = json.dumps(
        {
            "packages": [
                {
                    "id": "demo",
                    "name": "demo",
                    "targets": [{"name": "demo", "src_path": "src/lib.rs"}],
                }
            ],
            "workspace_default_members": ["demo"],
        }
    )
    real_run: Callable[..., object] = subprocess.run

    def fake_run(argv: Sequence[str], *args: object, **kwargs: object) -> object:
        if argv and Path(argv[0]).name == "ctest":
            return subprocess.CompletedProcess(argv, 0, "{}", "")
        if argv and Path(argv[0]).name == "cargo":
            return subprocess.CompletedProcess(argv, 0, bad_cargo, "")
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    # When: unrun_tests aggregates findings across all tracers.
    findings = unrun_tests.find_findings(root, _collect_only_the_run_file)
    # Then: malformed JSON turns into UNRUN_TRACE_FAILED findings instead of a traceback.
    assert any(line.startswith("UNRUN_TRACE_FAILED cpp: ") for line in findings)
    assert any(line.startswith("UNRUN_TRACE_FAILED cpp_scripts: ") for line in findings)
    assert any(line.startswith("UNRUN_TRACE_FAILED rust: ") for line in findings)


@pytest.mark.parametrize(
    ("makefile_body", "expected_fragment"),
    [
        pytest.param(
            ".PHONY: Release build-ctrl\n"
            "Release: build-ctrl\n"
            "\t@python3 check.py --control build/ctrl-host\n"
            "build-ctrl:\n"
            "\t@mojo build src/mojo/tests/ctrl_tests.mojo -o build/ctrl-host\n",
            None,
            id="clean-build-target-passes",
        ),
        pytest.param(
            ".PHONY: Release build-ctrl\n"
            "Release:\n"
            "\t@python3 check.py --control build/ctrl-host\n"
            "build-ctrl:\n"
            "\t@mojo build src/mojo/tests/ctrl_tests.mojo -o build/ctrl-host\n",
            "build target 'build-ctrl' is not reached",
            id="build-target-dropped-from-release",
        ),
        pytest.param(
            ".PHONY: Release build-ctrl\n"
            "Release: build-ctrl\n"
            "\t@python3 check.py --control build/ctrl-host\n"
            "build-ctrl:\n"
            "\t@mojo build src/mojo/tests/other_tests.mojo -o build/ctrl-host\n",
            "build target 'build-ctrl' does not reference src/mojo/tests/ctrl_tests.mojo",
            id="build-target-stops-compiling-file",
        ),
        pytest.param(
            ".PHONY: Release build-ctrl\n"
            "Release: build-ctrl\n"
            "\t@true\n"
            "build-ctrl:\n"
            "\t@mojo build src/mojo/tests/ctrl_tests.mojo -o build/ctrl-host\n",
            "build target 'build-ctrl' builds 'build/ctrl-host' without executing it",
            id="build-target-builds-without-executing",
        ),
    ],
)
def test_should_verify_build_target_runs_excepted_file_when_mutations_are_planted(
    tmp_path: Path, makefile_body: str, expected_fragment: str | None
) -> None:
    # Given: a repository whose unrun Mojo control exception names a registered Make build target.
    control_path = "src/mojo/tests/ctrl_tests.mojo"
    exceptions = [{"path": name, "reason": "fixture"} for name in _UNRUN] + [
        {
            "path": control_path,
            "reason": "Built and executed by the Release build gate (build-ctrl).",
            "build_target": "build-ctrl",
        }
    ]
    root = _repository(
        tmp_path,
        exceptions=exceptions,
        files={
            "src/mojo/Makefile": _MAKEFILE + "\n" + makefile_body,
            control_path: "def main():\n    pass\n",
        },
        build_rows=[["make", "-f", "src/mojo/Makefile", "Release"]],
    )
    # When: unrun_tests checks the repository.
    findings = unrun_tests.find_findings(root, _collect_only_the_run_file)
    # Then: the clean build target passes, while removing the step, file, or run fails loudly.
    if expected_fragment is None:
        assert findings == []
    else:
        assert any(
            line.startswith(f"UNRUN_EXCEPTION_UNVERIFIED {control_path}: ")
            and expected_fragment in line
            for line in findings
        ), findings


@pytest.mark.parametrize(
    "bad_row",
    [
        pytest.param(
            {"path": "x", "reason": "r", "build_target": ""},
            id="empty-build-target",
        ),
        pytest.param(
            {"path": "x", "reason": "r", "extra": "unexpected"},
            id="unknown-exception-field",
        ),
    ],
)
def test_should_refuse_exception_row_when_build_target_is_empty_or_key_is_unknown(
    tmp_path: Path, bad_row: dict[str, str]
) -> None:
    # Given: an exceptions entry with an empty build_target or undeclared extra key.
    root = _repository(tmp_path)
    (root / unrun_tests.EXCEPTIONS_PATH).write_text(
        json.dumps({"schema": "unrun-test-exceptions-v1", "exceptions": [bad_row]})
    )
    # When: unrun_tests loads the exceptions file.
    # Then: it fails closed with RegistryError naming the malformed row.
    with pytest.raises(RegistryError, match="malformed"):
        unrun_tests.find_findings(root, _collect_only_the_run_file)
