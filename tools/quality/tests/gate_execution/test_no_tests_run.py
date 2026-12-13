"""A registered test command that ran no tests fails, whatever the runner's own exit status."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path, PurePosixPath

import pytest
from kamerton_build import shared_tools
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets, run_registered_gates
from kamerton_quality.no_tests_run import NO_TESTS_EXIT, judged_exit, judges, no_tests_reason

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_ROOT = Path(__file__).resolve().parents[4]
_CARGO_NONE = (
    "running 0 tests\n\n"
    "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; "
    "finished in 0.00s\n"
)
_CARGO_SOME = (
    "running 2 tests\n..\n"
    "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; "
    "finished in 0.01s\n"
)
_DOTNET_NONE = (
    "No test is available in Tests.dll. Make sure that test discoverers and executors "
    "are registered and try again.\n"
)
_DOTNET_ZERO_TOTAL = (
    "Passed!  - Failed:     0, Passed:     0, Skipped:     0, Total:     0, Duration: 1 ms\n"
)
_DOTNET_SOME = (
    "Passed!  - Failed:     0, Passed:    12, Skipped:     0, Total:    12, Duration: 2 s\n"
)
_DOTNET_NORMAL_ZERO_TOTAL = "Test Run Successful.\nTotal tests: 0\n Total time: 1.2 Seconds\n"
_DOTNET_NORMAL_SOME = (
    "Test Run Successful.\nTotal tests: 38\n     Passed: 38\n Total time: 3.6 Seconds\n"
)
_DOTNET_ONLY_SKIPS = (
    "Passed!  - Failed:     0, Passed:     0, Skipped:     3, Total:     3, Duration: 2 s\n"
)
_DOTNET_NORMAL_ONLY_SKIPS = (
    "Test Run Successful.\nTotal tests: 3\n    Skipped: 3\n Total time: 3.6 Seconds\n"
)
_CTEST_NONE = "No tests were found!!!\n"
_CTEST_SOME = "100% tests passed, 0 tests failed out of 5\n\nTotal Test time (real) = 0.10 sec\n"
_CTEST_ONLY_SKIPS = (
    "100% tests passed, 0 tests failed out of 1\n\n"
    "Total Test time (real) = 0.00 sec\n\n"
    "The following tests did not run:\n"
    "\t  1 - skip_one (Skipped)\n"
)
_CTEST_SKIPPED_AND_DISABLED = (
    "100% tests passed, 0 tests failed out of 1\n\n"
    "Total Test time (real) = 0.00 sec\n\n"
    "The following tests did not run:\n"
    "\t  1 - skip_one (Skipped)\n"
    "\t  2 - disabled_one (Disabled)\n"
)
_CTEST_MIXED_SKIP = (
    "100% tests passed, 0 tests failed out of 2\n\n"
    "Total Test time (real) = 0.00 sec\n\n"
    "The following tests did not run:\n"
    "\t  1 - skip_one (Skipped)\n"
)
_CTEST_PASS_AND_DISABLED = (
    "100% tests passed, 0 tests failed out of 1\n\n"
    "Total Test time (real) = 0.00 sec\n\n"
    "The following tests did not run:\n"
    "\t  2 - disabled_one (Disabled)\n"
)
_JULIA_SOME = (
    "Test Summary: | Pass  Broken  Total  Time\nKamerton      |   12       3     15  1.2s\n"
)
_JULIA_BROKEN_ONLY = "Test Summary: | Broken  Total  Time\nKamerton      |      3      3  1.2s\n"
_JULIA_BLANK_PASS = (
    "Test Summary: | Pass  Broken  Total  Time\nKamerton      |            3      3  1.2s\n"
)
_JULIA_EMPTY_SET = "Test Summary: | Total  Time\nempty         |     0  0.0s\n"
_MOJO_NONE = "mkdir -p build/mojo\n"
_MOJO_SOME = "==> src/mojo/tests/a_tests.mojo\nall passed\n"

_DOTNET_NORMAL_ROW = ("dotnet", "test", "Tests.csproj", "--logger", "console;verbosity=normal")


def _install_runner(bin_folder: Path, argv: tuple[str, ...], output: str) -> None:
    """A stand-in for the runner's executable: prints a fixed report and exits 0."""
    bin_folder.mkdir(exist_ok=True)
    executable = bin_folder / argv[0]
    executable.write_text(f"#!/bin/sh\ncat <<'REPORT'\n{output}REPORT\nexit 0\n", encoding="utf-8")
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)


def _run_gate(tmp_path: Path, argv: tuple[str, ...]) -> bool:
    component = QualityComponent(
        "smoke_harness", "interpreted", Path(), {"test": (argv,)}, SourceBudgets(450, 80, 300, 10)
    )
    return run_registered_gates(tmp_path, (component,))


@pytest.fixture
def runner_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    monkeypatch.setattr(shared_tools, "julia_row_inputs", lambda *_args: {})
    return tmp_path / "bin"


@pytest.mark.parametrize(
    ("argv", "none"),
    (
        pytest.param(("cargo", "+1.99.1", "test", "-p", "kamerton-x"), _CARGO_NONE, id="cargo"),
        pytest.param(("dotnet", "test", "Tests.csproj"), _DOTNET_NONE, id="dotnet-none"),
        pytest.param(("dotnet", "test", "Tests.csproj"), _DOTNET_ZERO_TOTAL, id="dotnet-total-0"),
        pytest.param(_DOTNET_NORMAL_ROW, _DOTNET_NORMAL_ZERO_TOTAL, id="dotnet-normal-total-0"),
        pytest.param(
            ("dotnet", "test", "Tests.csproj"), _DOTNET_ONLY_SKIPS, id="dotnet-all-skipped"
        ),
        pytest.param(_DOTNET_NORMAL_ROW, _DOTNET_NORMAL_ONLY_SKIPS, id="dotnet-normal-all-skipped"),
        pytest.param(("ctest", "--test-dir", "build/x"), _CTEST_NONE, id="ctest"),
        pytest.param(("ctest", "--test-dir", "build/x"), _CTEST_ONLY_SKIPS, id="ctest-all-skipped"),
        pytest.param(
            ("ctest", "--test-dir", "build/x"),
            _CTEST_SKIPPED_AND_DISABLED,
            id="ctest-skipped-and-disabled",
        ),
        pytest.param(("julia", "--project=p", "runtests.jl"), "", id="julia-no-summary"),
        pytest.param(("julia", "--project=p", "runtests.jl"), _JULIA_EMPTY_SET, id="julia-none"),
        pytest.param(
            ("julia", "--project=p", "runtests.jl"), _JULIA_BROKEN_ONLY, id="julia-broken"
        ),
        pytest.param(
            ("julia", "--project=p", "runtests.jl"), _JULIA_BLANK_PASS, id="julia-blank-pass"
        ),
        pytest.param(("make", "-f", "Makefile", "test-mojo-gates"), _MOJO_NONE, id="mojo"),
    ),
)
def test_should_fail_the_gate_when_the_runner_exits_zero_after_running_no_tests(
    tmp_path: Path,
    runner_on_path: Path,
    capfd: pytest.CaptureFixture[str],
    argv: tuple[str, ...],
    none: str,
) -> None:
    # Given: a runner that prints a report without any test and exits 0
    _install_runner(runner_on_path, argv, none)
    # When: the registered test gate runs it
    passed = _run_gate(tmp_path, argv)
    # Then: the gate fails and the message says that no tests ran
    assert not passed
    assert "ran no tests" in capfd.readouterr().err


@pytest.mark.parametrize(
    ("argv", "some"),
    (
        pytest.param(("cargo", "+1.99.1", "test", "-p", "kamerton-x"), _CARGO_SOME, id="cargo"),
        pytest.param(("dotnet", "test", "Tests.csproj"), _DOTNET_SOME, id="dotnet-none"),
        pytest.param(("dotnet", "test", "Tests.csproj"), _DOTNET_SOME, id="dotnet-total-0"),
        pytest.param(_DOTNET_NORMAL_ROW, _DOTNET_NORMAL_SOME, id="dotnet-normal-total-0"),
        pytest.param(
            ("dotnet", "test", "Tests.csproj"),
            "Passed!  - Failed: 0, Passed: 1, Skipped: 3, Total: 4, Duration: 2 s\n",
            id="dotnet-mixed",
        ),
        pytest.param(
            _DOTNET_NORMAL_ROW,
            "Test Run Successful.\nTotal tests: 4\n     Passed: 1\n    Skipped: 3\n",
            id="dotnet-normal-mixed",
        ),
        pytest.param(("ctest", "--test-dir", "build/x"), _CTEST_SOME, id="ctest"),
        pytest.param(("ctest", "--test-dir", "build/x"), _CTEST_MIXED_SKIP, id="ctest-mixed"),
        pytest.param(
            ("ctest", "--test-dir", "build/x"),
            _CTEST_PASS_AND_DISABLED,
            id="ctest-pass-and-disabled",
        ),
        pytest.param(("julia", "--project=p", "runtests.jl"), _JULIA_SOME, id="julia-no-summary"),
        pytest.param(("julia", "--project=p", "runtests.jl"), _JULIA_SOME, id="julia-none"),
        pytest.param(("make", "-f", "Makefile", "test-mojo-gates"), _MOJO_SOME, id="mojo"),
    ),
)
def test_should_pass_the_gate_when_the_runner_ran_tests_and_exits_zero(
    tmp_path: Path, runner_on_path: Path, argv: tuple[str, ...], some: str
) -> None:
    # Given: the same runner printing a report with tests
    _install_runner(runner_on_path, argv, some)
    # When: the registered test gate runs it
    # Then: the gate passes
    assert _run_gate(tmp_path, argv)


def test_should_pass_the_gate_when_a_documentation_test_run_finds_no_documentation_tests(
    tmp_path: Path, runner_on_path: Path
) -> None:
    # Given: cargo's documentation-test run, which may legitimately find nothing to run
    argv = ("cargo", "test", "--doc", "-p", "kamerton-x")
    _install_runner(runner_on_path, argv, _CARGO_NONE)
    # When: the registered test gate runs it
    # Then: the gate passes
    assert _run_gate(tmp_path, argv)


def test_should_fail_the_gate_with_a_message_when_pytest_collects_no_tests(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a folder with no test and the real pytest, which exits 5 for it
    (tmp_path / "tests").mkdir()
    argv = (sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "tests")
    # When: the registered test gate runs it
    passed = _run_gate(tmp_path, argv)
    # Then: the gate fails and names the cause instead of showing a bare exit status
    assert not passed
    assert "pytest collected no tests" in capfd.readouterr().err


def test_should_pass_the_gate_when_pytest_collects_a_test(tmp_path: Path) -> None:
    # Given: a folder with one passing test and the real pytest
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_one.py").write_text("def test_one():\n    assert True\n")
    argv = (sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "tests")
    # When: the registered test gate runs it
    # Then: the gate passes
    assert _run_gate(tmp_path, argv)


@pytest.fixture
def real_ctest_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_folder = tmp_path / "ctest-bin"
    bin_folder.mkdir()
    (bin_folder / "ctest").symlink_to(fixture_executable("ctest"))
    monkeypatch.setenv("PATH", str(bin_folder))


@pytest.mark.usefixtures("real_ctest_on_path")
def test_should_fail_the_gate_when_real_ctest_skips_every_registered_test(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: a real CTest suite whose only test exits with SKIP_RETURN_CODE 77
    suite = tmp_path / "ctest-all-skipped"
    suite.mkdir()
    (suite / "CTestTestfile.cmake").write_text(
        'add_test(skip_one "/bin/sh" "-c" "exit 77")\n'
        "set_tests_properties(skip_one PROPERTIES SKIP_RETURN_CODE 77)\n",
        encoding="utf-8",
    )
    argv = ("ctest", "--test-dir", str(suite), "--output-on-failure")
    # When: the registered test gate runs the real CTest binary
    passed = _run_gate(tmp_path, argv)
    # Then: the gate fails closed and reports the skipped count
    stderr = capfd.readouterr().err
    assert not passed
    assert "ran no tests" in stderr and "1 skipped" in stderr


@pytest.mark.usefixtures("real_ctest_on_path")
def test_should_pass_the_gate_when_real_ctest_runs_both_passing_and_skipped_tests(
    tmp_path: Path,
) -> None:
    # Given: a real CTest suite with one skipped test and one passing test
    suite = tmp_path / "ctest-mixed"
    suite.mkdir()
    (suite / "CTestTestfile.cmake").write_text(
        'add_test(skip_one "/bin/sh" "-c" "exit 77")\n'
        "set_tests_properties(skip_one PROPERTIES SKIP_RETURN_CODE 77)\n"
        'add_test(pass_one "/bin/sh" "-c" "exit 0")\n',
        encoding="utf-8",
    )
    argv = ("ctest", "--test-dir", str(suite), "--output-on-failure")
    # When: the registered test gate runs the real CTest binary
    # Then: the gate passes because at least one non-skipped test ran
    assert _run_gate(tmp_path, argv)


@pytest.mark.parametrize(
    ("gate", "argv", "status"),
    (
        pytest.param("test", ("cargo", "test"), 1, id="failed-test-gate"),
        pytest.param("build", ("cargo", "build"), 0, id="build-gate"),
    ),
)
def test_should_keep_the_exit_status_when_the_gate_failed_or_is_no_test_gate(
    tmp_path: Path, gate: str, argv: tuple[str, ...], status: int
) -> None:
    # Given: a finished command that printed no summary, with the status it exited with
    stem = tmp_path / f"smoke_harness.{gate}.0"
    stem.with_name(f"{stem.name}.stdout.log").write_text("", encoding="utf-8")
    # When: the exit status is judged
    judged = judged_exit(gate, argv, status, stem)
    # Then: it stays as it was: only a test run that exited 0 can be a run of no tests
    assert judged == status


@pytest.mark.parametrize(
    "prefix",
    (
        pytest.param("", id="empty-prefix"),
        pytest.param(_CARGO_SOME, id="cargo-prefix"),
    ),
)
def test_should_refuse_to_certify_execution_when_its_log_was_cut_at_the_bound(prefix: str) -> None:
    # Given: a log that reached the saved-output bound, so its summary may be missing
    output = prefix + "[command log bound reached; the forwarded build stream has the rest]\n"
    # When: the zero-test judgement reads it
    # Then: the retained prefix alone cannot attest to the completed run.
    reason = no_tests_reason(("cargo", "test"), 0, output)
    assert reason is not None and "truncated" in reason


def test_should_record_the_no_tests_status_when_a_test_gate_ran_nothing(tmp_path: Path) -> None:
    # Given: a cargo test log without any test
    stem = tmp_path / "smoke_harness.test.0"
    stem.with_name(f"{stem.name}.stdout.log").write_text(_CARGO_NONE, encoding="utf-8")
    # When: the exit status is judged
    # Then: the recorded status is the no-tests status
    assert judged_exit("test", ("cargo", "test"), 0, stem) == NO_TESTS_EXIT


def test_should_count_ignored_tests_in_the_message_when_cargo_ran_only_ignored_tests() -> None:
    # Given: a cargo run whose three tests are all ignored
    output = (
        "running 3 tests\n"
        "test result: ok. 0 passed; 0 failed; 3 ignored; 0 measured; 0 filtered out; "
        "finished in 0.00s\n"
    )
    # When: the run is judged
    reason = no_tests_reason(("cargo", "test"), 0, output)
    # Then: it ran no test, and the message shows the ignored ones
    assert reason is not None and "3 ignored" in reason


def test_should_name_the_summary_format_when_cargo_printed_no_result_line() -> None:
    # Given: a cargo run whose output holds no `test result:` line at all
    # When: the run is judged
    reason = no_tests_reason(("cargo", "test"), 0, "Finished `test` profile\n")
    # Then: the message points at the missing summary, not at an empty test run
    assert reason is not None and "no `test result:` line" in reason


def _registered_test_rows() -> list[tuple[str, int, tuple[str, ...]]]:
    registry = json.loads((_ROOT / "spec/quality-gates.json").read_bytes())
    return [
        (component["component_id"], index, tuple(argv))
        for component in registry["components"]
        for index, argv in enumerate(component["gates"].get("test", []))
    ]


def test_should_hold_every_registered_row_to_a_test_count_when_its_runner_counts_tests() -> None:
    # Given: every registered test row, and the runners whose summaries are read
    runners = {"cargo", "dotnet", "ctest", "julia"}
    exempt = {"--doc", "--no-run"}
    # When: each row that runs one of them (even by a full path), or the Mojo test target, is
    # asked whether it is judged
    unjudged = [
        f"{component}.test.{index}"
        for component, index, argv in _registered_test_rows()
        if (
            runners & {PurePosixPath(token).name for token in argv}
            or ("make" in argv and any(token.startswith("test-mojo") for token in argv))
        )
        and not exempt & set(argv)
        and not judges(argv)
    ]
    # Then: none slips past unjudged, as a changed spelling of a row would make it
    assert unjudged == []
