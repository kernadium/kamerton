"""`./kamerton test` fails a row whose runner exits 0 after running no tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_build import execution, native_rows
from kamerton_build.registry import BuildError
from kamerton_quality.coverage_rust import coverage_rust_environment

from tools.quality.tests.build_frontdoor.build_frontdoor_support import repository

_CARGO_NONE = (
    "running 0 tests\n\n"
    "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; "
    "finished in 0.00s\n"
)


def test_should_fail_the_native_test_when_every_cargo_row_runs_no_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a Rust family whose cargo rows print "running 0 tests" and exit 0
    registry = repository(tmp_path)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    selected = registry.select(None, "rust_educational")
    launched_rows: set[str] = set()

    def run_that_finds_no_tests(
        _root: Path,
        _command: list[str],
        _inputs: object,
        log_stem: Path,
        _lease: object = None,
    ) -> int:
        launched_rows.add(log_stem.name)
        log_stem.with_name(f"{log_stem.name}.stdout.log").write_text(_CARGO_NONE, encoding="utf-8")
        return 0

    monkeypatch.setattr(native_rows, "run_logged", run_that_finds_no_tests)
    # When: the selected test rows run
    with pytest.raises(BuildError, match="Native gate failed"):
        execution.native(registry, selected, "test", "cpu")
    # Then: the run fails, and the rows that ran no tests are named (not the documentation-test row)
    messages = [line for line in capsys.readouterr().err.splitlines() if "ran no tests" in line]
    (component,) = selected
    cargo_tests = {
        f"{component['component_id']}.test.{index}": command
        for index, command in enumerate(component["gates"]["test"])
        if "cargo" in command and "test" in command and "--no-run" not in command
    }
    doc_tests = {name for name, command in cargo_tests.items() if "--doc" in command}
    executable_tests = cargo_tests.keys() - doc_tests
    assert doc_tests and executable_tests
    assert cargo_tests.keys() <= launched_rows
    assert sorted(line.split(" ran no tests")[0] for line in messages) == sorted(executable_tests)
