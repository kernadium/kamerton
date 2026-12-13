"""Honest branch coverage for smoke CLI, diagnostic I/O, and process edges."""

from __future__ import annotations

import json
import os
import runpy
import selectors
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO, cast
from unittest.mock import Mock

import pytest
from kamerton_smoke import cli as cli_module
from kamerton_smoke import process as process_module
from kamerton_smoke.diagnostic import (
    RULE_DIAGNOSTIC_FIELDS,
    RULE_DIAGNOSTIC_PUBLISHABLE,
    ObservedFile,
    collect_observed_files,
    diagnostic_bytes,
    write_diagnostic,
)
from kamerton_smoke.envelope import JsonObject, SmokeFailure
from kamerton_smoke.process import TerminationStage, run_direct_child
from kamerton_smoke.runner import run_smoke
from kamerton_smoke.verifier import RULE_FILE_SET, verify_smoke

_FINAL_ROOT = Path(__file__).resolve().parents[4]
_FIXTURES = _FINAL_ROOT / "tests/conformance/bootstrap/fixtures"
_ARGPARSE_USAGE_EXIT = 2
_OBSERVED_BYTE_COUNT = 8


def _materialize(tmp_path: Path, fixture_name: str = "positive") -> tuple[Path, Path]:
    (tmp_path / "work").mkdir()
    envelope = tmp_path / "envelope.json"
    envelope.write_bytes((_FIXTURES / fixture_name / "envelope.json").read_bytes())
    return envelope, tmp_path / "diagnostic.json"


@pytest.mark.parametrize(
    ("serialized", "missing"),
    [(b"not-json", False), (b"", True)],
    ids=["invalid-json", "missing-file"],
)
def test_should_reject_diagnostic_fields_when_diagnostic_bytes_are_unavailable(
    tmp_path: Path,
    serialized: bytes,
    missing: bool,
) -> None:
    # Given: a valid envelope and either malformed or absent diagnostic bytes.
    envelope, diagnostic = _materialize(tmp_path)
    if not missing:
        diagnostic.write_bytes(serialized)
    # When: the independent diagnostic loader attempts strict replay.
    with pytest.raises(SmokeFailure) as caught:
        verify_smoke(tmp_path, envelope, diagnostic)
    # Then: retrieval and strict-JSON failures share the diagnostic-fields boundary.
    assert caught.value.rule_id == RULE_DIAGNOSTIC_FIELDS


def test_should_reject_diagnostic_fields_when_required_field_is_removed(tmp_path: Path) -> None:
    # Given: a valid diagnostic with one required top-level field removed.
    envelope, diagnostic = _materialize(tmp_path)
    run_smoke(tmp_path, envelope, diagnostic)
    document = cast(JsonObject, json.loads(diagnostic.read_text(encoding="utf-8")))
    document.pop("files")
    diagnostic.write_bytes(diagnostic_bytes(document))
    # When: exact field equality is checked before semantic replay.
    with pytest.raises(SmokeFailure) as caught:
        verify_smoke(tmp_path, envelope, diagnostic)
    # Then: an omitted field cannot be interpreted as a default.
    assert caught.value.rule_id == RULE_DIAGNOSTIC_FIELDS


def test_should_inventory_regular_and_refused_leaves_when_directory_is_scanned(
    tmp_path: Path,
) -> None:
    # Given: one regular file, a directory, a symlink, and a special FIFO leaf.
    (tmp_path / "nested").mkdir()
    (tmp_path / "regular.txt").write_text("regular", encoding="utf-8")
    (tmp_path / "alias.txt").symlink_to("regular.txt")
    os.mkfifo(tmp_path / "pipe")
    # When: the independent inventory walks without following special paths.
    records, issues = collect_observed_files(tmp_path)
    # Then: only the regular leaf is hashed and both unsafe leaves are named.
    assert records == (
        ObservedFile(
            "regular.txt",
            7,
            "667937c3e7a68ea374716edae34173e66dc54f380cffaccceaf15dfbfad22f99",
        ),
    )
    assert issues == ("symlink:alias.txt", "non_regular:pipe")


def test_should_reject_diagnostic_write_when_parent_is_a_file(tmp_path: Path) -> None:
    # Given: a diagnostic parent path occupied by a regular file.
    parent = tmp_path / "blocked"
    parent.write_text("file", encoding="utf-8")
    # When: direct diagnostic output attempts to create its parent directory.
    with pytest.raises(SmokeFailure) as caught:
        write_diagnostic(parent / "diagnostic.json", {})
    # Then: the I/O refusal is surfaced as a diagnostic-fields failure.
    assert caught.value.rule_id == RULE_DIAGNOSTIC_FIELDS


def test_should_route_run_and_verify_when_cli_receives_valid_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: one known-good envelope and explicit tool-local output path.
    envelope, diagnostic = _materialize(tmp_path)
    common = ["--repository-root", str(tmp_path), "--envelope", str(envelope)]
    # When: run and independent verify are both routed through CLI main.
    run_exit = cli_module.main(["run", *common, "--diagnostic", str(diagnostic)])
    run_output = capsys.readouterr()
    verify_exit = cli_module.main(["verify", *common, "--diagnostic", str(diagnostic)])
    verify_output = capsys.readouterr()
    # Then: both routes report a nonempty, permanently nonpublishable result.
    assert (run_exit, verify_exit) == (0, 0)
    assert "compared_files=1" in run_output.out
    assert "publishable=false" in run_output.out
    assert "stdout_bytes=9" in verify_output.out
    assert verify_output.err == ""


def test_should_require_subcommand_when_cli_has_no_route() -> None:
    # Given: an otherwise valid empty CLI argv.
    # When: argparse cannot select a handler.
    with pytest.raises(SystemExit) as caught:
        cli_module.main([])
    # Then: tool-local usage retains argparse exit two.
    assert caught.value.code == _ARGPARSE_USAGE_EXIT


def test_should_report_rule_when_cli_case_is_unknown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a selftest case absent from every registered control and mutation map.
    # When: CLI main catches the stable smoke refusal.
    exit_code = cli_module.main(
        ["selftest", "--fixture-root", str(tmp_path), "--case", "unknown-case"]
    )
    captured = capsys.readouterr()
    # Then: execution fails with one exact diagnostic-fields rule.
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith(f"{RULE_DIAGNOSTIC_FIELDS}:")


@pytest.mark.parametrize(
    "case_name",
    ["positive", "missing-field", "child-nonzero"],
    ids=["positive-control", "clean-parse-negative", "clean-runtime-negative"],
)
def test_should_expose_unexpected_pass_when_direct_selftest_case_is_clean(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case_name: str,
) -> None:
    # Given: a case directory whose envelope bytes are the known-good control.
    fixture_root = tmp_path / "fixtures"
    case_root = fixture_root / case_name
    case_root.mkdir(parents=True)
    (case_root / "envelope.json").write_bytes((_FIXTURES / "positive/envelope.json").read_bytes())
    # When: the selected case executes in this process.
    exit_code = cli_module.main(
        ["selftest", "--fixture-root", str(fixture_root), "--case", case_name]
    )
    captured = capsys.readouterr()
    # Then: controls pass and cleaned negatives are explicitly exposed as unexpected passes.
    assert exit_code == 0
    expected_kind = "control" if case_name == "positive" else "mutation_case"
    expected_suffix = "passed" if case_name == "positive" else "unexpected_pass"
    assert captured.out == f"{expected_kind}={case_name}:{expected_suffix}\n"
    assert captured.err == ""


def test_should_reject_mutated_diagnostic_when_direct_selftest_case_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: the registered diagnostic publishability mutation and positive physical fixture.
    # When: the selected diagnostic mutation executes in this process.
    exit_code = cli_module.main(
        ["selftest", "--fixture-root", str(_FIXTURES), "--case", "diagnostic-publishable"]
    )
    captured = capsys.readouterr()
    # Then: main reports the mutation's own nonzero rule identity.
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith(f"{RULE_DIAGNOSTIC_PUBLISHABLE}:")


def test_should_reject_mutation_setup_when_target_bytes_are_not_unique() -> None:
    # Given: a diagnostic mutation target absent from the positive run's bytes.
    mutation = (b"not-present", b"replacement", RULE_DIAGNOSTIC_FIELDS)
    # When: mutation setup attempts an exact one-occurrence replacement.
    with pytest.raises(SmokeFailure) as caught:
        cli_module._execute_diagnostic_mutation(
            _FIXTURES / "positive/envelope.json",
            mutation,
        )
    # Then: setup fails before a misleading verifier result can be reported.
    assert caught.value.rule_id == RULE_DIAGNOSTIC_FIELDS


@pytest.mark.parametrize(
    ("case_name", "expected_rule"),
    [("positive", RULE_FILE_SET), ("missing-field", RULE_FILE_SET)],
    ids=["exit-mismatch", "rule-mismatch"],
)
def test_should_reject_child_receipt_when_selftest_subprocess_contract_differs(
    case_name: str,
    expected_rule: str,
) -> None:
    # Given: a real selftest child paired with a deliberately wrong expected receipt.
    # When: the aggregate receipt checker compares exit and stderr identity.
    with pytest.raises(SmokeFailure) as caught:
        cli_module._expect_subprocess_case(_FIXTURES, case_name, expected_rule)
    # Then: the caller's exact expected rule is retained in the refusal.
    assert caught.value.rule_id == expected_rule


def test_should_execute_module_entry_when_runpy_invokes_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: module execution with no subcommand after the executable name.
    monkeypatch.setattr(sys, "argv", ["kamerton_smoke"])
    # When: Python evaluates the package module entry point.
    with pytest.raises(SystemExit) as caught:
        runpy.run_module("kamerton_smoke.__main__", run_name="__main__")
    # Then: the module delegates to main and preserves argparse usage exit two.
    assert caught.value.code == _ARGPARSE_USAGE_EXIT


def test_should_report_launch_error_when_executable_is_missing(tmp_path: Path) -> None:
    # Given: a literal executable name that cannot exist in the controlled PATH.
    # When: the direct-child runner attempts the real launch.
    result = run_direct_child(("kamerton-missing-executable",), tmp_path, 100, 16)
    # Then: launch failure is diagnostic state, not an unhandled OSError.
    assert result.process_id is None
    assert result.exit_code is None
    assert result.launch_error is not None
    assert result.output_complete
    assert result.stdout.total_byte_count == 0


def test_should_preserve_zero_bound_capture_when_append_has_no_capacity() -> None:
    # Given: an internal capture with zero retained capacity and nonempty observed bytes.
    capture = process_module._StreamCapture.create(0)
    # When: bytes are digested beyond the retained prefix.
    capture.append(b"observed")
    frozen = capture.freeze()
    # Then: the complete count/digest survives while no prefix is retained.
    assert frozen.retained == b""
    assert frozen.total_byte_count == _OBSERVED_BYTE_COUNT
    assert frozen.truncated


def test_should_bound_termination_when_process_disappears_or_ignores_kill() -> None:
    # Given: one vanished TERM target and one target that outlives the bounded KILL wait.
    vanished = Mock(spec=subprocess.Popen)
    vanished.terminate.side_effect = ProcessLookupError
    stubborn = Mock(spec=subprocess.Popen)
    stubborn.wait.side_effect = subprocess.TimeoutExpired("stubborn", 1.0)
    # When: both direct-child termination helpers execute their edge branches.
    terminate_stage = process_module._terminate_direct_child(
        cast(subprocess.Popen[bytes], vanished)
    )
    kill_stage = process_module._kill_and_wait(cast(subprocess.Popen[bytes], stubborn))
    # Then: neither OS race creates an unbounded wait or an invented success stage.
    assert terminate_stage is TerminationStage.TERMINATE
    assert kill_stage is TerminationStage.KILL
    stubborn.kill.assert_called_once_with()


def test_should_close_unregistered_stream_when_cleanup_replays_descriptor(
    tmp_path: Path,
) -> None:
    # Given: one open regular-file descriptor absent from the selector map.
    stream_path = tmp_path / "stream.bin"
    stream_path.write_bytes(b"")
    stream: BinaryIO = stream_path.open("rb")
    descriptor = stream.fileno()
    selector = selectors.DefaultSelector()
    streams: dict[int, tuple[BinaryIO, process_module._StreamCapture]] = {
        descriptor: (stream, process_module._StreamCapture.create(1))
    }
    # When: cleanup tolerates a descriptor already unregistered by the drain loop.
    process_module._close_streams(selector, streams)
    selector.close()
    # Then: the stream is closed and removed exactly once.
    assert stream.closed
    assert streams == {}


def test_should_ignore_absent_pipes_when_stream_registration_runs() -> None:
    # Given: a direct-child test double with neither stdout nor stderr pipe.
    child = Mock(spec=subprocess.Popen)
    child.stdout = None
    child.stderr = None
    selector = selectors.DefaultSelector()
    # When: pipe registration evaluates both absent streams.
    streams = process_module._register_streams(
        selector,
        cast(subprocess.Popen[bytes], child),
        process_module._StreamCapture.create(1),
        process_module._StreamCapture.create(1),
    )
    selector.close()
    # Then: no invalid descriptor is registered.
    assert streams == {}


def test_should_classify_drain_deadline_when_selector_still_has_output() -> None:
    # Given: a selector double with one retained output descriptor.
    selector = Mock(spec=selectors.BaseSelector)
    selector.get_map.return_value = {1: object()}
    # When: absent, future, and expired drain deadlines are evaluated.
    observed = (
        process_module._drain_expired(None, 10, cast(selectors.BaseSelector, selector)),
        process_module._drain_expired(11, 10, cast(selectors.BaseSelector, selector)),
        process_module._drain_expired(10, 10, cast(selectors.BaseSelector, selector)),
    )
    # Then: only an expired concrete deadline with pending output refuses completeness.
    assert observed == (False, False, True)
