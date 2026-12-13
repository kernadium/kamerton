"""Shared gate execution, tracked owned-source census and scanner error controls."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality import duplication, gate_registry
from kamerton_quality.duplication_rules.duplication_parallel import (
    CPD_JVM_FLAGS,
    SCANNER_THREADS,
    ScanTarget,
)
from kamerton_quality.duplication_rules.duplication_reports import (
    EXCEPTIONS_PATH,
    DuplicationError,
    applicable_processing_errors,
)
from kamerton_quality.duplication_rules.duplication_tools import DuplicationTools
from kamerton_quality.duplication_rules.recorded_exceptions import read_recorded_rows
from kamerton_quality.gate_registry import QualityComponent

_NAMED_ERROR_PATH_COUNT = 9
_MIN_CONCURRENT_WORKERS = 2


@pytest.mark.parametrize("exit_code", (0, 5), ids=("pass", "scanner-error"))
def test_should_reference_one_result_when_components_share_duplication_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exit_code: int,
) -> None:
    # Given: Two components reference the same current-run global duplication scan.
    calls: list[tuple[str, ...]] = []

    def run(command: tuple[str, ...], **_kwargs: object) -> int:
        calls.append(command)
        return exit_code

    monkeypatch.setattr("kamerton_quality.gate_registry.run_forwarded", run)
    components = tuple(
        QualityComponent(
            name,
            "interpreted",
            tmp_path,
            {"duplication": (gate_registry.DUPLICATION_COMMAND,)},
            gate_registry.APPROVED_BUDGETS,
        )
        for name in ("first", "second")
    )
    # When: The existing registry executor consumes their gates.
    passed = gate_registry.run_registered_gates(tmp_path, components, comparison_ref="fixture-base")
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # Then: Exactly one real invocation is shared, and a failure remains a failure for both.
    assert calls == [(*gate_registry.DUPLICATION_COMMAND, "--comparison-ref", "fixture-base")]
    assert passed == (exit_code == 0)
    assert records[1]["disposition"] == "shared_current_run_result"
    assert records[1]["source_component_id"] == records[0]["component_id"]
    assert all(record["observed_exit"] == exit_code for record in records)


def test_should_reject_local_scope_when_registry_duplication_command_is_changed(
    tmp_path: Path,
) -> None:
    # Given: The existing quality registry with one component changed to a lane-only command.
    repository = Path(__file__).resolve().parents[4]
    document = json.loads((repository / "spec/quality-gates.json").read_bytes())
    document["components"][0]["gates"]["duplication"][0].extend(("--lane", "tools/quality"))
    path = tmp_path / "quality.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    # When: Ordinary registry parsing checks the global scan declaration.
    with pytest.raises(gate_registry.RegistryError, match="shared owned-source scan"):
        # Then: A per-component substitute cannot evade cross-area detection.
        gate_registry.load_quality_components(path, repository)


def _tracked_fixture(root: Path, paths: Sequence[str]) -> bytes:
    for relative in paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n", encoding="utf-8")
    return b"\0".join(relative.encode() for relative in paths) + b"\0"


def test_should_select_owned_source_when_vendor_evidence_and_untracked_data_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An exact tracked census plus an untracked diagnostic resembling source.
    paths = (
        "canonical-reference/value.py",
        "tools/value.py",
        "src/mojo/value.mojo",
        "vendor/value.py",
        "docs/evidence/value.py",
        "src/cpp/test/vendor/doctest/doctest.h",
        "src/cpp/shared/owned.hpp",
    )
    tracked = _tracked_fixture(tmp_path, paths)
    _tracked_fixture(tmp_path, ("src/untracked.py",))
    monkeypatch.setattr(duplication, "_git", lambda *_args: tracked)
    # When: The agreed maintained-source census is selected.
    census = duplication.discover_sources(tmp_path)
    # Then: Unregistered source stays in scope, but evidence/vendor/untracked files do not.
    assert census["python"] == paths[:2]
    assert census["mojo"] == (paths[2],)
    assert census["cpp"] == ("src/cpp/shared/owned.hpp",)


def test_should_reject_census_when_new_owned_source_root_is_uncovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Tracked maintained source outside the agreed checked-in root list.
    tracked = _tracked_fixture(tmp_path, ("new-component/value.py",))
    monkeypatch.setattr(duplication, "_git", lambda *_args: tracked)
    # When: Tracked input discovery applies the current source scope.
    with pytest.raises(DuplicationError, match="uncovered maintained"):
        # Then: A future root cannot disappear silently from the gate.
        duplication.discover_sources(tmp_path)


def test_should_reject_scanner_when_cpd_reports_recoverable_lexer_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: CPD's actual error taxonomy reports a recoverable lexer failure with exit five.
    monkeypatch.setattr(
        "kamerton_quality.duplication.subprocess.run",
        lambda *args, **_kwargs: subprocess.CompletedProcess(args, 5),
    )
    # When: The wrapper accepts only clean or ordinary clone-finding statuses.
    with pytest.raises(DuplicationError, match="exited 5"):
        # Then: Lexer failures cannot be relabeled as clean duplication scans.
        duplication._run(("pinned-cpd",), tmp_path, {0, 4})


def test_should_keep_exception_files_when_secondary_source_command_is_built(tmp_path: Path) -> None:
    # Given: Actual tracked C#/Rust inputs, including every named primary exception.
    root = Path(__file__).resolve().parents[4]
    census = duplication.discover_sources(root)
    tools = DuplicationTools(("official-cpd",), tmp_path / "jscpd")
    # When: The existing secondary command receives each complete source-format partition.
    commands = {
        language: duplication._jscpd_command(root, tmp_path, tools, language, census[language])
        for language in duplication.CPD_PROCESSING_ERRORS
    }
    # Then: Every approved unreadable path still goes to jscpd as original source exactly once.
    for language, paths in duplication.CPD_PROCESSING_ERRORS.items():
        assert paths <= set(census[language])
        assert all(commands[language].count(str(root / path)) == 1 for path in paths)
        assert commands[language][commands[language].index("--kind") + 1] == "exact"


def test_should_keep_no_input_status_when_a_language_has_no_selected_sources(
    tmp_path: Path,
) -> None:
    # Given: no selected inputs for one language, not an executed successful scan.
    tools = DuplicationTools(("must-not-run-cpd",), tmp_path / "must-not-run-jscpd")
    # When: the existing language collector handles that empty partition.
    entries, summary = duplication.scan_language(tmp_path, tmp_path, tools, "cpp", ())
    # Then: the absence stays explicit and neither missing tool is executed.
    assert entries == ()
    assert summary["selected_sources"] == 0
    assert summary["cpd"] == summary["jscpd"] == "no_inputs"


def test_should_point_to_copy_exceptions_record_when_a_contributor_needs_review() -> None:
    # Given: the same copy-exceptions locator printed with duplication findings.
    repository = Path(__file__).resolve().parents[4]
    path = repository / EXCEPTIONS_PATH
    # When: a contributor follows the exception/review route and the parser reads the file.
    document = path.read_text(encoding="utf-8")
    rows = read_recorded_rows(repository, duplication.LANGUAGE_EXTENSIONS)
    # Then: the exceptions record exists, has no CLI waiver, and parses cleanly with zero debt rows.
    assert path.is_file() and not path.is_symlink()
    assert "# Copy checker exceptions" in document
    assert "There is no CLI waiver." in document
    assert "no longer appears in the" in document
    assert rows and all(row["kind"] == "exception" for row in rows)


def test_should_select_only_applicable_errors_when_each_source_tree_has_its_own_bytes(
    tmp_path: Path,
) -> None:
    # Given: the same named path is raw-string source before and readable source now.
    relative = "src/dotnet/Kamerton.Educational.Tests/Runner/RunnerTests.cs"
    roots = (tmp_path / "before", tmp_path / "current")
    for root, content in zip(roots, ('value = """\nraw\n""";', "ordinary source"), strict=True):
        _tracked_fixture(root, (relative,))
        (root / relative).write_text(content, encoding="utf-8")
    known = duplication.CPD_PROCESSING_ERRORS["cs"]
    # When: each scan derives applicability independently, never from another tree or report.
    before = applicable_processing_errors(roots[0], "cs", {relative}, known)
    current = applicable_processing_errors(roots[1], "cs", {relative}, known)
    # Then: historical raw-string failure stays required; current successful parsing is required.
    assert before == {relative} and current == frozenset()
    assert sum(map(len, duplication.CPD_PROCESSING_ERRORS.values())) == _NAMED_ERROR_PATH_COUNT


def test_should_keep_fixed_error_universe_when_raw_syntax_appears_in_an_unlisted_file(
    tmp_path: Path,
) -> None:
    # Given: an unknown C# path with the same lexical form, plus the unchanged Rust exception.
    relative = "src/dotnet/Unlisted.cs"
    rust = next(iter(duplication.CPD_PROCESSING_ERRORS["rust"]))
    _tracked_fixture(tmp_path, (relative, rust))
    (tmp_path / relative).write_text('value = """\nraw\n""";', encoding="utf-8")
    # When: only the existing named universe is considered.
    selected = applicable_processing_errors(
        tmp_path, "cs", {relative}, duplication.CPD_PROCESSING_ERRORS["cs"]
    )
    # Then: delimiter presence is not new permission, while Rust's exact behavior is unchanged.
    assert selected == frozenset()
    assert applicable_processing_errors(
        tmp_path, "rust", {rust}, duplication.CPD_PROCESSING_ERRORS["rust"]
    ) == {rust}


def _synthetic_language_result(
    root: Path, output: Path, language: str, paths: tuple[str, ...]
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
    if not paths:
        return (), {
            "language": language,
            "selected_sources": 0,
            "production_clone_occurrences": 0,
            "test_clone_occurrences": 0,
            "import_block_occurrences": 0,
            "cpd": "no_inputs",
            "jscpd": "no_inputs",
        }
    entry = {
        "fingerprint": f"{output.name}-{language}-fp",
        "language": language,
        "occurrences": len(paths),
        "site_occurrences": {paths[0]: 1},
        "site_spans": [{"path": paths[0], "start": 1, "end": 5}],
    }
    summary: dict[str, Any] = {
        "language": language,
        "selected_sources": len(paths),
        "production_clone_occurrences": len(paths),
        "test_clone_occurrences": 0,
        "import_block_occurrences": 0,
        "root_name": root.name,
        "_detectors": {"cpd_groups": [], "jscpd_groups": [], "jscpd_production_entries": ()},
    }
    return (entry,), summary


def test_should_produce_identical_canonical_output_when_parallel_scan_finishes_out_of_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a multi-language census where earlier languages finish slower than later ones.
    census = {
        "python": ("tools/alpha.py", "tools/beta.py"),
        "cs": ("src/dotnet/Alpha.cs",),
        "rust": ("src/rust/lib.rs", "src/rust/mod.rs", "src/rust/extra.rs"),
        "cpp": (),
        "julia": ("src/julia/alpha.jl",),
    }
    delays = {"python": 0.06, "cs": 0.04, "rust": 0.08, "julia": 0.01}
    tools = DuplicationTools(("fake-cpd",), tmp_path / "fake-jscpd")
    lock = threading.Lock()
    active_count = 0
    peak_active = 0

    def fake_scan_language(
        root: Path,
        output: Path,
        selected_tools: DuplicationTools,
        language: str,
        paths: tuple[str, ...],
    ) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
        del selected_tools
        nonlocal active_count, peak_active
        if not paths:
            return _synthetic_language_result(root, output, language, paths)
        with lock:
            active_count += 1
            peak_active = max(peak_active, active_count)
        try:
            time.sleep(delays[language])
        finally:
            with lock:
                active_count -= 1
        return _synthetic_language_result(root, output, language, paths)

    monkeypatch.setattr(duplication, "scan_language", fake_scan_language)
    monkeypatch.setattr(duplication, "_git", lambda *_args: b"b" * 40 + b"\n")
    before_target = ScanTarget(tmp_path / "before-root", tmp_path / "before", census, "a" * 40)
    current_target = ScanTarget(tmp_path / "current-root", tmp_path / "current", census)

    # When: both single-tree scan and two-tree comparison run serially and in parallel.
    serial_single = duplication.scan_target(current_target, tools=tools, max_workers=1)
    peak_active = 0
    parallel_single = duplication.scan_target(current_target, tools=tools, max_workers=4)
    single_peak = peak_active
    serial_pair = duplication.scan_comparison(
        before_target, current_target, tools=tools, max_workers=1
    )
    peak_active = 0
    parallel_pair = duplication.scan_comparison(
        before_target, current_target, tools=tools, max_workers=4
    )
    pair_peak = peak_active

    # Then: parallel scans actually run concurrently yet produce canonical identical output order.
    assert single_peak >= _MIN_CONCURRENT_WORKERS and pair_peak >= _MIN_CONCURRENT_WORKERS
    assert json.dumps(parallel_single, sort_keys=True) == json.dumps(serial_single, sort_keys=True)
    assert [row["language"] for row in parallel_single["scans"]] == list(census)
    assert list(parallel_single["detectors"]) == list(census)
    assert json.dumps(parallel_pair, sort_keys=True) == json.dumps(serial_pair, sort_keys=True)
    assert [row["language"] for row in parallel_pair[0]["scans"]] == list(census)
    assert [row["language"] for row in parallel_pair[1]["scans"]] == list(census)


def test_should_propagate_failure_and_join_inflight_workers_when_parallel_scan_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one language fails while a sibling is running and further languages wait in the queue.
    census = {
        "rust": ("src/rust/slow.rs",),
        "python": ("tools/fail_a.py", "tools/fail_b.py"),
        "cs": ("src/dotnet/queued_a.cs",),
        "cpp": ("src/cpp/queued_b.cpp",),
    }
    tools = DuplicationTools(("fake-cpd",), tmp_path / "fake-jscpd")
    slow_started = threading.Event()
    slow_finished = threading.Event()
    started_languages: list[str] = []
    lock = threading.Lock()

    def failing_scan_language(
        root: Path,
        output: Path,
        selected_tools: DuplicationTools,
        language: str,
        paths: tuple[str, ...],
    ) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
        del root, output, selected_tools, paths
        with lock:
            started_languages.append(language)
        if language == "rust":
            slow_started.set()
            time.sleep(0.08)
            slow_finished.set()
            return (), {"language": language, "_detectors": {}}
        if language == "python":
            slow_started.wait(timeout=2.0)
            raise DuplicationError("TEST_ONLY parallel scanner failure")
        return (), {"language": language, "_detectors": {}}

    monkeypatch.setattr(duplication, "scan_language", failing_scan_language)

    # When: a bounded 2-worker parallel scan encounters the failure.
    with pytest.raises(DuplicationError, match="TEST_ONLY parallel scanner failure"):
        duplication.scan_target(ScanTarget(tmp_path, tmp_path, census), tools=tools, max_workers=2)

    # Then: the error propagates only after in-flight workers exit, and queued languages cancel.
    assert slow_finished.is_set()
    assert set(started_languages) == {"rust", "python"}


def test_should_bound_scanner_threads_when_java_cpd_and_jscpd_commands_are_built(
    tmp_path: Path,
) -> None:
    # Given: both the pinned Java CLI prefix and a synthetic single-token test stub.
    source = tmp_path / "tools/sample.py"
    source.parent.mkdir(parents=True)
    source.write_text("value = 1\n", encoding="utf-8")
    java_tools = DuplicationTools(
        ("/usr/bin/java", "-cp", "pmd.jar", "net.sourceforge.pmd.cli.PmdCli"),
        tmp_path / "jscpd",
    )
    stub_tools = DuplicationTools(("stub-cpd",), tmp_path / "jscpd")

    # When: the CPD and jscpd command builders construct their argument tuples.
    java_cpd = duplication._cpd_command(java_tools, "python", tmp_path / "list.txt", tmp_path / "r")
    stub_cpd = duplication._cpd_command(stub_tools, "python", tmp_path / "list.txt", tmp_path / "r")
    jscpd = duplication._jscpd_command(
        tmp_path, tmp_path, java_tools, "python", ("tools/sample.py",)
    )

    # Then: the Java CLI receives bounded JVM flags, stubs stay untouched, and jscpd bounds workers.
    assert java_cpd[: 1 + len(CPD_JVM_FLAGS) + 1] == ("/usr/bin/java", *CPD_JVM_FLAGS, "-cp")
    assert stub_cpd[:2] == ("stub-cpd", "cpd")
    worker_flag = jscpd.index("--workers")
    assert jscpd[worker_flag + 1] == str(SCANNER_THREADS)


@pytest.mark.parametrize(
    "invalid_workers",
    [
        pytest.param(0, id="zero"),
        pytest.param(-2, id="negative"),
        pytest.param(True, id="bool-true"),
        pytest.param(False, id="bool-false"),
    ],
)
def test_should_refuse_invalid_worker_count_when_parallel_duplication_is_configured(
    tmp_path: Path, invalid_workers: int
) -> None:
    # Given: a non-positive or boolean worker count.
    tools = DuplicationTools(("fake-cpd",), tmp_path / "fake-jscpd")
    # When: scan is called with the invalid worker count.
    with pytest.raises(ValueError, match="positive integer") as refusal:
        duplication.scan_target(
            ScanTarget(tmp_path, tmp_path, {"python": ("tools/a.py",)}),
            tools=tools,
            max_workers=invalid_workers,
        )
    # Then: invalid concurrency bounds fail closed before creating any worker pool.
    assert "positive integer" in str(refusal.value)
