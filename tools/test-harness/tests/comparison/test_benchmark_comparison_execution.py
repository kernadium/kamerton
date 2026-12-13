"""Synthetic queue/closure controls: no engine, real timing or qualification is produced."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository, measurement_parameters
from benchmark_support import _git_executable
from kamerton_benchmark.cli import COMMAND_SCHEMA, main
from kamerton_benchmark.comparison import comparison_execution, comparison_replay
from kamerton_benchmark.comparison.comparison_execution import run_comparison
from kamerton_benchmark.comparison.comparison_inputs import (
    MAX_BLOCK_BUDGET,
    ComparisonArm,
    ComparisonRequest,
)
from kamerton_benchmark.comparison.comparison_replay import comparison_report
from kamerton_benchmark.comparison.comparison_statistics import RUNS_PER_BLOCK
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime.runtime_identity import source_identity
from kamerton_benchmark.storage.queue_authority import machine_lock, observe_held_lock
from kamerton_benchmark.storage.store import FileStore

REPOSITORY = Path(__file__).resolve().parents[4]


@dataclass
class SyntheticComparison:
    store: FileStore
    request: ComparisonRequest
    observed_locks: list[JsonObject]
    qualified: bool = True
    fail_at: int | None = None
    unqualified_at: int | None = None
    change_center: str = "100"

    @property
    def directory(self) -> Path:
        return self.store.root / "comparisons" / self.request.client_request_id


@pytest.fixture
def synthetic_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[SyntheticComparison]:
    parameters = measurement_parameters(tmp_path / "common-machine.lock")
    arms = []
    for label in ("baseline", "change"):
        parent = tmp_path / label
        parent.mkdir()
        fake = create_measurement_repository(parent, parameters=parameters)
        arms.append(ComparisonArm(fake.root, fake.plan))
    store = FileStore(arms[1].root / "build/benchmark", actor="operator")
    fixture = SyntheticComparison(
        store,
        ComparisonRequest(arms[0], arms[1], 1, 0, "synthetic", git_executable=_git_executable()),
        [],
    )

    def run(
        root: Path,
        active_store: FileStore,
        job: JsonObject,
        _attempt_id: str,
        **options: JsonValue,
    ) -> JsonObject:
        assert set(options) == {"retry_abandoned", "acquired_lock"}
        assert options["retry_abandoned"] is False and active_store is store
        acquired_lock = require_object(options["acquired_lock"], "test lock")
        assert observe_held_lock(acquired_lock)["valid"] is True
        if len(fixture.observed_locks) == fixture.fail_at:
            raise BenchmarkError("BENCH_SYNTHETIC_FAILURE", "synthetic ordinary job failed")
        ordinal = len(fixture.observed_locks)
        fixture.observed_locks.append(dict(acquired_lock))
        plan = load_plan(root, Path(str(job["plan_path"])))
        bundle = store.create_work_directory(str(job["job_id"]), plan.cells[0].cell_id)
        raw: JsonObject = {
            "job_id": job["job_id"],
            "binding": source_identity(
                root,
                engine_id=plan.cells[0].engine_id,
                git_executable=fixture.request.git_executable,
            ),
            "measurement_lock": acquired_lock,
            "plan_sha256": plan.source_sha256,
        }
        report: JsonObject = {
            "qualification": "qualified"
            if fixture.qualified and ordinal != fixture.unqualified_at
            else "unqualified",
            "precision": {
                "median": fixture.change_center if root == fixture.request.change.root else "100",
                "range_over_median": "0",
                "all_estimates_positive": True,
            },
            "route_identity": {
                **source_identity(
                    root,
                    engine_id=plan.cells[0].engine_id,
                    git_executable=fixture.request.git_executable,
                ),
                "executable_sha256": sha256_bytes(str(root).encode()),
            },
        }
        store.create_once_bytes(bundle / "plan.json", (root / plan.source_path).read_bytes())
        store.create_once_json(bundle / "raw.json", raw)
        store.create_once_json(bundle / "report.json", report)
        return {
            "result_bundles": [bundle.relative_to(store.root).as_posix()],
            "skipped_cell_ids": [],
        }

    monkeypatch.setattr(comparison_execution, "run_job", run)
    # Only this explicitly synthetic fixture replaces ordinary bundle replay; production does not.
    monkeypatch.setattr(comparison_replay, "verify_result_bundle", lambda _bundle: {})
    try:
        yield fixture
    finally:
        store.close()


def test_should_keep_exact_abba_order_and_one_lock_when_running_fresh_ordinary_items(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: two synthetic builds of the identical measured task and a one-block budget.
    fixture = synthetic_comparison
    # When: the coordinator runs four ordinary fresh queue items under one shared lock.
    report = run_comparison(fixture.store, fixture.request)
    # Then: labels, identities, every observation and byte references remain replayable.
    assert [
        require_object(run, "run")["label"] for run in require_array(report["runs"], "runs")
    ] == ["baseline", "change", "change", "baseline"]
    assert len(fixture.store.jobs()) == len(fixture.observed_locks) == RUNS_PER_BLOCK
    assert all(lock == fixture.observed_locks[0] for lock in fixture.observed_locks)
    assert report == comparison_report(fixture.store.root, fixture.directory)
    validate_public_document(
        REPOSITORY,
        "command-envelope.schema.json",
        {
            "schema": COMMAND_SCHEMA,
            "command": "comparison.run",
            "status": "success",
            "errors": [],
            "data": report,
        },
    )


def test_should_include_all_twelve_runs_when_three_inconclusive_blocks_exhaust_budget(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: all synthetic medians are equal, so no block has a separated gain.
    fixture = synthetic_comparison
    request = replace(fixture.request, block_budget=3)
    # When: the predeclared maximum three blocks are consumed without an extra retry.
    report = run_comparison(fixture.store, request)
    # Then: every run and every block contributes, and the result remains inconclusive.
    result = require_object(report["result"], "result")
    assert result["status"] == "inconclusive" and result["block_ratios"] == ["1", "1", "1"]
    assert (
        len(require_array(report["runs"], "runs"))
        == len(fixture.store.jobs())
        == (MAX_BLOCK_BUDGET * RUNS_PER_BLOCK)
    )


def test_should_stop_without_ratio_when_one_run_fails_ordinary_qualification(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: ordinary qualification rejects the synthetic power/resource outcome.
    fixture = synthetic_comparison
    fixture.qualified = False
    # When: the completed block is unranked despite a larger predeclared budget.
    report = run_comparison(fixture.store, replace(fixture.request, block_budget=3))
    # Then: no extra block or fabricated gain follows that failure.
    result = require_object(report["result"], "result")
    assert result["status"] == "unranked" and result["gain"] is None
    assert len(fixture.store.jobs()) == RUNS_PER_BLOCK and report["publication_eligible"] is False


@pytest.mark.parametrize(
    "ordinal",
    [
        pytest.param(0, id="baseline-first"),
        pytest.param(1, id="change-first"),
        pytest.param(2, id="change-second"),
        pytest.param(3, id="baseline-last"),
    ],
)
def test_should_check_each_run_when_one_block_member_is_unqualified(
    synthetic_comparison: SyntheticComparison,
    ordinal: int,
) -> None:
    # Given: exactly one run fails ordinary qualification, including either interior change.
    fixture = synthetic_comparison
    fixture.unqualified_at = ordinal
    # When: the complete synthetic block considers every member's outcome.
    report = run_comparison(fixture.store, fixture.request)
    # Then: no qualified neighbor can mask its refusal.
    assert require_object(report["result"], "result")["status"] == "unranked"


def test_should_stop_repeating_when_first_complete_block_is_separated(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: the synthetic change is 20% faster with no empirical spread.
    fixture = synthetic_comparison
    fixture.change_center = "80"
    # When: a predeclared maximum of three blocks reaches separation at the first block.
    report = run_comparison(fixture.store, replace(fixture.request, block_budget=3))
    # Then: the coordinator stops, and the replay accepts that complete early terminal result.
    result = require_object(report["result"], "result")
    assert result["status"] == "separated" and result["gain"] == "0.2"
    assert len(fixture.store.jobs()) == RUNS_PER_BLOCK


def test_should_refuse_new_execution_when_previous_session_identifier_already_exists(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: one completed synthetic comparison with immutable declarations and ordinary jobs.
    fixture = synthetic_comparison
    run_comparison(fixture.store, fixture.request)
    # When: a caller attempts the same identifier again instead of declaring a new comparison.
    with pytest.raises(
        BenchmarkError, match=r"cannot create state file declaration\.json"
    ) as caught:
        run_comparison(fixture.store, replace(fixture.request, expected_revision=8))
    # Then: old timings are not reused, overwritten or rerun.
    assert caught.value.code == "BENCH_FILE_CREATE" and len(fixture.store.jobs()) == RUNS_PER_BLOCK


def test_should_refuse_dispatch_when_other_controller_holds_the_common_machine_lock(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: another owner holds the same selected machine lock.
    fixture = synthetic_comparison
    plan = load_plan(fixture.request.baseline.root, fixture.request.baseline.plan_path)
    selected = require_object(plan.measurement_parameters, "parameters")
    # When: the ABBA coordinator attempts an overlapping acquisition.
    with (
        machine_lock(Path(str(selected["lock_identity"]))),
        pytest.raises(BenchmarkError, match="shared execution resource is locked") as caught,
    ):
        run_comparison(fixture.store, fixture.request)
    # Then: no ordinary queue item or timing is dispatched.
    assert caught.value.code == "BENCH_MEASUREMENT_LOCK" and fixture.store.jobs() == ()


def test_should_refuse_report_when_a_retained_run_record_is_tampered(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: a completed session whose first labelled run's bytes no longer match its reference.
    fixture = synthetic_comparison
    run_comparison(fixture.store, fixture.request)
    path = fixture.directory / "run-00.json"
    run = load_json(path, "run")
    run["label"] = "change"
    path.write_bytes(canonical_json_bytes(run))
    # When: the compare command authenticates the retained file before reading the labels.
    with pytest.raises(BenchmarkError, match="artifact bytes differ") as caught:
        comparison_report(fixture.store.root, fixture.directory)
    # Then: the altered session is refused, not selectively re-ranked.
    assert caught.value.code == "BENCH_COMPARISON_ARTIFACT"


@pytest.mark.parametrize(
    "fault",
    [pytest.param("order", id="wrong-label"), pytest.param("partial", id="three-run-subset")],
)
def test_should_refuse_rewritten_closure_when_abba_member_is_changed_or_missing(
    synthetic_comparison: SyntheticComparison,
    fault: str,
) -> None:
    # Given: a whole completed synthetic session, not independent across-session reports.
    fixture = synthetic_comparison
    run_comparison(fixture.store, fixture.request)
    terminal_path = fixture.directory / "complete.json"
    terminal = load_json(terminal_path, "completion")
    references = require_array(terminal["runs"], "runs")
    if fault == "order":
        references[0], references[1] = references[1], references[0]
        code, message = "BENCH_COMPARISON_ORDER", "exact ABBA order"
    else:
        references.pop()
        code, message = "BENCH_COMPARISON_PARTIAL", "complete ABBA blocks"
    terminal_path.write_bytes(canonical_json_bytes(terminal))
    # When: replay recomputes the full predeclared sequence rather than trusting the summary.
    with pytest.raises(BenchmarkError, match=message) as caught:
        comparison_report(fixture.store.root, fixture.directory)
    # Then: neither reordering nor omission produces a ratio.
    assert caught.value.code == code


def test_should_refuse_incomplete_session_when_execution_fails_mid_block(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: a genuine fixture failure at the second ordinary queue item.
    fixture = synthetic_comparison
    fixture.fail_at = 1
    # When: the in-progress comparison is interrupted by the ordinary failure.
    with pytest.raises(BenchmarkError, match="synthetic ordinary job failed"):
        run_comparison(fixture.store, fixture.request)
    # Then: partial records remain, but no completion or rankable report is fabricated.
    assert (fixture.directory / "run-00.json").is_file()
    assert not (fixture.directory / "complete.json").exists()


def test_should_emit_specific_public_refusal_for_unknown_block_budget_flag_when_checked(
    synthetic_comparison: SyntheticComparison,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: the public tuning mode refuses an unrecognized block-budget argument.
    fixture = synthetic_comparison
    arguments = [
        "comparison",
        "run",
        "--repository-root",
        str(fixture.request.change.root),
        "--baseline-root",
        str(fixture.request.baseline.root),
        "--baseline-plan",
        str(fixture.request.baseline.plan_path),
        "--change-root",
        str(fixture.request.change.root),
        "--change-plan",
        str(fixture.request.change.plan_path),
        "--block-budget",
        "4",
        "--tuning-declaration",
        "build/parser-only-not-read.json",
        "--expected-revision",
        "0",
        "--client-request-id",
        "too-many",
        "--actor",
        "operator",
        "--json",
    ]
    # When: the existing public command envelope renders the parser refusal.
    assert main(arguments) == 1
    envelope = parse_json_bytes(capsys.readouterr().out.encode(), "command envelope")
    # Then: no queue work or generic unexplained assertion replaces the precise cause.
    error = require_object(require_array(envelope["errors"], "errors")[0], "error")
    assert error["code"] == "BENCH_ARGUMENTS"
    assert "unrecognized arguments: --block-budget 4" in str(error["message"])
    assert fixture.store.jobs() == ()
