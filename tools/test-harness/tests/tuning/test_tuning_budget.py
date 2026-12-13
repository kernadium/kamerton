"""Replay-authenticated synthetic cost controls; no fresh native or physical timing evidence."""

from __future__ import annotations

import copy
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository, measurement_parameters
from benchmark_support import _git_executable
from kamerton_benchmark.comparison import comparison_execution, comparison_replay
from kamerton_benchmark.comparison.comparison_inputs import ComparisonArm, ComparisonRequest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.tuning.tuning_budget import verify_wall_basis
from kamerton_benchmark.tuning.tuning_parameters import validate_tuning_declaration

from tuning.test_tuning_comparison_integration import _synthetic_job, tuning_configuration

_NS = 1_000_000_000
_MINIMUM_SESSION_INVOCATIONS = 34  # Two calibrations + minimum16pilot + floor16score.
_FAST_INVOCATION_SECONDS = 50


@contextmanager
def _capped_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, invocation_seconds: int = 130
) -> Iterator[tuple[FileStore, JsonObject]]:
    """Use real queue/current comparison replay, with synthetic engine records and wall costs."""
    fake = create_measurement_repository(
        tmp_path, parameters=measurement_parameters(tmp_path / "machine.lock")
    )
    config = tuning_configuration()
    config.update(
        wall_budget_seconds=1800,
        transport="ordinary_session",
        warmup={"batch_work_count": 1, "calibration_work_count": 3},
    )
    (fake.root / "build/tuning.json").write_bytes(canonical_json_bytes(config))
    arm = ComparisonArm(fake.root, fake.plan)
    request = ComparisonRequest(
        arm, arm, None, 0, "tuning-new", _git_executable(), Path("build/tuning.json")
    )
    now = 1
    calls: list[JsonObject] = []
    original_item = comparison_execution.run_comparison_item

    def clock() -> int:
        return now

    def item(
        store: FileStore, queue_item: comparison_execution.QueueRun, lock: JsonObject
    ) -> JsonObject:
        nonlocal now
        value = original_item(store, queue_item, lock)
        # Explicit synthetic wall costs, NOT observed engine duration/performance.
        value["started_ns"] = now
        now += invocation_seconds * _NS
        value["finished_ns"] = now
        return value

    monkeypatch.setattr(time, "perf_counter_ns", clock)
    monkeypatch.setattr(comparison_execution, "run_comparison_item", item)
    monkeypatch.setattr(comparison_execution, "run_job", partial(_synthetic_job, (calls, None)))
    # Only native bundle validation is isolated.
    # The cost boundary always uses actual comparison_report.
    monkeypatch.setattr(comparison_replay, "verify_result_bundle", lambda _bundle: {})
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        report = comparison_execution.run_comparison(store, request)
        if report["failure"] is not None:
            failure = require_object(report["failure"], "capped failure")
            assert failure["error_code"] in {"BENCH_TUNING_WALL", "BENCH_TUNING_BUDGET"}
        else:
            assert (
                require_object(report["result"], "complete result")["complete_frozen_score"] is True
            )
        directory = store.root / "comparisons/tuning-new"
        current = copy.deepcopy(load_json(directory / "declaration.json", "original declaration"))
        prior_config = require_object(current["tuning"], "tuning")
        prior_config["wall_budget_seconds"] = 10800
        # Never extrapolate from a partial block: name only completed full pilot blocks.
        completed = len(require_array(report["runs"], "runs"))
        calibrated = 2
        pilot_count = sum(row["stage"] == "pilot" for row in calls[:completed])
        selected = calibrated + (pilot_count // 4) * 4
        prior_config["wall_budget_basis"] = {
            "comparison": file_record(store.root, directory / "complete.json"),
            "run_ordinals": list(range(selected)),
            "projected_minimum_wall_ns": _MINIMUM_SESSION_INVOCATIONS * invocation_seconds * _NS,
        }
        yield store, current


def _replay(store: FileStore, directory: Path) -> JsonObject:
    return comparison_replay.comparison_report(store.root, directory)


def test_should_admit_measured_current_cost_when_capped_pilot_has_no_memory_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a bounded current-format comparison with both calibrations and completed pilot blocks.
    with _capped_comparison(tmp_path, monkeypatch) as (store, current):
        config = require_object(current["tuning"], "config")
        validate_tuning_declaration(config, 2045)
        reference = require_object(
            require_object(config["wall_budget_basis"], "basis")["comparison"], "comparison"
        )
        original = (store.root / str(reference["path"])).read_bytes()
        calls: list[Path] = []

        def replay(path: Path) -> JsonObject:
            calls.append(path)
            return _replay(store, path)

        # When: admission invokes the real CURRENT reader at this comparison boundary.
        admitted = require_object(
            verify_wall_basis(store.root, current, replay=replay), "cost admission"
        )
        # Then: no succeeded memory response, subtraction or detached caller receipt is invented.
        assert admitted["memory_run_wall_ns"] is None
        assert admitted["projected_minimum_wall_ns"] == _MINIMUM_SESSION_INVOCATIONS * 130 * _NS
        assert calls == [store.root / "comparisons/tuning-new"]
        assert (store.root / str(reference["path"])).read_bytes() == original


@pytest.mark.parametrize(
    "field",
    ["model", "batch", "precision", "operation", "phase_id", "profile_id", "build"],
    ids=[
        "model-only",
        "batch-only",
        "precision-only",
        "operation-only",
        "phase-only",
        "profile-only",
        "build-only",
    ],
)
def test_should_refuse_changed_build_or_work_when_prior_cost_is_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Given: unchanged work counts cannot stand in for the actual build/model/task identity.
    with _capped_comparison(tmp_path, monkeypatch) as (store, current):
        contract = require_object(current["contract"], "contract")
        if field == "build":
            require_object(require_object(current["arms"], "arms")["change"], "arm")[
                "engine_identity"
            ] = "d" * 64
        elif field in {"model", "batch"}:
            require_object(contract["training_profile"], "profile")["sha256"] = (
                "a" * 64 if field == "model" else "b" * 64
            )
        elif field == "precision":
            execution = require_object(contract["requested_execution"], "execution")
            execution["compute_dtype"] = "bf16" if execution["compute_dtype"] == "fp32" else "fp32"
        elif field == "operation":
            contract[field] = "forward"
        else:
            contract[field] = "different_" + str(contract[field])
        # When: only that one boundary dimension differs from the retained current comparison.
        # Then: the independently replayed cost is still inadmissible for this declaration.
        with pytest.raises(
            BenchmarkError,
            match=(
                r"prior (model/batch/data/options|workload/route/numerical law|"
                r"measured build) differs?"
            ),
        ):
            verify_wall_basis(store.root, current, replay=partial(_replay, store))


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "forged",
        "duplicate",
        "partial_block",
        "changed_bytes",
        "arithmetic",
        "over_own_cap",
    ],
    ids=[
        "missing-calibration",
        "missing-ordinal",
        "duplicate-ordinal",
        "partial-pilot-block",
        "tampered-completion",
        "wrong-arithmetic",
        "own-cap-too-small",
    ],
)
def test_should_refuse_incomplete_or_forged_cost_when_ordinal_evidence_is_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: an authentic current-format capped comparison, not arbitrary cost-summary JSON.
    with _capped_comparison(tmp_path, monkeypatch) as (store, current):
        config = require_object(current["tuning"], "config")
        basis = require_object(config["wall_budget_basis"], "basis")
        ordinals = require_array(basis["run_ordinals"], "ordinals")
        if fault == "missing":
            basis["run_ordinals"] = ordinals[1:]
        elif fault == "forged":
            basis["run_ordinals"] = [*ordinals, 4095]
        elif fault == "duplicate":
            basis["run_ordinals"] = [*ordinals, ordinals[-1]]
        elif fault == "partial_block":
            basis["run_ordinals"] = ordinals[:-1]
        elif fault == "changed_bytes":
            reference = require_object(basis["comparison"], "comparison")
            (store.root / str(reference["path"])).write_bytes(b"{}")
        elif fault == "arithmetic":
            basis["projected_minimum_wall_ns"] = int(str(basis["projected_minimum_wall_ns"])) + 1
        else:
            config["wall_budget_seconds"] = 2000
        # When: admission authenticates the full comparison and actual named invocation ordinals.
        # Then: neither missing proof nor a caller's arithmetic can raise its deadline.
        with pytest.raises(BenchmarkError):
            verify_wall_basis(store.root, current, replay=partial(_replay, store))


def test_should_refuse_extension_when_only_a_planning_memory_bound_crosses_1800(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: measured minimum1700s, with a200s memory PLANNING reserve; combined1900s.
    with _capped_comparison(tmp_path, monkeypatch, invocation_seconds=50) as (store, current):
        config = require_object(current["tuning"], "config")
        basis = require_object(config["wall_budget_basis"], "basis")
        measured = int(str(basis["projected_minimum_wall_ns"]))
        assert measured <= 1800 * _NS < measured + 4 * 50 * _NS
        # When: the larger cap is requested solely because adding an unmeasured bound exceeds1800.
        # Then: extension eligibility uses measured invocation costs alone.
        with pytest.raises(BenchmarkError, match="measured-only projection fits the default cap"):
            verify_wall_basis(store.root, current, replay=partial(_replay, store))


def test_should_use_floor_four_when_a_declarer_inflates_minimum_scored_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the same measured costs, but a requested minimum larger than the installation floor.
    with _capped_comparison(tmp_path, monkeypatch) as (store, current):
        config = require_object(current["tuning"], "config")
        config["minimum_scored_blocks"] = 32
        # When: the declaration retains its measured FLOOR-based projection.
        admitted = require_object(
            verify_wall_basis(store.root, current, replay=partial(_replay, store)), "admission"
        )
        # Then: a larger desired sample cannot itself create extension eligibility.
        assert admitted["projected_minimum_wall_ns"] == _MINIMUM_SESSION_INVOCATIONS * 130 * _NS
        basis = require_object(config["wall_budget_basis"], "basis")
        basis["projected_minimum_wall_ns"] = (2 + 16 + 32 * 4) * 130 * _NS
        with pytest.raises(BenchmarkError, match="measured projection differs"):
            verify_wall_basis(store.root, current, replay=partial(_replay, store))


@pytest.mark.parametrize("seconds", [1, 50], ids=["completed-arm-memory", "no-arm-memory"])
def test_should_admit_optional_basis_without_invented_memory_cost_when_default_cap_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int
) -> None:
    # Given: the same real reader over synthetic observations whose measured minimum fits1800.
    with _capped_comparison(tmp_path, monkeypatch, invocation_seconds=seconds) as (store, current):
        config = require_object(current["tuning"], "config")
        config["wall_budget_seconds"] = 1800
        # When: a default-cap caller optionally retains independently replayed cost evidence.
        admitted = require_object(
            verify_wall_basis(store.root, current, replay=partial(_replay, store)), "admission"
        )
        # Then: missing post-score memory stays None, selecting the labelled planning bound.
        assert admitted["memory_run_wall_ns"] == (
            None if seconds == _FAST_INVOCATION_SECONDS else seconds * _NS
        )


def test_should_keep_default_budget_when_no_historical_cost_or_reader_is_supplied(
    tmp_path: Path,
) -> None:
    # Given: the default declaration has no basis and needs no prior run.
    config = tuning_configuration()
    config["wall_budget_seconds"] = 1800
    declaration: JsonObject = {"tuning": config}

    def unexpected_replay(_directory: Path) -> JsonObject:
        pytest.fail("default no-basis admission must not invoke a historical reader")

    # When: the ordinary default-cap path is admitted.
    assert verify_wall_basis(tmp_path, declaration, replay=unexpected_replay) is None
    # Then: the current unreleased reader has no old four-summary compatibility shape.
    config["wall_budget_seconds"] = 1801
    with pytest.raises(BenchmarkError):
        validate_tuning_declaration(config, 2045)
