"""Training step times for every route and point, named as the forward preview page names them."""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.comparison.identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS
from kamerton_benchmark.comparison.trained_weights import TRAINED_WEIGHTS_LABEL
from kamerton_benchmark.fair_comparison.markdown import render_training_fair_comparison_markdown
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.preview.preview_results import Cell
from kamerton_benchmark.preview.preview_routes import Network, Route
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA, FileStore
from kamerton_benchmark.training_timing import plan_prefix
from kamerton_benchmark.training_timing.training_report import (
    REPORT_SCHEMA_FILE,
    training_report,
)

from training_timing.training_plan_support import (
    OUTPUT,
    POINTS,
    REPOSITORY_ROOT,
    STATE,
    plan_options,
    prepared_index,
    route_points,
    scored_train_session_report,
    stopped_train_session_metadata,
    training_checkout,
)

_REGISTERED_ROUTES = 19
_ROUTE = "dotnet-educational"
_EXPECTED_TRAIN_LABEL = (
    "ordinary train session completed work, development diagnostic, not for publication"
)
_ESTIMATES: list[JsonValue] = ["1000", "1010", "1020", "1030", "1040", "1050", "1060", "1070"]


def _measured_report() -> JsonObject:
    """The fields of a scored ordinary_train_session_completed_work_v1 measurement report."""
    return scored_train_session_report(
        estimates=_ESTIMATES, frozen={"W": 4, "R_warm": 5, "N": 8, "L": 28}
    )


def _install_cells(monkeypatch: pytest.MonkeyPatch, shown: dict[str, Cell]) -> None:
    """Results by point id for the .NET educational route; no run for every other cell."""

    def cells(
        _store: FileStore,
        routes: list[Route],
        networks: list[Network],
        *,
        plan_hashes: Mapping[str, str] | None = None,
    ) -> dict[tuple[str, str], Cell]:
        assert plan_hashes is not None
        return {
            (route.plan_id, network.label): shown.get(
                network.label, Cell(None, None, "no run yet", None)
            )
            if route.plan_id == plan_prefix(_ROUTE)
            else Cell(None, None, "no run yet", None)
            for route in routes
            for network in networks
        }

    monkeypatch.setattr("kamerton_benchmark.training_timing.training_report.collect_cells", cells)


def _rows(root: Path) -> list[JsonObject]:
    with closing(FileStore(root / STATE)) as store:
        report = training_report(root, store, root / OUTPUT / "training-plans.json")
    return [require_object(row, "row") for row in require_array(report["rows"], "rows")]


def test_should_show_median_spread_and_warm_up_when_a_point_was_timed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: .NET educational plans, timed at the first point and not yet run at the second
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _ROUTE))
    _install_cells(monkeypatch, {POINTS[0]: Cell(_measured_report(), 1, None, None)})
    # When: the training report is written
    rows = [row for row in _rows(root) if row["route_id"] == _ROUTE]
    # Then: the timed point carries the report's median, spread, warm-up and counts unchanged
    timed, waiting = rows
    assert timed["status"] == "measured"
    times = require_object(timed["step_times"], "step times")
    assert (times["median_step_ns"], times["step_estimates_ns"]) == ("1035", _ESTIMATES)
    assert times["spread"] == {
        "minimum_ns": "1000",
        "maximum_ns": "1070",
        "range_over_median": "0.0676",
        "within_precision_rule": True,
    }
    assert times["warmup"] == {
        "round_work_count": 4,
        "round_count": 5,
        "stable": True,
        "stable_sessions": 8,
        "total_sessions": 8,
        "slowdown_flagged": False,
    }
    assert times["step_counts"] == {"W": 4, "R_warm": 5, "N": 8, "L": 28}
    assert require_object(timed["phase_times"], "phases")["status"] == "not_reported"
    assert (waiting["status"], waiting["reason"]) == ("no_result", "no run yet")


def test_should_label_every_timed_number_when_the_report_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one timed .NET educational point
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _ROUTE))
    _install_cells(monkeypatch, {POINTS[0]: Cell(_measured_report(), 1, None, None)})
    # When: the training report is written as canonical text
    with closing(FileStore(root / STATE)) as store:
        report = training_report(root, store, root / OUTPUT / "training-plans.json")
    text = canonical_json_bytes(report).decode("utf-8")
    rows = [require_object(row, "row") for row in require_array(report["rows"], "rows")]
    timed = next(row for row in rows if row["status"] == "measured")
    # Then: the report, the timed row and its step times all carry the label, which the
    # canonical record states before the first number
    assert report["label"] == timed["label"] == _EXPECTED_TRAIN_LABEL
    assert require_object(timed["step_times"], "step times")["label"] == _EXPECTED_TRAIN_LABEL
    assert text.index(_EXPECTED_TRAIN_LABEL) < text.index('"median_step_ns"')


def test_should_show_no_step_time_when_the_run_stopped_before_its_scored_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a run stopped at the plan's wall time during calibration, with no scored set
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _ROUTE))
    stopped: JsonObject = {
        **_measured_report(),
        "precision": None,
        "interval_estimates_ns_per_step": [],
        "train_session": stopped_train_session_metadata(),
    }
    _install_cells(monkeypatch, {POINTS[0]: Cell(stopped, 1, None, None)})
    # When: the training report is written
    row = next(row for row in _rows(root) if row["plan_id"] == f"{plan_prefix(_ROUTE)}-{POINTS[0]}")
    # Then: the point shows no time, says why, and keeps its record and label
    assert (row["status"], row["reason"]) == (
        "no_estimate",
        "the run gave no step time: unmeasurable_within_plan_limits",
    )
    assert require_object(row["step_times"], "step times")["median_step_ns"] is None
    assert row["label"] == _EXPECTED_TRAIN_LABEL


def test_should_mark_the_point_not_admitted_when_the_route_capabilities_refuse_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a run that stopped because the route declares no working-memory training
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _ROUTE))
    refused = Cell(None, None, "last run failed", None, error_code="BENCH_TRAIN_RESIDENCY")
    _install_cells(monkeypatch, {POINTS[1]: refused})
    # When: the training report is written
    rows = [row for row in _rows(root) if row["route_id"] == _ROUTE]
    # Then: that point is not admitted, with the capability refusal as its reason
    assert rows[1]["status"] == "not_admitted"
    assert str(rows[1]["reason"]).startswith("the route's declared capabilities refuse it")


def test_should_name_every_route_and_point_as_the_forward_page_does_when_rows_are_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: training plans for every route, none of them run yet
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root))
    _install_cells(monkeypatch, {})
    names = json.loads((root / "benchmarks/route-names.json").read_bytes())["routes"]
    # When: the training report is written
    rows = _rows(root)
    # Then: every route appears at every point, with its plain name, network and batch size
    assert len(rows) == _REGISTERED_ROUTES * len(POINTS)
    assert {(row["name"], row["device"]) for row in rows} == {
        (entry["name"], entry["device"]) for entry in names
    }
    assert {(row["network"], row["batch_size"]) for row in rows} == {("Network 1", 1)}
    assert {row["optimizer"] for row in rows} == {"adamw32", "hybrid_blockwise_adamw8bit"}
    assert {row["status"] for row in rows if row["route_id"] == "cpp-hip"} == {"no_result"}
    assert {row["status"] for row in rows if row["route_id"] == "python-jax-cpu"} == {
        "not_admitted"
    }


def test_should_write_the_report_once_when_the_command_runs_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: prepared .NET educational plans and a report path
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _ROUTE))
    _install_cells(monkeypatch, {})
    output = root / "build/training-report.json"
    arguments = ["training-report", "--repository-root", str(root)]
    arguments += ["--state-root", str(root / STATE), "--plans", str(root / OUTPUT)]
    arguments[-1] += "/training-plans.json"
    arguments += ["--output", str(output), "--json"]
    # When: the command runs twice
    first, second = cli.main(arguments), cli.main(arguments)
    # Then: the first run writes the rows with a valid envelope; the second never replaces them
    assert (first, second) == (0, 1)
    assert json.loads(output.read_bytes())["label"] == _EXPECTED_TRAIN_LABEL
    assert len(json.loads(output.read_bytes())["rows"]) == _REGISTERED_ROUTES * len(POINTS)


def test_should_not_borrow_a_result_when_another_preparation_has_the_same_plan_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two real preparations with the same plan ids but different wall-time limits;
    # only the first has a queued terminal result, with synthetic timing numbers.
    root = training_checkout(tmp_path, monkeypatch)
    options = plan_options(root, _ROUTE)
    first = prepared_index(root, options)
    second_options = replace(
        options, output_directory=OUTPUT.with_name("second"), scored_run_budget_seconds=420
    )
    second = prepared_index(root, second_options)
    references = [
        require_object(route_points(index)[_ROUTE][0]["plan"], "plan") for index in (first, second)
    ]
    plans = [load_plan(root, Path(str(reference["path"]))) for reference in references]
    assert plans[0].plan_id == plans[1].plan_id
    assert plans[0].source_sha256 != plans[1].source_sha256
    with closing(FileStore(root / STATE)) as store:
        added, _ = store.add_job(plans[0], expected_revision=0, client_request_id="first-add")
        job_id = str(added["job_id"])
        attempt = store.begin_attempt(
            job_id, expected_revision=1, client_request_id="first-run", retry_abandoned=False
        )
        store.write_attempt(
            attempt,
            {
                "schema": ATTEMPT_SCHEMA,
                "attempt_id": attempt,
                "job_id": job_id,
                "status": "succeeded",
            },
        )
        bundle = store.create_directory(Path("results") / job_id / plans[0].plan_id / "result-test")
        store.create_once_json(
            bundle / "report.json",
            {**_measured_report(), "job_id": job_id, "plan_id": plans[0].plan_id},
        )
        # When: both indexes are reported through the real queue/result join.
        reports = [
            training_report(root, store, root / output / "training-plans.json")
            for output in (options.output_directory, second_options.output_directory)
        ]
    # Then: the first keeps its result, and the second never claims the first's timing.
    rows = [
        next(
            require_object(value, "row")
            for value in require_array(report["rows"], "rows")
            if require_object(value, "row")["plan_id"] == plans[0].plan_id
        )
        for report in reports
    ]
    assert rows[0]["status"] == "measured"
    assert (rows[1]["status"], rows[1]["reason"]) == ("no_result", "no run yet")
    assert "step_times" not in rows[1]


def _copy_comparison_anchors(root: Path) -> None:
    shutil.copy2(
        REPOSITORY_ROOT / "benchmarks/comparison-anchors.json",
        root / "benchmarks/comparison-anchors.json",
    )
    anchor_plans = root / "benchmarks/plans/comparison-anchors"
    anchor_plans.mkdir(parents=True, exist_ok=True)
    for source in (REPOSITORY_ROOT / "benchmarks/plans/comparison-anchors").glob("*.json"):
        shutil.copy2(source, anchor_plans / source.name)


def _comparison_scored_report(root: Path, route_id: str) -> JsonObject:
    template = json.loads(
        (root / f"benchmarks/plans/comparison-anchors/{route_id}.json").read_bytes()
    )
    return {
        **_measured_report(),
        "requested_execution": template["requested_execution"],
        "route_identity": {
            "engine_id": PYTORCH_ENGINE_ID,
            "backend_id": "pytorch",
            "result_class": UNRANKED_STATUS,
            "build_configuration": {
                "runtime_identity": {
                    "runtime": "python",
                    "runtime_version": "3.14.10",
                    "packages": {"torch": "2.14.0+rocm10.1.0"},
                }
            },
        },
        "training_proof_scope": TRAINED_WEIGHTS_LABEL,
    }


def _install_comparison_stubs(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    route_id: str,
    cells_by_key: dict[tuple[str, str], Cell],
) -> list[Route]:
    _copy_comparison_anchors(root)
    stub_binding: JsonObject = {
        "argv": ["/bin/true"],
        "environment": {},
        "runtime_inputs": [],
        "build_outputs": [],
        "producer_identity_sha256": "0" * 64,
        "qualification": None,
        "gpu_device_path": (
            "/sys/class/drm/card1/device" if route_id == "pytorch_rocm_bf16" else None
        ),
    }
    monkeypatch.setattr(
        "kamerton_benchmark.training_timing.plan_writer.build_route_binding",
        lambda *_arguments, **_kwargs: stub_binding,
    )
    monkeypatch.setattr(
        "kamerton_benchmark.training_timing.plan_writer.preflight_measurement",
        lambda *_arguments, **_kwargs: [],
    )
    captured_routes: list[Route] = []

    def collect(
        _store: FileStore,
        routes: list[Route],
        networks: list[Network],
        *,
        plan_hashes: Mapping[str, str] | None = None,
    ) -> dict[tuple[str, str], Cell]:
        assert plan_hashes is not None
        captured_routes[:] = routes
        return {
            (route.plan_id, network.label): cells_by_key.get(
                (route.plan_id, network.label), Cell(None, None, "no run yet", None)
            )
            for route in routes
            for network in networks
        }

    monkeypatch.setattr("kamerton_benchmark.training_timing.training_report.collect_cells", collect)
    return captured_routes


@pytest.mark.parametrize(
    ("route_id", "device"),
    [("pytorch_cpu_bf16", "CPU"), ("pytorch_rocm_bf16", "GPU")],
    ids=("cpu", "rocm"),
)
def test_should_report_unranked_comparison_rows_with_weights_scope_when_planned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_id: str, device: str
) -> None:
    # Given: a prepared index naming one unranked PyTorch training route and a scored report.
    root = training_checkout(tmp_path, monkeypatch)
    _copy_comparison_anchors(root)
    report = _comparison_scored_report(root, route_id)
    captured_routes = _install_comparison_stubs(
        monkeypatch,
        root,
        route_id,
        {(plan_prefix(route_id), POINTS[0]): Cell(report, 1, None, None)},
    )
    prepared_index(root, plan_options(root, route_id))
    # When: generating the training report and fair-comparison Markdown.
    with closing(FileStore(root / STATE)) as store:
        document = training_report(root, store, root / OUTPUT / "training-plans.json")
    markdown = render_training_fair_comparison_markdown(document)
    # Then: ranked rows exclude PyTorch, the anchor Route carries real Python identity, and
    # comparison_rows carry the unranked weights label.
    anchor_route = next(
        route for route in captured_routes if route.plan_id == plan_prefix(route_id)
    )
    python_rank = next(
        route.family_rank
        for route in captured_routes
        if route.family == "Python" and route.engine_id != PYTORCH_ENGINE_ID
    )
    assert (
        anchor_route.family,
        anchor_route.engine_id,
        anchor_route.device,
        anchor_route.compute_dtype,
        anchor_route.family_rank,
    ) == ("Python", PYTORCH_ENGINE_ID, device, "bf16", python_rank)
    ranked_rows = [require_object(item, "row") for item in require_array(document["rows"], "rows")]
    comparison_rows = [
        require_object(item, "comparison row")
        for item in require_array(document["comparison_rows"], "comparison_rows")
    ]
    assert len(ranked_rows) == _REGISTERED_ROUTES * len(POINTS)
    assert all(row["route_id"] != route_id for row in ranked_rows)
    assert len(comparison_rows) == len(POINTS)
    measured, waiting = comparison_rows
    assert (measured["route_id"], measured["device"], measured["status"]) == (
        route_id,
        device,
        "measured",
    )
    assert measured["ranked"] is False
    assert measured["result_class"] == UNRANKED_STATUS
    assert measured["training_proof_scope"] == TRAINED_WEIGHTS_LABEL
    assert require_object(measured["fair_comparison"], "fair_comparison")["design_reasons"] is None
    assert require_object(measured["step_times"], "step_times")["median_step_ns"] == "1035"
    assert (waiting["status"], waiting["training_proof_scope"]) == (
        "no_result",
        TRAINED_WEIGHTS_LABEL,
    )
    ranked_table, comparison_table = markdown.split("## Comparison anchors (unranked)", maxsplit=1)
    assert "PyTorch" not in ranked_table
    assert f"| Julia Reactant (compiled) | GPU | {POINTS[0]} |" in ranked_table
    assert f"| Rust Burn (eager) | CPU | {POINTS[0]} |" in ranked_table
    assert f"| Rust Burn | GPU | {POINTS[0]} |" in ranked_table
    assert f"| PyTorch (eager) | {device} | {POINTS[0]} |" in comparison_table
    assert TRAINED_WEIGHTS_LABEL in comparison_table


def test_should_refuse_misplaced_or_unlabelled_comparison_reports_when_building_training_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared index with PyTorch CPU alongside the ranked roster.
    root = training_checkout(tmp_path, monkeypatch)
    _copy_comparison_anchors(root)
    valid_pytorch = _comparison_scored_report(root, "pytorch_cpu_bf16")
    _install_comparison_stubs(
        monkeypatch,
        root,
        "pytorch_cpu_bf16",
        {(plan_prefix("pytorch_cpu_bf16"), POINTS[0]): Cell(valid_pytorch, 1, None, None)},
    )
    prepared_index(root, plan_options(root, "pytorch_cpu_bf16"))
    plans_path = root / OUTPUT / "training-plans.json"
    with closing(FileStore(root / STATE)) as store:
        valid_document = training_report(root, store, plans_path)
    # When: filing an unranked report under a ranked route, altering proof scope, mismatching
    # execution identity, mutating schema fields, or adding an undeclared route.
    # Then: every misplacement or contract defect is refused with its dedicated error code.
    _install_comparison_stubs(
        monkeypatch,
        root,
        "pytorch_cpu_bf16",
        {(plan_prefix(_ROUTE), POINTS[0]): Cell(valid_pytorch, 1, None, None)},
    )
    with (
        closing(FileStore(root / STATE)) as store,
        pytest.raises(BenchmarkError, match="unranked comparison in ranked training") as err,
    ):
        training_report(root, store, plans_path)
    assert err.value.code == "BENCH_COMPARISON_ANCHOR"
    for broken_scope in (None, "complete optimizer state"):
        mutated = copy.deepcopy(valid_pytorch)
        if broken_scope is None:
            mutated.pop("training_proof_scope")
        else:
            mutated["training_proof_scope"] = broken_scope
        _install_comparison_stubs(
            monkeypatch,
            root,
            "pytorch_cpu_bf16",
            {(plan_prefix("pytorch_cpu_bf16"), POINTS[0]): Cell(mutated, 1, None, None)},
        )
        with (
            closing(FileStore(root / STATE)) as store,
            pytest.raises(BenchmarkError, match="weights-only scope label") as scope_err,
        ):
            training_report(root, store, plans_path)
        assert scope_err.value.code == "BENCH_TRAIN_STATE"
    wrong_exec = copy.deepcopy(valid_pytorch)
    require_object(wrong_exec["requested_execution"], "execution")["configuration_id"] = (
        "pytorch_rocm_bf16"
    )
    _install_comparison_stubs(
        monkeypatch,
        root,
        "pytorch_cpu_bf16",
        {(plan_prefix("pytorch_cpu_bf16"), POINTS[0]): Cell(wrong_exec, 1, None, None)},
    )
    with closing(FileStore(root / STATE)) as store, pytest.raises(BenchmarkError) as exec_err:
        training_report(root, store, plans_path)
    assert exec_err.value.code == "BENCH_COMPARISON_ANCHOR"
    mutations: tuple[tuple[str, str, JsonValue], ...] = (
        ("comparison_rows", "ranked", True),
        ("comparison_rows", "training_proof_scope", "complete optimizer state"),
        ("rows", "training_proof_scope", TRAINED_WEIGHTS_LABEL),
    )
    for section, field, value in mutations:
        broken_doc = copy.deepcopy(valid_document)
        require_object(require_array(broken_doc[section], section)[0], "row")[field] = value
        with pytest.raises(BenchmarkError) as schema_err:
            validate_public_document(REPOSITORY_ROOT, REPORT_SCHEMA_FILE, broken_doc)
        assert schema_err.value.code == "BENCH_PUBLIC_SCHEMA"
    unknown_index = json.loads(plans_path.read_bytes())
    unknown_index["routes"].append({**unknown_index["routes"][0], "route_id": "unknown-route"})
    unknown_path = root / OUTPUT / "unknown-plans.json"
    unknown_path.write_bytes(canonical_json_bytes(unknown_index))
    with (
        closing(FileStore(root / STATE)) as store,
        pytest.raises(BenchmarkError, match="not registered") as unknown_err,
    ):
        training_report(root, store, unknown_path)
    assert unknown_err.value.code == "BENCH_TRAINING_REPORT"
