"""Training plans for every registered route: admitted with a plan, or not with the reason."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import measurement.test_benchmark_measurement_execution as measurement_fixtures
import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.publication.cli import _verify
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.train_session.parameters import validate_train_session_parameters

from training_timing.training_plan_support import (
    OUTPUT,
    POINTS,
    REPOSITORY_ROOT,
    STATE,
    plan_options,
    prepared_index,
    route_points,
    training_checkout,
)

_REGISTERED_ROUTES = 19
_TRIAL_WALL_SECONDS = 420
_EXPECTED_ORDINARY_TRAIN_STEPS = 2045
_EXPECTED_BATCH1_CYCLE_LENGTH = 1536
_EXPECTED_TRAIN_LABEL = (
    "ordinary train session completed work, development diagnostic, not for publication"
)
_ADMITTED_ROUTES = ("dotnet-educational", "dotnet-optimized", "cpp-hip", "cpp-kokkos")
measured_bundle = measurement_fixtures.measured_bundle


def test_should_list_every_route_at_every_point_when_all_routes_are_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout whose .NET builds and C++ build-intent routes can be bound
    root = training_checkout(tmp_path, monkeypatch)
    # When: training plans are prepared for every registered route
    index = prepared_index(root, plan_options(root))
    points = route_points(index)
    # Then: all 19 routes appear at both points; bound .NET and C++ build-intent routes are admitted
    assert len(points) == _REGISTERED_ROUTES
    assert all([point["point_id"] for point in rows] == list(POINTS) for rows in points.values())
    admitted = {
        route for route, rows in points.items() if any(row["status"] == "admitted" for row in rows)
    }
    assert admitted == set(_ADMITTED_ROUTES)
    assert (index["admitted_count"], index["not_admitted_count"]) == (8, 30)
    assert all(
        row["status"] == "not_admitted" and row["plan"] is None and row["reason"]
        for route, rows in points.items()
        if route not in admitted
        for row in rows
    )
    assert str(points["python-jax-cpu"][0]["reason"]).startswith("BENCH_RUNTIME_IDENTITY")


def test_should_time_training_with_the_selected_session_method_when_a_plan_is_admitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared .NET educational plan at network 1, batch 1, with the 8-bit optimizer
    root = training_checkout(tmp_path, monkeypatch)
    index = prepared_index(root, plan_options(root, "dotnet-educational"))
    point = route_points(index)["dotnet-educational"][1]
    # When: the plan is read back as the run command reads it
    plan = load_plan(root, Path(str(require_object(point["plan"], "plan")["path"])))
    parameters = require_object(plan.measurement_parameters, "parameters")
    # Then: one timed train cell, the MEAS-001 ordinary_train_session_completed_work_v1 procedure
    assert (plan.plan_id, plan.report_kind) == (
        "dotnet-educational-training-network_1_batch1_hybrid_blockwise_adamw8bit",
        "benchmark",
    )
    assert [(cell.operation, cell.phase_id) for cell in plan.cells] == [
        ("train", "ordinary_train_session_completed_work_v1")
    ]
    assert parameters["measurement_basis"] == "ordinary_train_session_completed_work_v1"
    assert parameters["state_retention"] == "records_only_diagnostic_v1"
    assert parameters["train_cycle_length"] == _EXPECTED_BATCH1_CYCLE_LENGTH
    workload_ref = require_object(plan.cells[0].training_profile, "workload ref")
    workload_doc = json.loads((root / str(workload_ref["path"])).read_bytes())
    steps = workload_doc["steps"]
    assert len(steps) == _EXPECTED_ORDINARY_TRAIN_STEPS
    distinct_pairs = {(step["input"]["sha256"], step["target"]["sha256"]) for step in steps}
    assert len(distinct_pairs) == _EXPECTED_BATCH1_CYCLE_LENGTH
    assert all(
        steps[idx] == steps[idx % _EXPECTED_BATCH1_CYCLE_LENGTH] for idx in range(len(steps))
    )
    assert parameters["session_time_budget"] == {
        "warm_round_target_ns": 500_000_000,
        "warm_minimum_ns": 2_000_000_000,
        "warm_maximum_ns": 30_000_000_000,
        "min_warm_rounds": 6,
        "warm_time_cap_seconds": 600,
        "target_duration_ns": 10_000_000_000,
        "scored_run_budget_seconds": 900,
        "point_wall_time_limit_seconds": 5400,
        "load_compile_budget_seconds": 600,
        "step_safety_limit_seconds": 3600,
        "answer_wait_limit_seconds": 3600,
        "slowdown_ratio_max": "1.10",
        "train_input_byte_limit": 32 << 20,
        "train_input_file_limit": 3072,
        "evidence_byte_limit": 128 << 20,
        "evidence_file_limit": 4096,
        "change": None,
    }
    assert require_object(parameters["precision"], "precision")["positive_estimates_required"]


def test_should_list_the_other_routes_as_not_selected_when_one_route_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout with bindable .NET builds
    root = training_checkout(tmp_path, monkeypatch)
    # When: only the .NET educational route is prepared
    index = prepared_index(root, plan_options(root, "dotnet-educational"))
    points = route_points(index)
    # Then: it is admitted at both points and every other route is still listed, not selected
    assert [row["status"] for row in points.pop("dotnet-educational")] == ["admitted"] * 2
    assert len(points) == _REGISTERED_ROUTES - 1
    assert {row["status"] for rows in points.values() for row in rows} == {"not_selected"}


def test_should_keep_the_point_with_its_reason_when_its_plan_fails_the_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a preflight that refuses the 8-bit optimizer's plan
    root = training_checkout(tmp_path, monkeypatch)

    def refuse_hybrid(_root: Path, plan: object, *_arguments: object) -> list[object]:
        if "hybrid" in str(getattr(plan, "plan_id", "")):
            raise BenchmarkError("BENCH_ARTIFACT_BUDGET", "evidence exceeds the plan limit")
        return []

    monkeypatch.setattr(
        "kamerton_benchmark.training_timing.plan_writer.preflight_measurement", refuse_hybrid
    )
    # When: the .NET educational route is prepared
    rows = route_points(prepared_index(root, plan_options(root, "dotnet-educational")))
    # Then: the refused point stays in the table, not admitted, with the preflight's reason
    assert [(row["status"], row["reason"]) for row in rows["dotnet-educational"]] == [
        ("admitted", None),
        ("not_admitted", "BENCH_ARTIFACT_BUDGET: evidence exceeds the plan limit"),
    ]


def test_should_refuse_to_rewrite_when_the_output_folder_already_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: training plans already prepared into the output folder
    root = training_checkout(tmp_path, monkeypatch)
    first = prepared_index(root, plan_options(root, "dotnet-educational"))
    # When: plans are prepared into the same folder again
    with pytest.raises(BenchmarkError, match="never rewritten") as refusal:
        prepared_index(root, plan_options(root, "dotnet-educational"))
    # Then: the refusal leaves the first admission table as it was
    assert refusal.value.code == "BENCH_TRAINING_PLANS"
    assert json.loads((root / OUTPUT / "training-plans.json").read_bytes()) == first


def test_should_record_changed_checks_and_wall_time_when_the_command_prepares_the_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the command line with one changed fitness check and a trial wall time
    root = training_checkout(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_discovery.observe_sensor",
        lambda *_arguments, **_options: {"status": "observed", "value": "performance"},
    )
    arguments = ["prepare-training-plans", "--repository-root", str(root)]
    arguments += ["--state-root", str(root / STATE), "--output-directory", str(OUTPUT)]
    arguments += ["--lock", str(root / "machine.lock"), "--route", "dotnet-educational"]
    arguments += [
        "--fitness-check",
        "mains_required=off",
        "--scored-run-budget-seconds",
        "420",
        "--json",
    ]
    # When: the command runs
    status = cli.main(arguments)
    # Then: its envelope is valid; each plan records the default beside the change, and the
    # shorter wall time as a stated plan change
    assert status == 0
    index = json.loads((root / OUTPUT / "training-plans.json").read_bytes())
    reference = require_object(route_points(index)["dotnet-educational"][0]["plan"], "plan")
    plan = load_plan(root, Path(str(reference["path"])))
    fitness = require_object(require_object(plan.measurement_parameters, "")["fitness"], "")
    assert fitness["fitness_overrides"] == {"mains_required": {"default": True, "value": "off"}}
    budget = require_object(
        require_object(plan.measurement_parameters, "")["session_time_budget"], "budget"
    )
    assert budget["scored_run_budget_seconds"] == _TRIAL_WALL_SECONDS
    assert require_object(budget["change"], "change")["kind"] == "plan"


def test_should_validate_the_envelope_when_training_plans_are_reported() -> None:
    # Given: the command's data for one prepared table
    data: JsonObject = {
        "kind": "training_plans",
        "label": _EXPECTED_TRAIN_LABEL,
        "path": "build/benchmark/training-plans/trial/training-plans.json",
        "byte_count": 1,
        "sha256": "0" * 64,
        "admitted_count": 4,
        "not_admitted_count": 34,
    }
    envelope: JsonObject = {
        "command": "prepare-training-plans",
        "data": data,
        "errors": [],
        "schema": "kamerton.benchmark-command-envelope/v1",
        "status": "success",
    }
    extended: JsonObject = {**envelope, "data": {**data, "routes": []}}
    # When: the public envelope schema reads it and the same data with an unknown field
    validate_public_document(REPOSITORY_ROOT, "command-envelope.schema.json", envelope)
    with pytest.raises(BenchmarkError) as refusal:
        validate_public_document(REPOSITORY_ROOT, "command-envelope.schema.json", extended)
    # Then: the table's record is accepted and the unknown field is refused
    assert refusal.value.code


def test_should_refuse_a_trial_budget_when_it_exceeds_the_training_point_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a trial scored-run budget one second above the training point budget (900 s)
    root = training_checkout(tmp_path, monkeypatch)
    options = replace(plan_options(root, "dotnet-educational"), scored_run_budget_seconds=901)
    # When: the plans are prepared
    with pytest.raises(BenchmarkError, match="trial scored-run budget"):
        prepared_index(root, options)
    # Then: nothing is written, not even the output folder
    assert not (root / OUTPUT).exists()


def test_should_label_every_prepared_plan_when_the_preparation_command_writes_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: one bindable training route and the preparation command's output directory.
    root = training_checkout(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_discovery.observe_sensor",
        lambda *_arguments, **_options: {"status": "observed", "value": "performance"},
    )
    arguments = ["prepare-training-plans", "--repository-root", str(root)]
    arguments += ["--state-root", str(root / STATE), "--output-directory", str(OUTPUT)]
    arguments += ["--lock", str(root / "machine.lock"), "--route", "dotnet-educational", "--json"]
    # When: the actual command writes its index, runnable plans and response.
    status = cli.main(arguments)
    response = json.loads(capsys.readouterr().out)
    index = json.loads((root / OUTPUT / "training-plans.json").read_bytes())
    plans = list((root / OUTPUT / "plans").glob("*.json"))
    # Then: every output carries the same explicit restriction; loading retains it.
    assert status == 0 and plans
    assert response["data"]["label"] == index["label"] == _EXPECTED_TRAIN_LABEL
    assert all(json.loads(path.read_bytes())["label"] == _EXPECTED_TRAIN_LABEL for path in plans)
    assert all(load_plan(root, path).label == _EXPECTED_TRAIN_LABEL for path in plans)


def test_should_refuse_publication_when_a_prepared_training_plan_claims_eligibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a genuine prepared plan, labelled as a development diagnostic and nonpublishable.
    root = training_checkout(tmp_path, monkeypatch)
    index = prepared_index(root, plan_options(root, "dotnet-educational"))
    reference = require_object(route_points(index)["dotnet-educational"][0]["plan"], "plan")
    path = root / str(reference["path"])
    document = json.loads(path.read_bytes())
    assert load_plan(root, path).label == _EXPECTED_TRAIN_LABEL
    document["publication_eligible"] = True
    path.write_bytes(canonical_json_bytes(document))
    # When: the plan reader sees the forged publication claim.
    with pytest.raises(BenchmarkError) as refusal:
        load_plan(root, path)
    # Then: descriptive metadata does not loosen the publication prohibition.
    assert refusal.value.code == "BENCH_PLAN_PUBLICATION"


def test_should_refuse_publication_when_the_training_result_has_complete_fake_engine_evidence(
    measured_bundle: Path,
) -> None:
    # Given: a real retained bundle from the existing fake-engine training fixture,
    # not numerical or hardware qualification and not a production timing run.
    root = next(parent for parent in measured_bundle.parents if (parent / "spec").is_dir())
    report = json.loads((measured_bundle / "report.json").read_bytes())
    assert report["training_numerics_label"] == "training numerics not verified"
    assert report["qualification"] == "unqualified"
    arguments = Namespace(
        bundle=measured_bundle,
        assessment=None,
        require_publishable=True,
        hardware_limits=None,
        hardware_device=None,
    )
    store = FileStore(root / "build/benchmark")
    try:
        # When: the publication command's real handler replays and assesses that bundle.
        with pytest.raises(BenchmarkError) as refusal:
            _verify(arguments, root, store)
    finally:
        store.close()
    # Then: complete fake evidence never grants publication eligibility.
    assert refusal.value.code == "BENCH_PUBLICATION_INELIGIBLE"


def test_should_accept_short_trial_scored_run_budget_when_preparing_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a trial training plan request with scored_run_budget_seconds=120
    root = training_checkout(tmp_path, monkeypatch)
    short_budget = 120
    options = replace(
        plan_options(root, "dotnet-educational"), scored_run_budget_seconds=short_budget
    )

    # When: preparing the training plans and loading the resulting plan back through admission
    index = prepared_index(root, options)
    point = route_points(index)["dotnet-educational"][0]
    plan = load_plan(root, Path(str(require_object(point["plan"], "plan")["path"])))
    parameters = require_object(plan.measurement_parameters, "parameters")
    validate_train_session_parameters(parameters)
    budget = require_object(parameters["session_time_budget"], "budget")

    # Then: scored_run_budget_seconds records 120 as a plan change and admission succeeds
    assert budget["scored_run_budget_seconds"] == short_budget
    assert require_object(budget["change"], "change")["kind"] == "plan"


def test_should_admit_plans_using_verified_checkout_commit_when_public_commit_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout whose real source_identity returns source_commit=None (local non-release)
    # and observe_source_checkout authenticates the HEAD commit matching the bound source_tree
    root = training_checkout(tmp_path, monkeypatch)
    bound_tree = "a" * 40
    checkout_commit = "b" * 40
    monkeypatch.setattr(
        "kamerton_benchmark.training_timing.plan_writer.source_identity",
        lambda _root, **_kwargs: {"source_commit": None, "source_tree": bound_tree},
    )
    monkeypatch.setattr(
        "kamerton_benchmark.machine.machine_identity.observe_source_checkout",
        lambda _root, _engine_id: {
            "status": "observed",
            "commit": checkout_commit,
            "consumed_tree": bound_tree,
            "reason": None,
        },
    )

    # When: training plans are prepared for a bound route
    index = prepared_index(root, plan_options(root, "dotnet-educational"))
    point = route_points(index)["dotnet-educational"][0]
    condition = require_object(point["forward_pass_condition"], "forward_pass_condition")

    # Then: the points are admitted and bind expected_source_commit to the verified checkout commit
    assert point["status"] == "admitted"
    assert condition["expected_source_commit"] == checkout_commit


@pytest.mark.parametrize(
    "checkout_record",
    [
        pytest.param(
            {"status": "observed", "commit": "b" * 40, "consumed_tree": "c" * 40, "reason": None},
            id="mismatched-tree",
        ),
        pytest.param(
            {"status": "unavailable", "commit": None, "consumed_tree": None, "reason": "no git"},
            id="unavailable-checkout",
        ),
    ],
)
def test_should_refuse_training_plan_when_checkout_does_not_match_bound_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkout_record: JsonObject
) -> None:
    # Given: source_identity returns source_commit=None and checkout observation fails or drifts
    root = training_checkout(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "kamerton_benchmark.training_timing.plan_writer.source_identity",
        lambda _root, **_kwargs: {"source_commit": None, "source_tree": "a" * 40},
    )
    monkeypatch.setattr(
        "kamerton_benchmark.machine.machine_identity.observe_source_checkout",
        lambda _root, _engine_id: checkout_record,
    )

    # When: training plans are prepared for the route
    index = prepared_index(root, plan_options(root, "dotnet-educational"))
    points = route_points(index)["dotnet-educational"]

    # Then: every point is refused fail-closed with BENCH_ENGINE_SOURCE
    assert all(
        point["status"] == "not_admitted" and point["error_code"] == "BENCH_ENGINE_SOURCE"
        for point in points
    )


def test_should_refuse_default_training_checkout_when_observed_consumed_tree_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the default training_checkout stub (no source_identity override) whose observed
    # checkout reports a consumed_tree different from the bound stub source_tree
    root = training_checkout(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "kamerton_benchmark.machine.machine_identity.observe_source_checkout",
        lambda _root, _engine_id: {
            "schema": "kamerton.source-checkout/v1",
            "status": "observed",
            "commit": "0" * 40,
            "consumed_tree": "2" * 40,
            "reason": None,
        },
    )

    # When: training plans are prepared for a bound route
    index = prepared_index(root, plan_options(root, "dotnet-educational"))
    points = route_points(index)["dotnet-educational"]

    # Then: verified_checkout_source_commit runs its None-commit branch and refuses every point
    assert [(point["point_id"], point["status"], point["error_code"]) for point in points] == [
        (point_id, "not_admitted", "BENCH_ENGINE_SOURCE") for point_id in POINTS
    ]
