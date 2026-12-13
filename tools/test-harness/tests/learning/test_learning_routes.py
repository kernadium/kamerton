"""Offline tests for 19-route learning plan construction and CLI envelopes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.learning.route_cells import (
    PlanPreparationOptions,
    _candidate_observation_paths,
    prepare_learning_plan,
)
from kamerton_benchmark.learning.route_discovery import (
    discover_registered_routes,
    resolve_gpu_device_path,
    select_learning_routes,
)
from meas_policy_test_support import load_synthetic_session_settings

from learning.learning_route_support import (
    copy_plan_metadata,
    install_built_route_stubs,
    install_cli_learning_stubs,
    prepared_stub_task,
    write_admitted_plan,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_REGISTERED_ROUTE_COUNT = 19
_EXPECTED_ADMITTED_COUNT = 4
_EXPECTED_NOT_ADMITTED_COUNT = 15


@pytest.mark.parametrize(
    "template",
    (
        "python-jax-cpu-forward-session.json",
        "comparison-anchors/pytorch_rocm_bf16.json",
    ),
    ids=("ranked-session", "unranked-comparison"),
)
def test_should_discover_saved_observations_when_a_plan_uses_its_registered_name(
    tmp_path: Path, template: str
) -> None:
    # Given: local and shared observations, plus an unrelated route in the same store.
    settings = load_synthetic_session_settings(Path("benchmarks/plans") / template)
    route_id = settings.plan_id.removesuffix("-forward-session")
    output = tmp_path / "prepared"
    shared = tmp_path / "build/benchmark/runtime-observations"
    local = output / "runtime-observations" / route_id / "runtime-identity.json"
    matching = shared / (settings.plan_id + "-receipt") / "runtime-identity.json"
    foreign = shared / "other-route-receipt" / "runtime-identity.json"
    for path in (local, matching, foreign):
        path.parent.mkdir(parents=True)
        path.touch()
    # When: training looks for candidate receipts without permission to launch a worker.
    found = _candidate_observation_paths(tmp_path, output, route_id, settings.plan_id, None)
    # Then: local evidence is tried first, followed only by the matching producer's file.
    assert found == [local.relative_to(tmp_path), matching.relative_to(tmp_path)]


def test_should_discover_all_nineteen_routes_when_reading_repository_plans() -> None:
    # Given: the repository's registered route names and forward-session plan templates.
    route_names = json.loads(
        (_REPO_ROOT / "benchmarks/route-names.json").read_text(encoding="utf-8")
    )
    # When: discovering routes and resolving route selectors.
    routes = discover_registered_routes(_REPO_ROOT)
    selected_dotnet = select_learning_routes(routes, "dotnet-optimized")
    selected_rust = select_learning_routes(routes, "rust_optimized:cpu_native")
    # Then: every registered route appears once and selectors disambiguate cleanly.
    assert len(routes) == _REGISTERED_ROUTE_COUNT
    expected_pairs = [(row["engine_id"], row["backend_id"]) for row in route_names["routes"]]
    assert [(route.engine_id, route.backend_id) for route in routes] == expected_pairs
    assert selected_dotnet[0].route_id == "dotnet-optimized"
    assert selected_rust[0].route_id == "rust-optimized-portable"
    with pytest.raises(BenchmarkError, match=r"ambiguous route.*julia-reactant-cpu.*julia-gpu"):
        select_learning_routes(routes, "julia:reactant_xla")
    assert select_learning_routes(routes, "julia-reactant-cpu")[0].device == "CPU"
    assert select_learning_routes(routes, "julia-gpu")[0].device == "GPU"
    with pytest.raises(BenchmarkError, match="ambiguous route"):
        select_learning_routes(routes, "python_jax")
    with pytest.raises(BenchmarkError, match="unknown route"):
        select_learning_routes(routes, "missing-route")


def test_should_resolve_single_gpu_card_when_drm_tree_is_inspected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a synthetic sysfs DRM tree with one GPU card and two connector entries.
    drm = tmp_path / "sys_drm"
    (drm / "card1/device").mkdir(parents=True)
    (drm / "card1-DP-1/device").mkdir(parents=True)
    gpu_execution: JsonObject = {"engine_id": "mojo", "backend_id": "gpu_max", "target_id": "gpu"}
    cpu_execution: JsonObject = {
        "engine_id": "mojo",
        "backend_id": "cpu_scalar",
        "target_id": "cpu",
    }
    # When: enforcing real /sys validation first, then checking card discovery and refusal rules.
    with pytest.raises(BenchmarkError, match="escapes sysfs"):
        resolve_gpu_device_path(
            gpu_execution, route=None, explicit_gpu_path=None, sysfs_drm_root=drm
        )
    with pytest.raises(BenchmarkError, match="CPU route must not bind a GPU device"):
        resolve_gpu_device_path(
            cpu_execution,
            route=None,
            explicit_gpu_path=Path("/sys/class/drm/card0/device"),
            sysfs_drm_root=drm,
        )
    monkeypatch.setattr(
        "kamerton_benchmark.learning.route_discovery.validate_gpu_path", lambda *_a, **_k: None
    )
    resolved_single = resolve_gpu_device_path(
        gpu_execution, route=None, explicit_gpu_path=None, sysfs_drm_root=drm
    )
    resolved_cpu = resolve_gpu_device_path(
        cpu_execution, route=None, explicit_gpu_path=None, sysfs_drm_root=drm
    )
    (drm / "card0/device").mkdir(parents=True)
    # Then: single card resolves automatically while multiple cards require an explicit override.
    assert resolved_single == str(drm / "card1/device")
    assert resolved_cpu is None
    with pytest.raises(BenchmarkError, match="ambiguous"):
        resolve_gpu_device_path(
            gpu_execution, route=None, explicit_gpu_path=None, sysfs_drm_root=drm
        )
    explicit = Path("/sys/class/drm/card0/device")
    assert resolve_gpu_device_path(
        gpu_execution, route=None, explicit_gpu_path=explicit, sysfs_drm_root=drm
    ) == str(explicit)


def test_should_admit_built_route_and_report_unreached_routes_when_preparing_all_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a contained repository with stubbed .NET outputs, C++ source metadata, and peers.
    copy_plan_metadata(tmp_path, _REPO_ROOT)
    prepared_task = prepared_stub_task(tmp_path)
    install_built_route_stubs(monkeypatch, tmp_path)
    # When: preparing learning plan cells across all 19 registered routes.
    drm = tmp_path / "sys_drm"
    (drm / "card1/device").mkdir(parents=True)
    prepared_plan = prepare_learning_plan(
        tmp_path,
        prepared_task,
        options=PlanPreparationOptions(
            route_selector=None,
            lock_path=tmp_path / "machine.lock",
            power_profile="performance",
            sysfs_drm_root=drm,
        ),
    )
    # Then: built .NET and C++ routes enter plan.json while unreached routes record exact reasons.
    assert prepared_plan.plan is not None
    status_by_route = {item.route_id: item for item in prepared_plan.statuses}
    assert len(status_by_route) == _REGISTERED_ROUTE_COUNT
    assert status_by_route["dotnet-optimized"].status == "admitted"
    assert status_by_route["cpp-hip"].status == "admitted"
    assert status_by_route["python-jax-cpu"].status == "not_admitted"
    assert "BENCH_RUNTIME_IDENTITY" in str(status_by_route["python-jax-cpu"].reason)
    status_document = json.loads(prepared_plan.route_status_path.read_text(encoding="utf-8"))
    assert status_document["admitted_count"] == _EXPECTED_ADMITTED_COUNT
    assert status_document["not_admitted_count"] == _EXPECTED_NOT_ADMITTED_COUNT


def test_should_admit_cpp_route_with_its_build_intent_when_train_plan_is_prepared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a C++ HIP route, whose native image is built at launch from its declared intent.
    copy_plan_metadata(tmp_path, _REPO_ROOT)
    prepared_task = prepared_stub_task(tmp_path)
    install_built_route_stubs(monkeypatch, tmp_path)
    drm = tmp_path / "sys_drm"
    (drm / "card1/device").mkdir(parents=True)
    # When: preparing a single-route learning plan for cpp-hip.
    prepared_plan = prepare_learning_plan(
        tmp_path,
        prepared_task,
        options=PlanPreparationOptions(
            route_selector="cpp-hip",
            lock_path=tmp_path / "machine.lock",
            power_profile="performance",
            sysfs_drm_root=drm,
        ),
    )
    # Then: the untimed train cell carries the build intent and the plan loads.
    assert prepared_plan.plan is not None
    assert [status.status for status in prepared_plan.statuses] == ["admitted"]
    (cell,) = prepared_plan.plan.cells
    assert (cell.engine_id, cell.operation) == ("cpp_hip", "train")
    assert "build_intent" in require_object(cell.route_binding, "route")


def test_should_emit_schema_valid_json_envelopes_when_calling_prepare_and_run_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a repository root with prepared learning plan and check result fixtures.
    copy_plan_metadata(tmp_path, _REPO_ROOT)
    prepared_task = prepared_stub_task(tmp_path)
    plan_path = write_admitted_plan(tmp_path, prepared_task)
    install_cli_learning_stubs(monkeypatch, tmp_path, prepared_task, plan_path)
    # When: invoking learning prepare and learning run on admitted and not-admitted routes.
    common = [
        "--repository-root",
        str(tmp_path),
        "--json",
        "--cache",
        str(tmp_path / "cache"),
        "--lock",
        str(tmp_path / "machine.lock"),
    ]
    prepare_code = cli.main(["learning", "prepare", "--all-routes", *common])
    prepare_envelope = json.loads(capsys.readouterr().out)
    run_admitted_code = cli.main(
        ["learning", "run", "--route", "dotnet-optimized", "--run-id", "run-01", *common]
    )
    run_admitted_envelope = json.loads(capsys.readouterr().out)
    run_refused_code = cli.main(
        ["learning", "run", "--route", "python-jax-cpu", "--run-id", "run-02", *common]
    )
    refused_envelope = json.loads(capsys.readouterr().out)
    # Then: prepare and run envelopes validate cleanly and not-admitted routes report errorEnvelope.
    assert prepare_code == 0, prepare_envelope
    assert prepare_envelope["command"] == "plan"
    validate_public_document(_REPO_ROOT, "command-envelope.schema.json", prepare_envelope)
    assert run_admitted_code == 0, run_admitted_envelope
    assert run_admitted_envelope["command"] == "learning.check"
    validate_public_document(_REPO_ROOT, "command-envelope.schema.json", run_admitted_envelope)
    assert run_refused_code == 1
    validate_public_document(_REPO_ROOT, "command-envelope.schema.json", refused_envelope)
    assert refused_envelope["errors"][0]["code"] == "BENCH_LEARNING_NOT_ADMITTED"
    assert "not admitted" in refused_envelope["errors"][0]["message"]
