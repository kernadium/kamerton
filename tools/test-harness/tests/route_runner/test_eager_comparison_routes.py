"""Discovery and refusal controls for ordinary measurements of the unranked eager anchor."""

import json
import shutil
from pathlib import Path

import pytest
from kamerton_benchmark.comparison.timing_routes import discover_timing_routes
from kamerton_benchmark.forward_session.settings import load_session_settings
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.learning.route_discovery import (
    discover_registered_routes,
    select_learning_routes,
)
from kamerton_benchmark.machine.measurement_fitness import physical_target
from kamerton_benchmark.route_runner.runner import select_routes
from meas_policy_test_support import (
    install_synthetic_meas_policy,
    load_synthetic_session_settings,
)

_ROOT = Path(__file__).resolve().parents[4]
_SETTINGS = Path("benchmarks/plans/comparison-anchors")
_CPU = "pytorch_cpu_bf16"
_ROCM = "pytorch_rocm_bf16"


def test_should_select_eager_cpu_and_gpu_only_when_named_for_timing(tmp_path: Path) -> None:
    # Given: the public learning and ranked timing rosters do not include the comparison.
    shutil.copytree(_ROOT / "benchmarks", tmp_path / "benchmarks")
    shutil.copytree(_ROOT / "spec", tmp_path / "spec")
    install_synthetic_meas_policy(tmp_path)
    ranked = discover_registered_routes(tmp_path)
    assert discover_timing_routes(tmp_path, ()) == ranked
    assert all(route.engine_id != "python_pytorch" for route in ranked)
    # When: select both ordinary timing routes, which deliberately share a backend identifier.
    chosen = select_routes(tmp_path, route_selectors=(_CPU, _ROCM))
    # Then: the physical CPU/GPU executions stay distinct, including each raw-result lookup key.
    assert [
        (row.descriptor.route_id, row.target, row.descriptor.requested_execution["device_id"])
        for row in chosen
    ] == [(_CPU, "cpu", "cpu"), (_ROCM, "gpu", "gpu0")]
    assert [
        row.descriptor.route_id
        for row in select_routes(tmp_path, device="gpu", route_selectors=(_CPU, _ROCM))
    ] == [_ROCM]
    for ambiguous in ("python_pytorch", "python_pytorch:pytorch"):
        with pytest.raises(BenchmarkError, match="ambiguous"):
            select_routes(tmp_path, route_selectors=(ambiguous,))
    with pytest.raises(BenchmarkError, match="unknown route"):
        select_learning_routes(ranked, _CPU)


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        pytest.param("configuration_id", _CPU, id="configuration-id"),
        pytest.param("device_id", "cpu", id="device-id"),
        pytest.param("target_id", "cpu", id="target-id"),
        pytest.param("compute_dtype", "fp32", id="compute-dtype"),
        pytest.param("accumulation_dtype", "bf16", id="accumulation-dtype"),
        pytest.param("storage_dtype", "fp32", id="storage-dtype"),
        pytest.param("master_dtype", "bf16", id="master-dtype"),
        pytest.param("provider_id", "substitute", id="provider-id"),
        pytest.param("backend_id", "other", id="backend-id"),
        pytest.param("materialization_permission", "allow", id="materialization-permission"),
    ],
)
def test_should_refuse_substituted_execution_when_anchor_settings_are_loaded(
    tmp_path: Path, field: str, wrong: str
) -> None:
    # Given: a real ROCm template with just one execution identity field replaced.
    path = _SETTINGS / f"{_ROCM}.json"
    settings = json.loads((_ROOT / path).read_bytes())
    settings["requested_execution"][field] = wrong
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text(json.dumps(settings), encoding="utf-8")
    # When: loading the substituted session settings.
    # Then: a matching plan name alone is not enough to run the substituted operation.
    with pytest.raises(BenchmarkError, match="outside the reviewed session routes"):
        load_session_settings(tmp_path, path)


def test_should_refuse_wrong_device_and_undeclared_configuration_when_resolving_anchor(
    tmp_path: Path,
) -> None:
    # Given: the source registry no longer declares the eager GPU configuration.
    shutil.copytree(_ROOT / "benchmarks", tmp_path / "benchmarks")
    roster = tmp_path / "benchmarks/comparison-anchors.json"
    document = json.loads(roster.read_bytes())
    configs = document["anchors"][0]["configurations"]
    configs[:] = [item for item in configs if item["configuration_id"] != _ROCM]
    roster.write_text(json.dumps(document), encoding="utf-8")
    # When: loading the removed anchor settings or classifying an unallocated GPU device.
    # Then: the on-disk plan cannot grant itself admission, or reclassify another GPU.
    with pytest.raises(BenchmarkError, match="declared eager anchor"):
        load_session_settings(tmp_path, _SETTINGS / f"{_ROCM}.json")
    real = load_synthetic_session_settings(_SETTINGS / f"{_ROCM}.json").execution
    with pytest.raises(BenchmarkError, match="ROCm target differs"):
        physical_target({**real, "device_id": "gpu1"})


def test_should_leave_named_ranked_route_available_when_unranked_roster_is_invalid(
    tmp_path: Path,
) -> None:
    # Given: a malformed optional comparison alongside the actual ranked templates.
    shutil.copytree(_ROOT / "benchmarks", tmp_path / "benchmarks")
    (tmp_path / "benchmarks/comparison-anchors.json").write_text("{}", encoding="utf-8")
    # When: discovering ranked timing routes vs selecting the unranked ROCm comparison.
    # Then: ranked selection does not consult it, but the anchor cannot bypass it.
    ranked = discover_timing_routes(tmp_path, ("dotnet-educational",))
    (route,) = select_learning_routes(ranked, "dotnet-educational")
    assert route.engine_id == "dotnet_educational"
    with pytest.raises(BenchmarkError, match="comparison anchors"):
        discover_timing_routes(tmp_path, (_ROCM,))
