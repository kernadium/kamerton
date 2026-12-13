"""Verify measured comparison identity from the same authorities on live and retained inputs."""

import json
import shutil
import sys
from pathlib import Path

import pytest
from kamerton_benchmark.comparison.comparison_statistics import compare_run_reports
from kamerton_benchmark.comparison.identity import PYTORCH_ENGINE_ID, UNRANKED_STATUS
from kamerton_benchmark.comparison.route_authority import measurement_engine_status
from kamerton_benchmark.forward_session.runtime_routes import runtime_route
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_fitness import physical_target
from kamerton_benchmark.measurement.capability_answers import _verify_device_key
from kamerton_benchmark.measurement.measurement_routes import (
    accepted_route_evidence_bound,
    runtime_input_references,
)
from kamerton_benchmark.preview.comparison_anchors import COMPARISON_ANCHORS_PATH
from kamerton_benchmark.preview.preview_page import render_preview_page
from kamerton_benchmark.preview.preview_results import Cell
from kamerton_benchmark.runtime.interpreted_runtime import capture_runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime_contract import (
    interpreted_route_contract,
    verify_interpreted_producer_contract,
)
from kamerton_benchmark.runtime.route_inputs import route_report_identity
from kamerton_benchmark.runtime.source_binding import SOURCE_FIELDS

_ROOT = Path(__file__).resolve().parents[4]
_LAYOUT = Path("spec/python-package-layout.json")


def test_should_refuse_comparison_producer_when_evaluated_on_ranked_interpreted_routes(
    tmp_path: Path,
) -> None:
    # Given: the exact ordinary capability identity of an unregistered comparison.
    wire: JsonObject = {
        "registered": False,
        "engine_id": None,
        "family_id": "python_pytorch",
        "projection_id": "python",
    }
    assert interpreted_route_contract(PYTORCH_ENGINE_ID).expected_implementation() == wire
    producer: JsonObject = {
        "implementation": wire,
        "source": {},
        "dependency_locks": {},
        "build_artifacts": {},
    }
    # When: checking producer identity for ranked capture and route verification.
    # Then: it cannot select itself or replace a registered producer.
    with pytest.raises(BenchmarkError, match="registered engine"):
        capture_runtime_identity(tmp_path, Path(sys.executable), producer, [])
    for ranked in ("python_jax", "python_iree", "python_triton"):
        with pytest.raises(BenchmarkError, match="implementation differs"):
            verify_interpreted_producer_contract(ranked, producer, [])
    producer["implementation"] = interpreted_route_contract(
        "python_triton"
    ).expected_implementation()
    with pytest.raises(BenchmarkError, match="implementation differs"):
        verify_interpreted_producer_contract(PYTORCH_ENGINE_ID, producer, [])


def _execution(device: str) -> JsonObject:
    plan = load_json(
        _ROOT / f"benchmarks/plans/comparison-anchors/pytorch_{device}_bf16.json",
        "comparison anchor plan",
    )
    return require_object(plan["requested_execution"], "requested_execution")


@pytest.mark.parametrize(
    ("target", "device", "scheme", "api"),
    [
        pytest.param(
            "cpu",
            "cpu",
            "torch_cpu_capability",
            "torch.backends.cpu.get_cpu_capability",
            id="cpu-capability",
        ),
        pytest.param(
            "rocm",
            "cuda:0",
            "torch_gcn_arch_name",
            "torch.cuda.get_device_properties.gcnArchName",
            id="rocm-gcn-arch",
        ),
    ],
)
def test_should_bind_an_anchor_when_raw_native_query_is_verified(
    target: str, device: str, scheme: str, api: str
) -> None:
    # Given: the ordinary route and its selected runtime's exact token (including case and spaces).
    execution = _execution(target)
    key = {
        field: execution[field] for field in ("engine_id", "backend_id", "provider_id", "device_id")
    }
    raw = "  Unnormalized  "
    target_identity: JsonObject = {"scheme": scheme, "value": raw}
    key["target_identity"] = target_identity
    observed: JsonObject = {
        "runtime_api": api,
        "runtime_device": device,
        "runtime_target_value": raw,
        "target_identity": target_identity,
    }
    evidence: JsonObject = {"device_key": key, "observations": observed}
    # When: the same scheme is consumed by the resource classifier and the retained evidence reader.
    route = runtime_route(_ROOT, execution)
    assert route["target_identity_scheme"] == scheme
    assert physical_target(execution, route) == ("cpu" if target == "cpu" else "gpu")
    assert _verify_device_key(key, evidence, execution) == key
    # Then: changing only the native value, device or API cannot be hidden behind a matching key.
    for field, wrong in (
        ("runtime_target_value", raw.strip()),
        ("runtime_device", "other"),
        ("runtime_api", "other"),
    ):
        with pytest.raises(BenchmarkError, match="native observation"):
            _verify_device_key(
                key, {**evidence, "observations": {**observed, field: wrong}}, execution
            )
    with pytest.raises(BenchmarkError, match="target scheme differs"):
        physical_target(execution, {**route, "target_identity_scheme": "jax_cpu_device_tuple"})


def test_should_reject_torch_cpu_scheme_when_claimed_by_ranked_route() -> None:
    # Given: a ranked CPU engine borrows the comparator's genuine scheme name.
    execution = {**_execution("cpu"), "engine_id": "python_jax"}
    # When: resolving the physical target for the ranked route.
    # Then: the name cannot grant the target to that engine.
    with pytest.raises(BenchmarkError, match="unranked PyTorch device"):
        physical_target(execution, {"target_identity_scheme": "torch_cpu_capability"})


@pytest.mark.parametrize("device", [pytest.param("cpu", id="cpu"), pytest.param("rocm", id="rocm")])
def test_should_reconstruct_comparison_when_reading_retained_package_and_roster(
    tmp_path: Path, device: str
) -> None:
    # Given: only the package layout and the separate comparison roster have been captured.
    for path in (_LAYOUT, COMPARISON_ANCHORS_PATH):
        (tmp_path / path).parent.mkdir()
        shutil.copyfile(_ROOT / path, tmp_path / path)
    execution = _execution(device)
    # When: the same lookup is performed on the live tree and on the captured files.
    route = runtime_route(tmp_path, execution)
    assert route == runtime_route(_ROOT, execution)
    assert route["ranked"] is False and route["device_id"] == execution["device_id"]
    refs = runtime_input_references(tmp_path, PYTORCH_ENGINE_ID, [])
    payload = (tmp_path / COMPARISON_ANCHORS_PATH).read_bytes()
    # Then: the replay is bound to the actual roster bytes, not just its filename.
    assert refs == [
        {
            "path": str(COMPARISON_ANCHORS_PATH),
            "byte_count": len(payload),
            "sha256": sha256_bytes(payload),
        }
    ]
    roster = json.loads(payload)
    roster["anchors"][0]["configurations"] = [
        row
        for row in roster["anchors"][0]["configurations"]
        if row["configuration_id"] != execution["configuration_id"]
    ]
    (tmp_path / COMPARISON_ANCHORS_PATH).write_text(json.dumps(roster))
    with pytest.raises(BenchmarkError, match="no matching eager comparison"):
        runtime_route(tmp_path, execution)
    with pytest.raises(BenchmarkError, match="differs or repeats"):
        runtime_input_references(tmp_path, PYTORCH_ENGINE_ID, refs)


def test_should_refuse_missing_comparison_package_when_layout_or_registry_is_invalid(
    tmp_path: Path,
) -> None:
    # Given: a layout missing the comparison package, or an engine registry that also claims it.
    layout = load_json(_ROOT / _LAYOUT, "layout")
    layout["comparison_anchors"] = []
    (tmp_path / _LAYOUT).parent.mkdir()
    (tmp_path / _LAYOUT).write_text(json.dumps(layout))
    # When: resolving the route and engine status against the malformed records.
    # Then: neither a known configuration name nor a ranked registry entry repairs admission.
    with pytest.raises(BenchmarkError, match="package is absent"):
        runtime_route(tmp_path, _execution("cpu"))
    assert measurement_engine_status([], PYTORCH_ENGINE_ID) == UNRANKED_STATUS
    with pytest.raises(BenchmarkError, match="appears in engine registry"):
        measurement_engine_status(
            [{"engine_id": PYTORCH_ENGINE_ID, "status": "implemented"}], PYTORCH_ENGINE_ID
        )


def test_should_keep_qualified_comparison_unranked_when_offered_to_rankings_and_scores() -> None:
    # Given: a comparison record, even if it has precise timings or is filed under a ranked plan.
    binding: JsonObject = dict.fromkeys(SOURCE_FIELDS)
    binding.update(
        engine_id=PYTORCH_ENGINE_ID,
        engine_status=UNRANKED_STATUS,
        build_configuration={},
        executable_sha256="a" * 64,
        qualification=None,
    )
    identity = route_report_identity(binding)
    assert identity["result_class"] == UNRANKED_STATUS
    report: JsonObject = {"qualification": "qualified", "route_identity": identity}
    # When: the ordinary ranking and comparison arithmetic are offered these rows.
    with pytest.raises(BenchmarkError, match="unranked comparison in ranked engine results"):
        render_preview_page([], [], {("ranked-plan", "network"): Cell(report, None, None, None)})
    score = compare_run_reports([report] * 4)
    # Then: there is no score; a separate claimed qualification cannot turn it into a ranked route.
    assert score["status"] == "unranked" and score["change_over_baseline"] is None
    with pytest.raises(BenchmarkError, match="cannot claim a ranked baseline"):
        accepted_route_evidence_bound(_ROOT, {**binding, "qualification": {}})
