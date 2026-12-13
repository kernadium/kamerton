"""Host fail-closed contract tests for python_iree capability observation and publication."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_python_shared.capability.answer import CapabilityValue
from runner.test_runner_cli import SOURCE_ROOT, _protocol_request

from kamerton_iree.engine.capability import capabilities
from kamerton_iree.engine.capability.capabilities import (
    CapabilityTargetNotObservedError,
    observe_runtime_capability_target,
)
from kamerton_iree.engine.capability.capability_observation import (
    RuntimeCapabilityObservation,
    require_observation_producer,
    runtime_capability_observation,
    runtime_selection_capability_observation,
)
from kamerton_iree.engine.capability.capability_public_evidence import (
    CapabilityEvidencePublication,
    encode_capability_evidence,
    evidence_reference,
    topology_fact_slots,
)
from kamerton_iree.engine.capability.capability_public_identity import (
    CapabilityEvidenceNotStartedError,
    CapabilityRouteIdentity,
    observation_document,
    physical_device_key,
)
from kamerton_iree.engine.capability.capability_public_validation import (
    validate_capability_publication,
)
from kamerton_iree.engine.capability.capability_publication import (
    CapabilityPublicationScope,
    CapturedCapabilityPublication,
    prepare_capability_publication,
)
from kamerton_iree.engine.capability.capability_registration import (
    ROUTE_PREDICATE_REGISTRATIONS,
)
from kamerton_iree.engine.capability.capability_source_registration import (
    installed_capability_route,
)
from kamerton_iree.engine.errors import EngineError, EngineErrorCode
from kamerton_iree.kernels.errors import (
    KernelError,
    KernelErrorCode,
    TargetIdentityNotObservedError,
)
from kamerton_iree.kernels.execution_target import LOCAL_TASK_TARGET
from kamerton_iree.kernels.runtime_identity import _IreeRuntimeIdentity, _IreeRuntimeSelection
from kamerton_iree.runner import ordinary_capabilities
from kamerton_iree.runner.ordinary_capabilities import execute_ordinary_capabilities

_PRODUCER_SHA = "a" * 64
_ROSTER_SHA = "b" * 64
_CPU_ROUTE_ID = "python_iree.llvm_cpu.iree_local_task"
_GPU_ROUTE_ID = "python_iree.rocm_hip.iree_hip"
_CAP_OUTPUT = {
    "name": "capability_evidence",
    "path": "outputs/capability-evidence.json",
    "contract_id": "kamerton:engine_protocol:1.0",
    "media_type": "application/json",
}


def _cpu_identity(**overrides: object) -> _IreeRuntimeIdentity:
    fields: dict[str, Any] = {
        "runtime_version": "3.11.0",
        "compiler_version": "3.11.0",
        "rocm_version": "none",
        "compiler_target_device": "local",
        "target_architecture": "host",
        "hal_driver": "local-task",
        "hal_device_id": "0",
        "hal_device_path": "local-task://0",
        "hal_device_name": "local-task-cpu",
        "hal_devices_enumerated": 1,
    }
    fields.update(overrides)
    return _IreeRuntimeIdentity(**fields)


def _cpu_selection(identity: _IreeRuntimeIdentity | None = None) -> _IreeRuntimeSelection:
    ident = _cpu_identity() if identity is None else identity
    record = {"device_id": 0, "name": ident.hal_device_name, "path": ident.hal_device_path}
    return _IreeRuntimeSelection(
        identity=ident,
        selected_record_bytes=rfc8785.dumps(cast(Any, record)),
    )


def _cpu_observation() -> RuntimeCapabilityObservation:
    return runtime_selection_capability_observation(
        _cpu_selection(),
        _PRODUCER_SHA,
        host_cpu_target={"triple": "x86_64-unknown-linux-gnu", "cpu": "znver5"},
    )


def _cpu_route() -> CapabilityRouteIdentity:
    return CapabilityRouteIdentity("python_iree", "llvm_cpu", "iree_local_task", "cpu")


def _cpu_publication() -> CapabilityEvidencePublication:
    return CapabilityEvidencePublication(
        "outputs/capability-evidence.json", ("python", "-m", "kamerton_iree.runner"), _PRODUCER_SHA
    )


def _resigned_observation(document: dict[str, Any]) -> RuntimeCapabilityObservation:
    cleaned = dict(document)
    cleaned.pop("assessment_identity", None)
    payload = encode_capability_evidence(cleaned)
    return RuntimeCapabilityObservation(payload, json.loads(payload)["assessment_identity"])


def test_should_refuse_malformed_observation_records_when_hal_inputs_are_invalid() -> None:
    # Given: valid local-task runtime records beside malformed producer, field, and query inputs.
    valid_selection = _cpu_selection()
    host_info = {"triple": "x86_64-unknown-linux-gnu", "cpu": "znver5"}
    # When: projecting valid observations with and without host_cpu_target, then malformed inputs.
    with_host = runtime_selection_capability_observation(valid_selection, _PRODUCER_SHA, host_info)
    without_host = runtime_selection_capability_observation(valid_selection, _PRODUCER_SHA)
    doc = json.loads(with_host.canonical_bytes)
    # Then: valid observations match canonical SHA-256 and every invalid input fails closed.
    assert with_host.sha256 == hashlib.sha256(with_host.canonical_bytes).hexdigest()
    assert doc["target_identity"]["scheme"] == "iree_local_task_device_tuple"
    assert doc["host_cpu_target"] == host_info
    assert "host_cpu_target" not in json.loads(without_host.canonical_bytes)
    assert len(doc["topology_non_exposure_results"]) == 9
    assert all(
        row
        == {
            "slot_state": "not_exposed",
            "reason_code": "iree_hal_device_enumeration_topology_not_exposed",
        }
        for row in doc["topology_non_exposure_results"].values()
    )
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        require_observation_producer("not-a-digest")
    with pytest.raises(ValueError, match="exact runtime identity record"):
        runtime_capability_observation(cast(Any, object()), _PRODUCER_SHA)
    with pytest.raises(ValueError, match="nonempty raw strings"):
        runtime_capability_observation(_cpu_identity(hal_device_name=""), _PRODUCER_SHA)
    with pytest.raises(ValueError, match="sole selected"):
        runtime_capability_observation(_cpu_identity(hal_driver="unknown_driver_a"), _PRODUCER_SHA)
    with pytest.raises(ValueError, match="sole selected"):
        runtime_capability_observation(_cpu_identity(hal_devices_enumerated=2), _PRODUCER_SHA)
    with pytest.raises(ValueError, match="exact runtime selection record"):
        runtime_selection_capability_observation(cast(Any, object()), _PRODUCER_SHA)
    bad_record = replace(valid_selection, selected_record_bytes=b'{"device_id":0,"extra":1}')
    with pytest.raises(ValueError, match="schema/identity differs"):
        runtime_selection_capability_observation(bad_record, _PRODUCER_SHA)


def test_should_map_runtime_query_faults_when_observing_capability_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: selected LOCAL_TASK_TARGET with live runtime query seams controlled by tests.
    selection = _cpu_selection()
    monkeypatch.setattr(capabilities, "selected_execution_target", lambda: LOCAL_TASK_TARGET)
    monkeypatch.setattr(
        capabilities, "resolved_host_cpu_target", lambda: {"triple": "x86_64", "cpu": "generic"}
    )
    monkeypatch.setattr(capabilities, "_query_runtime_identity", lambda: selection.identity)
    monkeypatch.setattr(capabilities, "_query_runtime_selection", lambda: selection)
    # When: running the happy path and each runtime fault / identity-drift refusal branch.
    observed = observe_runtime_capability_target(_PRODUCER_SHA)
    # Then: happy path includes host_cpu_target and every query/identity fault maps to its error.
    assert json.loads(observed.canonical_bytes)["host_cpu_target"]["cpu"] == "generic"
    monkeypatch.setattr(
        capabilities,
        "_query_runtime_selection",
        lambda: _cpu_selection(_cpu_identity()),
    )
    with pytest.raises(EngineError, match="same live HAL identity"):
        observe_runtime_capability_target(_PRODUCER_SHA)
    for exc, expected_type, pattern in (
        (
            TargetIdentityNotObservedError("no device"),
            CapabilityTargetNotObservedError,
            "no device",
        ),
        (KernelError(KernelErrorCode.RUNTIME_FAILURE, "kernel fault"), EngineError, "kernel fault"),
        (RuntimeError("unexpected"), EngineError, "RuntimeError: unexpected"),
    ):
        monkeypatch.setattr(
            capabilities, "_query_runtime_identity", lambda err=exc: (_ for _ in ()).throw(err)
        )
        with pytest.raises(expected_type, match=pattern):
            observe_runtime_capability_target(_PRODUCER_SHA)
    monkeypatch.setattr(capabilities, "_query_runtime_identity", lambda: cast(Any, object()))
    with pytest.raises(EngineError, match="unauthenticated runtime identity"):
        observe_runtime_capability_target(_PRODUCER_SHA)
    monkeypatch.setattr(
        capabilities, "_query_runtime_identity", lambda: _cpu_identity(hal_driver="hip")
    )
    with pytest.raises(CapabilityTargetNotObservedError, match="does not match"):
        observe_runtime_capability_target(_PRODUCER_SHA)
    monkeypatch.setattr(
        capabilities, "_query_runtime_identity", lambda: _cpu_identity(hal_devices_enumerated=0)
    )
    with pytest.raises(CapabilityTargetNotObservedError, match="exactly one identified"):
        observe_runtime_capability_target(_PRODUCER_SHA)


def test_should_validate_physical_key_and_evidence_references_when_inputs_tamper() -> None:
    # Given: canonical CPU observation, route identity, and publication metadata.
    route = _cpu_route()
    obs = _cpu_observation()
    pub = _cpu_publication()
    doc = observation_document(obs)
    key = physical_device_key(route, obs)
    # When: checking valid device key, references, and every tampered refusal boundary.
    assert key["device_id"] == "cpu" and key["backend_id"] == "llvm_cpu"
    with pytest.raises(ValueError, match="nonempty registered tokens"):
        CapabilityRouteIdentity("python_iree", "llvm cpu", "iree_local_task", "cpu")
    with pytest.raises(ValueError, match="outside the existing python_iree"):
        CapabilityRouteIdentity("python_iree", "unknown_backend_a", "iree_unknown_a", "gpu0")
    with pytest.raises(ValueError, match="existing observation owner"):
        observation_document(cast(Any, {}))
    with pytest.raises(ValueError, match="canonical JSON"):
        observation_document(RuntimeCapabilityObservation(b"{ }", obs.assessment_identity))
    with pytest.raises(ValueError, match="assessment identity differs"):
        observation_document(RuntimeCapabilityObservation(obs.canonical_bytes, "0" * 64))
    with pytest.raises(ValueError, match="exact route identity owner"):
        physical_device_key(cast(Any, "bad"), obs)
    bad_driver = dict(doc)
    bad_driver["source_local_hal_identity"] = {
        **cast(dict[str, Any], doc["source_local_hal_identity"]),
        "driver": "hip",
    }
    with pytest.raises(ValueError, match="driver differs"):
        physical_device_key(route, _resigned_observation(bad_driver))
    bad_tuple = {
        **doc,
        "target_identity": {"scheme": "iree_local_task_device_tuple", "value": "[]"},
    }
    with pytest.raises(ValueError, match="tuple differs"):
        physical_device_key(route, _resigned_observation(bad_tuple))
    missing_query = {field: val for field, val in doc.items() if field != "runtime_query"}
    with pytest.raises(ValueError, match="selected query evidence"):
        physical_device_key(route, _resigned_observation(missing_query))
    bad_query = {
        **doc,
        "runtime_query": {**cast(dict[str, Any], doc["runtime_query"]), "selected_record": "bad"},
    }
    with pytest.raises(ValueError, match="selected query record is missing"):
        physical_device_key(route, _resigned_observation(bad_query))
    bad_digest_query = {
        **doc,
        "runtime_query": {
            **cast(dict[str, Any], doc["runtime_query"]),
            "selected_record_sha256": "0" * 64,
        },
    }
    with pytest.raises(ValueError, match="same-context selected query"):
        physical_device_key(route, _resigned_observation(bad_digest_query))
    # Then: publication, topology, and evidence-encoding bounds also fail closed.
    with pytest.raises(ValueError, match="canonical output-relative"):
        CapabilityEvidencePublication("/abs/path.json", ("python",), _PRODUCER_SHA)
    with pytest.raises(ValueError, match="shell-free argv"):
        CapabilityEvidencePublication("out/cap.json", (), _PRODUCER_SHA)
    with pytest.raises(ValueError, match="old assessment identity"):
        encode_capability_evidence({"assessment_identity": "0" * 64})
    with pytest.raises(ValueError, match="observed nine fact slots"):
        topology_fact_slots({}, obs.canonical_bytes, pub, key)
    bad_slots: dict[str, object] = {
        "topology_non_exposure_results": {
            **cast(dict[str, Any], doc["topology_non_exposure_results"]),
            "wave_width": {"slot_state": "exposed", "reason_code": "other"},
        }
    }
    with pytest.raises(ValueError, match="owned query non-exposure result"):
        topology_fact_slots(bad_slots, obs.canonical_bytes, pub, key)


def _publication_fixture() -> tuple[
    CapabilityRouteIdentity,
    RuntimeCapabilityObservation,
    CapabilityEvidencePublication,
    dict[str, CapabilityValue | None],
    CapabilityPublicationScope,
]:
    route = _cpu_route()
    obs = _cpu_observation()
    pub = _cpu_publication()
    regs = ROUTE_PREDICATE_REGISTRATIONS[_CPU_ROUTE_ID]
    values: dict[str, CapabilityValue | None] = {
        row.predicate_id: (
            True
            if row.predicate_kind in ("target_identity_observed", "type_present")
            else "not_claimed"
        )
        for row in regs
    }
    missing_proof = tuple(
        (pred_id, "proof pending") for pred_id, val in values.items() if val == "not_claimed"
    )
    scope = CapabilityPublicationScope(
        regs,
        _ROSTER_SHA,
        (),
        missing_proof=missing_proof,
        resident_forward_sequence=({"status": "implemented"},),
    )
    return route, obs, pub, values, scope


def test_should_enforce_publication_contracts_when_capability_inputs_tamper() -> None:
    # Given: CPU route registrations, valid observation, and publication scope.
    route, obs, pub, values, scope = _publication_fixture()
    regs = scope.registrations
    compile_reg = next(row for row in regs if row.evaluation_classification == "compile_target")
    target_reg = next(row for row in regs if row.predicate_kind == "target_identity_observed")
    # When: preparing capability publication and probing tampered inputs.
    capture = prepare_capability_publication(route, obs, pub, values, scope)
    compile_ref = evidence_reference(
        capture.payload,
        pub,
        physical_device_key(route, obs),
        f"/predicate_values/{compile_reg.predicate_id}",
        compile_reg,
    )
    # Then: compile_target reference carries predicate fields and every mutation fails closed.
    assert len(regs) == 7
    assert (
        target_reg.predicate_id == "python_iree.llvm_cpu.iree_local_task.target_identity_observed"
    )
    assert compile_ref["provenance_class"] == "compile_target"
    predicate_obj = cast(dict[str, Any], compile_ref["capability_predicate"])
    assert predicate_obj["predicate_id"] == compile_reg.predicate_id
    assert capture.result["resident_forward_sequence"] == [{"status": "implemented"}]
    with pytest.raises(ValueError, match="producer identities differ"):
        prepare_capability_publication(
            route, obs, replace(pub, producer_identity_sha256="c" * 64), values, scope
        )
    with pytest.raises(ValueError, match="missing-proof identities must be unique"):
        prepare_capability_publication(
            route,
            obs,
            pub,
            values,
            replace(scope, missing_proof=(*scope.missing_proof, scope.missing_proof[0])),
        )
    with pytest.raises(ValueError, match="belong to another route"):
        prepare_capability_publication(
            route,
            obs,
            pub,
            values,
            replace(scope, registrations=ROUTE_PREDICATE_REGISTRATIONS[_GPU_ROUTE_ID]),
        )
    with pytest.raises(ValueError, match="foreign/missing denominator"):
        prepare_capability_publication(route, obs, pub, {}, scope)
    with pytest.raises(CapabilityEvidenceNotStartedError, match="exact missing-proof names"):
        prepare_capability_publication(route, obs, pub, values, replace(scope, missing_proof=()))
    bad_vals: dict[str, CapabilityValue | None] = {**values, target_reg.predicate_id: cast(Any, 1)}
    with pytest.raises(ValueError, match="observed booleans or not_claimed"):
        prepare_capability_publication(route, obs, pub, bad_vals, scope)


def test_should_refuse_tampered_capture_when_validating_capability_publication() -> None:
    # Given: a valid prepared capability publication capture.
    route, obs, pub, values, scope = _publication_fixture()
    capture = prepare_capability_publication(route, obs, pub, values, scope)
    # When: revalidating the untouched capture and tampered/noncanonical variants.
    validate_capability_publication(capture, pub, route)
    tampered_res = rfc8785.dumps(
        cast(Any, {**capture.result, "selftest_fixture_roster_sha256": _ROSTER_SHA, "extra": 1})
    )
    # Then: untouched capture passes and every foreign, noncanonical, or mutated capture fails.
    with pytest.raises(ValueError, match="foreign publication"):
        validate_capability_publication(cast(Any, object()), pub, route)
    with pytest.raises(ValueError, match="canonical object bytes"):
        validate_capability_publication(
            CapturedCapabilityPublication(b"{ }", capture.result_bytes), pub, route
        )
    with pytest.raises(ValueError, match="reference joins differ"):
        validate_capability_publication(
            CapturedCapabilityPublication(capture.payload, tampered_res), pub, route
        )


def test_should_validate_installed_layout_and_refusals_when_capabilities_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: live spec/python-package-layout.json plus invalid layout and runner capability cases.
    layout_bytes = (SOURCE_ROOT / "spec/python-package-layout.json").read_bytes()
    layout = json.loads(layout_bytes)
    # When: resolving both installed IREE routes and probing layout and runner refusal paths.
    cpu_installed = installed_capability_route(layout_bytes, _CPU_ROUTE_ID)
    gpu_installed = installed_capability_route(layout_bytes, _GPU_ROUTE_ID)
    # Then: both installed routes resolve cleanly and every tampered layout or runner request fails.
    assert (cpu_installed.backend_id, cpu_installed.device_id) == ("llvm_cpu", "cpu")
    assert (gpu_installed.backend_id, gpu_installed.device_id) == ("rocm_hip", "hip_gpu0")
    with pytest.raises(ValueError, match="no engine denominator"):
        installed_capability_route(b"{}", _CPU_ROUTE_ID)
    with pytest.raises(ValueError, match="malformed engine registration"):
        installed_capability_route(b'{"engines":["bad"]}', _CPU_ROUTE_ID)
    with pytest.raises(CapabilityEvidenceNotStartedError, match="not_started"):
        installed_capability_route(b'{"engines":[]}', _CPU_ROUTE_ID)
    iree_row = next(
        row for row in layout["engines"] if row["package"]["import_package"] == "kamerton_iree"
    )
    with pytest.raises(ValueError, match="must be unique"):
        installed_capability_route(
            json.dumps({"engines": [iree_row, iree_row]}).encode(), _CPU_ROUTE_ID
        )
    bad_row = {**iree_row, "capability_predicate_registrations": []}
    with pytest.raises(ValueError, match="differ from their owners"):
        installed_capability_route(json.dumps({"engines": [bad_row]}).encode(), _CPU_ROUTE_ID)
    with pytest.raises(CapabilityEvidenceNotStartedError, match="for this route"):
        installed_capability_route(layout_bytes, "python_iree.unknown.provider")
    bad_scheme_row = {
        **iree_row,
        "routes": [{**item, "status": "not_started"} for item in iree_row["routes"]],
    }
    with pytest.raises(CapabilityEvidenceNotStartedError, match="for this route"):
        installed_capability_route(
            json.dumps({"engines": [bad_scheme_row]}).encode(), _CPU_ROUTE_ID
        )
    bad_env_req = _protocol_request(
        "bad-env", "capabilities", allow_substitution=True, expected_outputs=[_CAP_OUTPUT]
    )
    rep1 = execute_ordinary_capabilities(bad_env_req, tmp_path, tmp_path / "outputs/r1.json")
    assert rep1.status == "usage_or_configuration_error" and rep1.error is not None
    assert "envelope differs" in rep1.error.message
    bad_out_req = _protocol_request(
        "bad-out", "capabilities", expected_outputs=[{**_CAP_OUTPUT, "name": "wrong"}]
    )
    rep2 = execute_ordinary_capabilities(bad_out_req, tmp_path, tmp_path / "outputs/r2.json")
    assert rep2.error is not None and "expected_outputs differs" in rep2.error.message
    valid_req = _protocol_request("valid-cap", "capabilities", expected_outputs=[_CAP_OUTPUT])
    monkeypatch.setattr(
        ordinary_capabilities,
        "capture_ordinary_capabilities",
        lambda _req: (_ for _ in ()).throw(
            CapabilityTargetNotObservedError(EngineErrorCode.RUNTIME_FAILURE, "no hal")
        ),
    )
    rep3 = execute_ordinary_capabilities(valid_req, tmp_path, tmp_path / "outputs/r3.json")
    assert rep3.status == "capability_refused" and rep3.exit_code == 5
    assert rep3.refusal is not None and rep3.refusal.predicate_value is False
    monkeypatch.setattr(
        ordinary_capabilities,
        "capture_ordinary_capabilities",
        lambda _req: (_ for _ in ()).throw(CapabilityEvidenceNotStartedError("unregistered")),
    )
    rep4 = execute_ordinary_capabilities(valid_req, tmp_path, tmp_path / "outputs/r4.json")
    assert rep4.error is not None and rep4.error.reason_code == "capability_evidence_not_started"


@pytest.mark.parametrize(
    "fault,expected_message",
    (
        pytest.param("wrong-checksum", "sha256 differs", id="wrong-checksum"),
        pytest.param("wrong-size", "byte count differs", id="wrong-size"),
        pytest.param("wrong-device-key", "device key differs", id="wrong-device-key"),
        pytest.param("noncanonical-json", "canonical object bytes", id="noncanonical-json"),
    ),
)
def test_should_refuse_evidence_integrity_faults_when_validating_iree_publication(
    fault: str, expected_message: str
) -> None:
    # Given: a prepared IREE capability capture mutated on one evidence-file integrity rule.
    route, obs, pub, values, scope = _publication_fixture()
    capture = prepare_capability_publication(route, obs, pub, values, scope)
    payload = capture.payload
    result = json.loads(capture.result_bytes)
    target_ref = next(
        row["evidence_reference"]
        for row in result["predicate_rows"]
        if row["evidence_reference"] is not None
        and row["evidence_reference"]["provenance_class"] == "runtime_query"
    )
    if fault == "wrong-checksum":
        target_ref["evidence_sha256"] = "0" * 64
    elif fault == "wrong-size":
        target_ref["evidence_byte_count"] = "1"
    elif fault == "wrong-device-key":
        target_ref["executed_device_identity"]["device_id"] = "hip_gpu0"
    else:
        payload = json.dumps(json.loads(payload), indent=2).encode("utf-8")
    tampered = CapturedCapabilityPublication(payload, rfc8785.dumps(cast(Any, result)))

    # When: IREE capability publication validation authenticates the mutated capture.
    with pytest.raises(ValueError, match=expected_message) as failure:
        validate_capability_publication(tampered, pub, route)

    # Then: every evidence integrity violation fails closed with its exact refusal reason.
    assert expected_message in str(failure.value)


def test_should_refuse_incomplete_second_evidence_reference_when_validating_iree_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared IREE capture whose first boolean runtime_query reference is valid and whose
    # second retains provenance_class and executed_device_identity without count or digest.
    route, obs, pub, values, scope = _publication_fixture()
    capture = prepare_capability_publication(route, obs, pub, values, scope)
    result = json.loads(capture.result_bytes)
    boolean_rows = [
        row
        for row in result["predicate_rows"]
        if type(row["predicate_value"]) is bool and row["evidence_reference"] is not None
    ]
    runtime_row = next(
        row
        for row in boolean_rows
        if row["evidence_reference"]["provenance_class"] == "runtime_query"
    )
    second_row = next(row for row in boolean_rows if row is not runtime_row)
    other_rows = [
        row for row in result["predicate_rows"] if row is not runtime_row and row is not second_row
    ]
    second_row["evidence_reference"] = {
        "provenance_class": "runtime_query",
        "executed_device_identity": runtime_row["evidence_reference"]["executed_device_identity"],
    }
    result["predicate_rows"] = [runtime_row, second_row, *other_rows]
    tampered = CapturedCapabilityPublication(capture.payload, rfc8785.dumps(cast(Any, result)))
    monkeypatch.setattr(
        ordinary_capabilities,
        "capture_ordinary_capabilities",
        lambda _req: tampered,
    )
    request = _protocol_request(
        "incomplete-second-ref", "capabilities", expected_outputs=[_CAP_OUTPUT]
    )

    # When: both publication validation and public ordinary capability admission check the capture.
    with pytest.raises(ValueError, match="byte count differs") as direct_failure:
        validate_capability_publication(tampered, pub, route)
    report = execute_ordinary_capabilities(request, tmp_path, tmp_path / "outputs/report.json")

    # Then: both paths refuse closed and ordinary admission writes no capability evidence file.
    assert "byte count differs" in str(direct_failure.value)
    assert report.exit_code == 1 and report.status == "failed" and report.outputs == ()
    assert report.capabilities is None and report.error is not None
    assert "byte count differs" in report.error.message
    assert not (tmp_path / "outputs/capability-evidence.json").exists()
