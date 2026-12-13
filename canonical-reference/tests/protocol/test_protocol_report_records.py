"""Known answers for the shared closed engine-report representation."""

import json
from dataclasses import replace
from typing import cast

import pytest
import rfc8785

from kamerton_canonical.runner.protocol import producer_records, protocol_records, update_records
from kamerton_canonical.runner.protocol.record_identity import content_identity
from kamerton_canonical.runner.protocol.report_records import (
    CapabilityRefusal,
    EngineReport,
    ProtocolError,
    ProtocolJsonArray,
    ProtocolJsonObject,
    ProtocolJsonValue,
    ReportContractError,
    ReportExitCode,
    ReportSerializationError,
    ReportStatus,
    deserialize_report,
    freeze_protocol_json,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    RequestArtifactReference,
    RequestedExecution,
)
from tests.protocol.protocol_request_support import _update_report_document

_REQUEST_SHA256 = "0" * 64
_REPORT_FIELD_COUNT = 14


def test_should_project_frozen_json_when_shared_inventory_needs_plain_values() -> None:
    # Given: a validated immutable protocol object with nested ordinary JSON values
    frozen = freeze_protocol_json_object({"record": {"rows": [True, None, 3]}})
    # When: the designated backend-free facade projects that object without reparsing
    projected = protocol_records.protocol_json_value(frozen)
    # Then: the ordinary representation preserves independently authored values
    assert projected == {"record": {"rows": [True, None, 3]}}
    assert type(projected) is dict


def _execution() -> RequestedExecution:
    return RequestedExecution(
        engine_id="rust_educational",
        backend_id="cpu_scalar",
        provider_id="project_owned_scalar",
        configuration_id="rust_educational_cpu_scalar_fp32",
        target_id="cpu",
        device_id="host_cpu",
        master_dtype="fp32",
        compute_dtype="fp32",
        accumulation_dtype="fp32",
        storage_dtype="fp32",
        materialization_permission="forbid",
    )


def _report(*, provenance: object | None = None) -> EngineReport:
    return EngineReport(
        contract_id="kamerton:engine_protocol:1.0",
        request_id="request-1",
        request_sha256=_REQUEST_SHA256,
        verb="selftest",
        status="success",
        exit_code=0,
        requested_execution=_execution(),
        resolved_execution=_execution(),
        inputs=(),
        outputs=(),
        refusal=None,
        error=None,
        capabilities=None,
        provenance=freeze_protocol_json_object(
            {"z": "€", "a": 1.0} if provenance is None else provenance
        ),
    )


def _execution_bytes() -> bytes:
    return (
        b'{"accumulation_dtype":"fp32","backend_id":"cpu_scalar",'
        b'"compute_dtype":"fp32",'
        b'"configuration_id":"rust_educational_cpu_scalar_fp32",'
        b'"device_id":"host_cpu","engine_id":"rust_educational",'
        b'"master_dtype":"fp32",'
        b'"materialization_permission":"forbid",'
        b'"provider_id":"project_owned_scalar","storage_dtype":"fp32",'
        b'"target_id":"cpu"}'
    )


def test_should_match_cross_projection_known_answer_when_report_is_serialized() -> None:
    # Given: the same fourteen-field successful report used by the Rust contract test
    report = _report()
    execution = _execution_bytes()
    expected = (
        b'{"capabilities":null,"contract_id":"kamerton:engine_protocol:1.0",'
        b'"error":null,"exit_code":0,"inputs":[],"outputs":[],'
        b'"provenance":{"a":1,"z":"\xe2\x82\xac"},"refusal":null,'
        b'"request_id":"request-1","request_sha256":"'
        + _REQUEST_SHA256.encode("ascii")
        + b'","requested_execution":'
        + execution
        + b',"resolved_execution":'
        + execution
        + b',"status":"success","verb":"selftest"}'
    )

    # When: Python serializes the immutable representation
    observed = serialize_report(report)

    # Then: exact RFC 8785 bytes match the independent cross-projection shape
    assert observed == expected
    assert len(cast(dict[str, object], json.loads(observed))) == _REPORT_FIELD_COUNT


def test_should_preserve_snapshot_when_caller_mutates_nested_json_after_freeze() -> None:
    # Given: mutable caller provenance captured into the report representation
    provenance: dict[str, object] = {"rows": [{"value": "before"}]}
    report = _report(provenance=provenance)

    # When: every caller-owned container is changed after capture
    provenance["rows"] = [{"value": "after"}, {"extra": True}]
    observed = cast(dict[str, object], json.loads(serialize_report(report)))

    # Then: serialization retains only the recursively frozen original value
    assert observed["provenance"] == {"rows": [{"value": "before"}]}


def test_should_project_existing_artifact_dto_when_report_contains_output() -> None:
    # Given: one existing immutable six-field artifact reference
    reference = RequestArtifactReference(
        name="result",
        contract_id="kamerton:test_result:1.0",
        media_type="application/json",
        path="outputs/result.json",
        byte_count="3",
        sha256="1" * 64,
    )
    report = replace(_report(), outputs=(reference,))

    # When: the report is serialized through the shared representation
    observed = cast(dict[str, object], json.loads(serialize_report(report)))

    # Then: no runner-local artifact shape or wire alias is introduced
    assert observed["outputs"] == [
        {
            "byte_count": "3",
            "contract_id": "kamerton:test_result:1.0",
            "media_type": "application/json",
            "name": "result",
            "path": "outputs/result.json",
            "sha256": "1" * 64,
        }
    ]


def test_should_retain_capability_json_when_no_identity_is_chosen() -> None:
    # Given: an identity-free empty capability representation already owned by its producer
    capabilities = freeze_protocol_json_object(
        {
            "device_rows": [],
            "dtype_denominator_id": "kamerton:engine_protocol:1.0",
            "predicate_rows": [],
        }
    )
    report = replace(_report(), verb="capabilities", capabilities=capabilities)

    # When: the generic report formatter serializes the caller-owned payload
    observed = cast(dict[str, object], json.loads(serialize_report(report)))

    # Then: representation neither supplies nor converts a target identity
    assert observed["capabilities"] == {
        "device_rows": [],
        "dtype_denominator_id": "kamerton:engine_protocol:1.0",
        "predicate_rows": [],
    }


def test_should_refuse_report_when_status_is_outside_closed_set() -> None:
    # Given: a runtime string that the closed ReportStatus type does not admit
    invalid_status = cast(ReportStatus, "pending")

    # When: the closed report representation validates the runtime value
    # Then: it refuses before serialization
    with pytest.raises(ReportContractError, match="closed status set"):
        replace(_report(), status=invalid_status)


def test_should_refuse_report_when_exit_code_is_outside_closed_set() -> None:
    # Given: a runtime integer that the closed ReportExitCode type does not admit
    invalid_exit_code = cast(ReportExitCode, 6)

    # When: the closed report representation validates the runtime value
    # Then: it refuses before serialization
    with pytest.raises(ReportContractError, match="closed exit set"):
        replace(_report(), exit_code=invalid_exit_code)


def test_should_preserve_representation_when_status_exit_pairing_is_not_admitted_here() -> None:
    # Given: individually closed status and exit values whose semantic pairing is runner-owned
    report = replace(_report(), status="success", exit_code=1)

    # When: the representation serializes the locally valid members
    observed = cast(dict[str, object], json.loads(serialize_report(report)))

    # Then: this boundary does not silently acquire semantic-admission authority
    assert observed["status"] == "success"
    assert observed["exit_code"] == 1


def test_should_return_typed_contract_failure_when_caller_json_is_cyclic() -> None:
    # Given: one caller-owned JSON array that contains itself
    cyclic_array: list[object] = []
    cyclic_array.append(cyclic_array)

    # When: the caller asks the representation to freeze the value
    # Then: cycle detection refuses before Python recursion can escape
    with pytest.raises(ReportContractError, match="cyclic"):
        freeze_protocol_json(cyclic_array)


def test_should_return_typed_contract_failure_when_caller_json_is_too_deep() -> None:
    # Given: caller-owned JSON beyond the closed representation's traversal bound
    nested_array: object = 0
    for _depth_level in range(65):
        nested_array = [nested_array]

    # When: the caller asks the representation to freeze the value
    # Then: bounded traversal refuses before Python recursion can escape
    with pytest.raises(ReportContractError, match="nesting"):
        freeze_protocol_json(nested_array)


def test_should_return_typed_failure_when_frozen_report_json_is_too_deep() -> None:
    # Given: an already-frozen tree beyond the serializer's traversal bound
    nested_value: ProtocolJsonValue = 0
    for _depth_level in range(64):
        nested_value = ProtocolJsonArray((nested_value,))
    provenance = ProtocolJsonObject((("nested", nested_value),))
    report = replace(_report(), provenance=provenance)

    # When: exact RFC 8785 serialization traverses the frozen value
    # Then: bounded traversal returns the shared serialization error
    with pytest.raises(ReportSerializationError, match="nesting"):
        serialize_report(report)


def test_should_return_typed_failure_when_frozen_report_json_is_cyclic() -> None:
    # Given: a deliberately corrupted frozen container exercising the defensive boundary
    cyclic_array = ProtocolJsonArray(())
    object.__setattr__(cyclic_array, "values", (cyclic_array,))
    provenance = ProtocolJsonObject((("cyclic", cyclic_array),))
    report = replace(_report(), provenance=provenance)

    # When: exact RFC 8785 serialization traverses the corrupted value
    # Then: cycle detection returns the shared serialization error
    with pytest.raises(ReportSerializationError, match="cycle"):
        serialize_report(report)


@pytest.mark.parametrize(
    ("reason_code", "reached_route"),
    (
        pytest.param("operation_not_implemented", None, id="missing-reached-route"),
        pytest.param("execution_failed", "engine.forward", id="unexpected-reached-route"),
    ),
)
def test_should_refuse_error_variant_when_reached_route_affinity_is_invalid(
    reason_code: str,
    reached_route: str | None,
) -> None:
    # Given: an error whose reached-route field disagrees with its reason variant

    # When: the closed ProtocolError representation is constructed
    # Then: the invalid local shape refuses before serialization
    with pytest.raises(ReportContractError):
        ProtocolError(reason_code=reason_code, message="failed", reached_route=reached_route)


def test_should_serialize_reached_route_when_unimplemented_variant_is_valid() -> None:
    # Given: the sole error variant authorized to carry a reached route
    error = ProtocolError(
        reason_code="operation_not_implemented",
        message="route is unfinished",
        reached_route="engine.forward",
    )

    # When: it is included in an otherwise immutable report
    observed = cast(
        dict[str, object], json.loads(serialize_report(replace(_report(), error=error)))
    )

    # Then: the exact three-field delta is present
    assert observed["error"] == {
        "message": "route is unfinished",
        "reached_route": "engine.forward",
        "reason_code": "operation_not_implemented",
    }


def test_should_refuse_capability_record_when_predicate_did_not_evaluate_false() -> None:
    # Given: a capability-refusal record claiming a true predicate

    # When: the representation enforces its local closed shape
    # Then: it refuses without consulting or inventing a capability registry
    with pytest.raises(ReportContractError, match="exactly false"):
        CapabilityRefusal(
            reason_code="unsupported_route",
            explanation="route unavailable",
            capability_predicate_id="predicate-id",
            predicate_value=True,
        )


@pytest.mark.parametrize(
    "invalid_json",
    (
        pytest.param({"value": float("nan")}, id="nonfinite-number"),
        pytest.param({"value": 2**53}, id="unsafe-integer"),
        pytest.param({"value": 10**5000}, id="cpython-integer-digit-limit"),
    ),
)
def test_should_return_typed_failure_when_report_is_outside_jcs_domain(
    invalid_json: object,
) -> None:
    # Given: a deeply frozen provenance value outside the finite interoperable domain
    report = _report(provenance=invalid_json)

    # When: exact RFC 8785 serialization is attempted
    # Then: the codec maps the library refusal to its shared typed boundary
    with pytest.raises(ReportSerializationError):
        serialize_report(report)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("contract_id", 1, "engine report scalar fields have invalid runtime types"),
        ("status", "pending", "engine report status is outside the closed status set"),
        ("status", False, "engine report scalar fields have invalid runtime types"),
        ("exit_code", 6, "engine report exit_code is outside the closed exit set"),
        ("exit_code", False, "engine report scalar fields have invalid runtime types"),
        ("exit_code", "0", "engine report scalar fields have invalid runtime types"),
        ("requested_execution", [], "persisted report record must be an object"),
        ("resolved_execution", {}, "persisted report fields or JSON encoding are invalid"),
        ("inputs", {}, "persisted report artifact collection must be an array"),
        ("outputs", [False], "persisted report record must be an object"),
        ("error", [], "persisted report record must be an object"),
        (
            "error",
            {"reason_code": "x", "message": "x", "extra": 1},
            "persisted report fields or JSON encoding are invalid",
        ),
        (
            "error",
            {"reason_code": "operation_not_implemented", "message": "x"},
            "operation_not_implemented requires a nonempty reached_route",
        ),
        ("refusal", {}, "persisted report fields or JSON encoding are invalid"),
        ("refusal", False, "persisted report record must be an object"),
        ("capabilities", [], "protocol JSON report members must be objects"),
        ("provenance", [], "protocol JSON report members must be objects"),
        ("provenance", {"value": float("nan")}, "outside the finite RFC 8785 JSON domain"),
        ("provenance", {"value": 2**53}, "outside the finite RFC 8785 JSON domain"),
    ),
    ids=(
        "contract-type",
        "status-value",
        "status-type",
        "exit-range",
        "exit-bool",
        "exit-string",
        "execution-array",
        "execution-empty",
        "inputs-object",
        "outputs-bool",
        "error-array",
        "error-unknown",
        "error-missing-route",
        "refusal-empty",
        "refusal-bool",
        "capabilities-array",
        "provenance-array",
        "provenance-nan",
        "provenance-large-integer",
    ),
)
def test_should_refuse_malformed_members_when_reading_a_persisted_report(
    field: str, value: object, message: str
) -> None:
    # Given: one malformed field inside a complete serialized report
    document = json.loads(serialize_report(_report()))
    document[field] = value
    payload = json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    # When: the malformed report is decoded
    # Then: it cannot become an authenticated immutable report DTO
    with pytest.raises(ReportContractError, match=message):
        deserialize_report(payload)


class WhenPersistedOptimizerWireJoinsAreCanonicalOwned:
    @pytest.mark.parametrize(
        "verb",
        (
            pytest.param("train-step", id="train-step"),
            pytest.param("train", id="train"),
            pytest.param("apply-optimizer", id="apply-optimizer"),
        ),
    )
    def should_join_each_closed_optimizer_transition(self, verb: str) -> None:
        # Given: distinct before/after content identities and a contiguous two-step train receipt
        document = _update_report_document(verb)
        # When: shape admission precedes the canonical wire state/counter/format joins
        update_records.validate_provenance_shape(document)
        authority = update_records.update_authority(document)
        sources = {item.name: item for item in authority.inputs}
        produced = {item.name: item for item in authority.outputs}
        current = {
            role: replace(produced["next_" + role], name=role, path="relocated/" + role)
            for role in update_records.STATE_ROLES
        }
        producer_records.match_state_outputs(authority.outputs, current, update_records.STATE_ROLES)
        # Then: each verb's actual increment, generations and exact source content are retained
        assert (authority.before_generation, authority.after_generation) == ("6" * 64, "7" * 64)
        assert (authority.before_count, authority.after_count) == (7, 9 if verb == "train" else 8)
        assert (
            update_records.state_identity(authority.inputs, "6" * 64, after=False, update_count=7)
            == document["provenance"]["update_evidence"]["before"]
        )
        assert (
            content_identity(sources["freeze_selection"])
            == document["provenance"]["update_evidence"]["freeze_selection_artifact_identity"]
        )
        assert producer_records.producer_document(rfc8785.dumps(document)) == document
