"""Refusal and optional-variant known answers for the closed engine-report representation."""

import json
from collections import OrderedDict
from dataclasses import replace
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.runner.protocol.report_records import (
    CapabilityRefusal,
    EngineReport,
    ProtocolError,
    ProtocolJsonArray,
    ProtocolJsonObject,
    ReportContractError,
    ReportSerializationError,
    deserialize_report,
    freeze_protocol_json,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    RequestArtifactReference,
    RequestedExecution,
)

_SCALAR_TYPE_REFUSAL = "scalar fields have invalid runtime types"
_EXECUTION_REFUSAL = "exact RequestedExecution values"


def _valid_execution() -> RequestedExecution:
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


def _valid_report() -> EngineReport:
    return EngineReport(
        contract_id="kamerton:engine_protocol:1.0",
        request_id="request-refusals",
        request_sha256="0" * 64,
        verb="forward",
        status="success",
        exit_code=0,
        requested_execution=_valid_execution(),
        resolved_execution=_valid_execution(),
        inputs=(),
        outputs=(),
        refusal=None,
        error=None,
        capabilities=None,
        provenance=ProtocolJsonObject(()),
    )


class _FrozenArrayImpersonatingType(type):
    """Metaclass whose classes compare equal to the frozen array type without being it."""

    def __eq__(cls, other: object) -> bool:
        return other is ProtocolJsonArray

    def __hash__(cls) -> int:
        return type.__hash__(cls)


class _FrozenArrayImpersonator(metaclass=_FrozenArrayImpersonatingType):
    """A value whose runtime type claims equality with the frozen array type."""


class WhenAFrozenArrayIsBuiltFromUnfrozenValues:
    @pytest.mark.parametrize(
        "values",
        (
            pytest.param([1], id="list-container"),
            pytest.param(([1],), id="mutable-element"),
            pytest.param((object(),), id="non-json-element"),
        ),
    )
    def should_refuse_the_array(self, values: object) -> None:
        # Given: array contents that are not an exact tuple of frozen protocol JSON values
        candidate = cast(Any, values)

        # When: the immutable array representation is constructed
        # Then: construction refuses with the closed contract error
        with pytest.raises(ReportContractError, match="exact tuple of frozen values"):
            ProtocolJsonArray(candidate)


class WhenAFrozenObjectIsBuiltFromMalformedMembers:
    @pytest.mark.parametrize(
        ("members", "expected_refusal"),
        (
            pytest.param([("name", 1)], "must be an exact tuple", id="list-members"),
            pytest.param((["name", 1],), "name-value pairs", id="list-member"),
            pytest.param((("name",),), "name-value pairs", id="one-item-member"),
            pytest.param(((1, 1),), "name-value pairs", id="non-string-name"),
            pytest.param((("name", [1]),), "name-value pairs", id="unfrozen-member-value"),
            pytest.param((("name", 1), ("name", 2)), "must be unique", id="duplicate-name"),
        ),
    )
    def should_refuse_the_object(self, members: object, expected_refusal: str) -> None:
        # Given: object members outside the unique frozen name-value pair shape
        candidate = cast(Any, members)

        # When: the immutable object representation is constructed
        # Then: construction refuses with the rule that the members violate
        with pytest.raises(ReportContractError, match=expected_refusal):
            ProtocolJsonObject(candidate)


class WhenCallerJsonLeavesTheClosedProtocolDomain:
    @pytest.mark.parametrize(
        ("caller_value", "expected_refusal"),
        (
            pytest.param({"member"}, "outside the closed JSON types", id="set-value"),
            pytest.param(b"bytes", "outside the closed JSON types", id="bytes-value"),
            pytest.param(
                OrderedDict({"name": 1}), "outside the closed JSON types", id="dict-subclass"
            ),
            pytest.param([{"member"}], "outside the closed JSON types", id="nested-set-value"),
            pytest.param({1: "value"}, "names must be strings", id="integer-member-name"),
            pytest.param(
                {"outer": {None: "value"}}, "names must be strings", id="nested-null-member-name"
            ),
        ),
    )
    def should_refuse_to_freeze_the_value(
        self, caller_value: object, expected_refusal: str
    ) -> None:
        # Given: caller-owned JSON containing a value or member name outside the closed domain
        candidate = caller_value

        # When: the caller asks for an immutable protocol JSON snapshot
        # Then: freezing refuses before any report can retain the value
        with pytest.raises(ReportContractError, match=expected_refusal):
            freeze_protocol_json(candidate)


class WhenAReportMemberIsNotAJsonObject:
    @pytest.mark.parametrize(
        "caller_value",
        (
            pytest.param([], id="array"),
            pytest.param("member", id="string"),
            pytest.param(None, id="null"),
            pytest.param(1, id="number"),
        ),
    )
    def should_refuse_the_report_member(self, caller_value: object) -> None:
        # Given: a closed JSON value that is valid protocol JSON but not an object
        candidate = caller_value

        # When: it is frozen for an object-only report member
        # Then: the object-only boundary refuses it
        with pytest.raises(ReportContractError, match="report members must be objects"):
            freeze_protocol_json_object(candidate)


class WhenAProtocolErrorHasBlankOrUntypedText:
    @pytest.mark.parametrize(
        ("reason_code", "message", "expected_refusal"),
        (
            pytest.param("", "failed", "reason_code must be", id="empty-reason-code"),
            pytest.param("   ", "failed", "reason_code must be", id="blank-reason-code"),
            pytest.param(7, "failed", "reason_code must be", id="integer-reason-code"),
            pytest.param("execution_failed", "", "message must be", id="empty-message"),
            pytest.param("execution_failed", "\t", "message must be", id="blank-message"),
            pytest.param("execution_failed", None, "message must be", id="null-message"),
        ),
    )
    def should_refuse_the_error(
        self, reason_code: object, message: object, expected_refusal: str
    ) -> None:
        # Given: an error variant whose reason code or message is not nonempty text
        candidate_reason, candidate_message = cast(Any, reason_code), cast(Any, message)

        # When: the closed error representation is constructed
        # Then: it refuses the invalid text before any report can carry it
        with pytest.raises(ReportContractError, match=expected_refusal):
            ProtocolError(reason_code=candidate_reason, message=candidate_message)


class WhenACapabilityRefusalHasBlankOrUntypedText:
    @pytest.mark.parametrize(
        ("reason_code", "explanation", "predicate_id"),
        (
            pytest.param("", "route unavailable", "predicate-id", id="empty-reason-code"),
            pytest.param("unsupported_route", " ", "predicate-id", id="blank-explanation"),
            pytest.param("unsupported_route", "route unavailable", 0, id="integer-predicate-id"),
        ),
    )
    def should_refuse_the_capability_refusal(
        self, reason_code: object, explanation: object, predicate_id: object
    ) -> None:
        # Given: a false-predicate refusal whose identifying text is blank or untyped
        text_fields = (cast(Any, reason_code), cast(Any, explanation), cast(Any, predicate_id))

        # When: the closed capability-refusal representation is constructed
        # Then: it refuses before evaluating the predicate value
        with pytest.raises(ReportContractError, match="string fields must be nonempty"):
            CapabilityRefusal(
                reason_code=text_fields[0],
                explanation=text_fields[1],
                capability_predicate_id=text_fields[2],
                predicate_value=False,
            )


class WhenAReportFieldHasTheWrongRuntimeType:
    @pytest.mark.parametrize(
        ("field_name", "field_value", "expected_refusal"),
        (
            pytest.param("contract_id", 1, _SCALAR_TYPE_REFUSAL, id="integer-contract-id"),
            pytest.param("request_id", None, _SCALAR_TYPE_REFUSAL, id="null-request-id"),
            pytest.param("request_sha256", b"0", _SCALAR_TYPE_REFUSAL, id="bytes-request-sha256"),
            pytest.param("verb", ["forward"], _SCALAR_TYPE_REFUSAL, id="array-verb"),
            pytest.param("status", 0, _SCALAR_TYPE_REFUSAL, id="integer-status"),
            pytest.param("exit_code", "0", _SCALAR_TYPE_REFUSAL, id="string-exit-code"),
            pytest.param("exit_code", False, _SCALAR_TYPE_REFUSAL, id="boolean-exit-code"),
            pytest.param("requested_execution", {}, _EXECUTION_REFUSAL, id="mapping-requested"),
            pytest.param("resolved_execution", None, _EXECUTION_REFUSAL, id="null-resolved"),
            pytest.param("inputs", [], "inputs require exact immutable", id="list-inputs"),
            pytest.param("outputs", ("path",), "outputs require exact immutable", id="str-output"),
            pytest.param("refusal", "refused", "refusal has an invalid", id="string-refusal"),
            pytest.param("error", {"reason_code": "x"}, "error has an invalid", id="mapping-error"),
            pytest.param("capabilities", {}, "frozen JSON object or null", id="mapping-capability"),
            pytest.param("provenance", None, "provenance must be a frozen", id="null-provenance"),
            pytest.param("provenance", {}, "provenance must be a frozen", id="mapping-provenance"),
        ),
    )
    def should_refuse_the_report(
        self, field_name: str, field_value: object, expected_refusal: str
    ) -> None:
        # Given: an otherwise valid report with one field replaced by the wrong runtime type
        report = _valid_report()
        invalid_field: dict[str, Any] = {field_name: field_value}

        # When: the fourteen-field report representation is reconstructed with that field
        # Then: construction refuses with the violated field rule before serialization
        with pytest.raises(ReportContractError, match=expected_refusal):
            replace(report, **invalid_field)


class WhenAnOptionalReportVariantIsSerialized:
    @pytest.mark.parametrize(
        ("field_name", "variant", "expected_document"),
        (
            pytest.param(
                "refusal",
                CapabilityRefusal(
                    reason_code="unsupported_route",
                    explanation="route unavailable on this device",
                    capability_predicate_id="predicate-id",
                    predicate_value=False,
                ),
                {
                    "capability_predicate_id": "predicate-id",
                    "explanation": "route unavailable on this device",
                    "predicate_value": False,
                    "reason_code": "unsupported_route",
                },
                id="false-predicate-refusal",
            ),
            pytest.param(
                "error",
                ProtocolError(reason_code="execution_failed", message="kernel refused input"),
                {"message": "kernel refused input", "reason_code": "execution_failed"},
                id="error-without-reached-route",
            ),
        ),
    )
    def should_emit_exactly_the_variant_document(
        self, field_name: str, variant: object, expected_document: dict[str, object]
    ) -> None:
        # Given: a valid report carrying one optional refusal or error variant
        variant_field: dict[str, Any] = {field_name: variant}
        report = replace(_valid_report(), **variant_field)

        # When: the report is serialized to exact RFC 8785 bytes
        observed = cast(dict[str, object], json.loads(serialize_report(report)))

        # Then: the variant document holds exactly its own fields and no absent optional field
        assert observed[field_name] == expected_document


class WhenAFrozenMemberImpersonatesAFrozenContainerType:
    def should_refuse_serialization_of_the_impersonating_value(self) -> None:
        # Given: a member whose type compares equal to the frozen array type without being it
        provenance = ProtocolJsonObject((("impersonator", cast(Any, _FrozenArrayImpersonator())),))
        report = replace(_valid_report(), provenance=provenance)

        # When: serialization traverses the frozen provenance by exact type identity
        # Then: the value is refused as an invalid frozen value instead of being emitted
        with pytest.raises(ReportSerializationError, match="invalid frozen value"):
            serialize_report(report)


class WhenSerializationReceivesAValueThatIsNotAReport:
    @pytest.mark.parametrize(
        "candidate",
        (
            pytest.param(object(), id="plain-object"),
            pytest.param({"contract_id": "kamerton:engine_protocol:1.0"}, id="report-mapping"),
        ),
    )
    def should_refuse_to_serialize_it(self, candidate: object) -> None:
        # Given: a value that is not an exact EngineReport instance
        report_candidate = cast(EngineReport, candidate)

        # When: exact report serialization is requested
        # Then: the serializer refuses before reading any field
        with pytest.raises(ReportSerializationError, match="requires an exact EngineReport"):
            serialize_report(report_candidate)


@pytest.mark.parametrize(
    "mutation",
    ("unknown", "missing", "execution_type", "artifact_type"),
    ids=("unknown", "missing", "execution-type", "artifact-type"),
)
def test_should_refuse_shape_or_string_type_violations_when_report_bytes_are_canonical(
    mutation: str,
) -> None:
    # Given: canonical wire bytes with a field-shape or nested scalar-type violation
    document: dict[str, Any] = json.loads(serialize_report(_valid_report()))
    if mutation == "unknown":
        document["extra"] = None
    elif mutation == "missing":
        del document["verb"]
    elif mutation == "execution_type":
        document["requested_execution"]["compute_dtype"] = False
    else:
        document["inputs"] = [
            {
                "name": "x",
                "contract_id": "x",
                "media_type": "x",
                "path": "x",
                "byte_count": 3,
                "sha256": "0" * 64,
            }
        ]
    message = {
        "unknown": "persisted report fields or JSON encoding are invalid",
        "missing": "persisted report fields or JSON encoding are invalid",
        "execution_type": "must be strings",
        "artifact_type": "must be strings",
    }[mutation]
    # When: canonical encoding permits the reader to reach the actual nested type guard
    payload = rfc8785.dumps(document)
    # Then: the exact guard, not a noncanonical spelling, rejects the malformed record
    with pytest.raises(ReportContractError, match=message):
        deserialize_report(payload)


@pytest.mark.parametrize(
    "mutation",
    ("whitespace", "duplicate", "malformed", "utf8", "array", "mutable", "deep"),
    ids=("whitespace", "duplicate", "malformed", "utf8", "array", "mutable", "deep-nonobject"),
)
def test_should_refuse_report_bytes_when_noncanonical_or_unrepresentable(mutation: str) -> None:
    # Given: byte-level noncanonical, non-object or mutable persisted material
    payload = serialize_report(_valid_report())
    candidates: dict[str, object] = {
        "whitespace": payload + b"\n",
        "duplicate": b'{"verb":"selftest",' + payload[1:],
        "malformed": b"{",
        "utf8": b"\xff",
        "array": b"[]",
        "mutable": bytearray(payload),
        "deep": b"[" * 2000 + b"]" * 2000,
    }
    # When: the inverse attempts to admit the persisted representation
    # Then: malformed bytes cannot be normalized into a successful read
    message = {
        "whitespace": "persisted report must contain exact canonical JSON",
        "duplicate": "persisted report must contain exact canonical JSON",
        "malformed": "persisted report fields or JSON encoding are invalid",
        "utf8": "persisted report fields or JSON encoding are invalid",
        "array": "persisted report record must be an object",
        "mutable": "deserialize_report requires exact immutable bytes",
        "deep": "persisted report record must be an object",
    }[mutation]
    with pytest.raises(ReportContractError, match=message):
        deserialize_report(cast(bytes, candidates[mutation]))


@pytest.mark.parametrize(
    "variant",
    ("ordinary", "error", "unimplemented", "refusal", "capabilities"),
    ids=("ordinary", "error", "unimplemented", "refusal", "capabilities"),
)
def test_should_round_trip_every_report_variant_when_engine_policy_is_not_representation(
    variant: str,
) -> None:
    # Given: each closed report representation, including an individually valid status/exit pair
    artifact = RequestArtifactReference(
        name="output",
        contract_id="format",
        media_type="type",
        path="out",
        byte_count="3",
        sha256="1" * 64,
    )
    report = replace(_valid_report(), inputs=(artifact,), outputs=(artifact,))
    if variant == "error":
        report = replace(report, error=ProtocolError(reason_code="fault", message="failed"))
    elif variant == "unimplemented":
        report = replace(
            report,
            error=ProtocolError(
                reason_code="operation_not_implemented", message="unimplemented", reached_route="x"
            ),
        )
    elif variant == "refusal":
        report = replace(
            report,
            refusal=CapabilityRefusal(
                reason_code="unsupported",
                explanation="unavailable",
                capability_predicate_id="x",
                predicate_value=False,
            ),
        )
    elif variant == "capabilities":
        report = replace(report, capabilities=freeze_protocol_json_object({"rows": [True, None]}))
    # Status/exit and role-policy admission deliberately belong to the consuming engine.
    report = replace(report, status="success", exit_code=1)
    payload = serialize_report(report)
    # When: the writer's exact bytes are decoded by its inverse
    decoded = deserialize_report(payload)
    # Then: normalized wire bytes round-trip without inventing consuming-engine policy
    assert type(decoded) is EngineReport and decoded is not report
    assert decoded.inputs == decoded.outputs == (artifact,)
    assert (decoded.status, decoded.exit_code) == ("success", 1)
    assert serialize_report(decoded) == payload
