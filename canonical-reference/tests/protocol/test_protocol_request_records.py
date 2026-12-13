"""Saved strict request-envelope admission, bound to the current shared leaf."""

import hashlib
import json
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.runner.protocol import producer_records, update_records
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError
from kamerton_canonical.runner.protocol.record_identity import content_identity
from kamerton_canonical.runner.protocol.request_records import RequestParseError, parse_request
from tests.protocol.protocol_request_support import (
    _assert_wire_refusal,
    _cache_report_document,
    _producer_reference,
    _producer_report_document,
    _request_document,
    _update_report_document,
)

_VALID_REQUEST = rfc8785.dumps(cast(Any, _request_document()))


def _assert_request_refusal(payload: bytes, failure_class: str) -> None:
    with pytest.raises(RequestParseError) as refusal:
        parse_request(payload)
    assert refusal.value.failure_class == failure_class


def test_should_retain_owned_closed_request_when_valid_envelope_is_parsed() -> None:
    # Given: a complete request in noncanonical whitespace and member order
    payload = json.dumps(_request_document(), ensure_ascii=False, indent=2).encode()
    expected_canonical = rfc8785.dumps(cast(Any, _request_document()))

    # When: the shared backend-free request parser captures the envelope
    request = parse_request(payload)

    # Then: immutable typed fields and the canonical request identity are retained
    assert request.request_id == "request-1"
    assert request.requested_execution.provider_id == "project_owned_provider"
    assert request.configuration_json == b'{"note":"\xe2\x82\xac"}'
    assert request.inputs[0].byte_count == "3"
    assert request.expected_outputs[0].path == "outputs/result.json"
    assert request.canonical_json == expected_canonical
    assert request.request_sha256 == hashlib.sha256(expected_canonical).hexdigest()


@pytest.mark.parametrize(
    ("payload", "failure_class"),
    (
        pytest.param(b"", "io_or_format_error", id="empty"),
        pytest.param(b"\xef\xbb\xbf" + _VALID_REQUEST, "io_or_format_error", id="utf8-bom"),
        pytest.param(b"\xff", "io_or_format_error", id="invalid-utf8"),
        pytest.param(_VALID_REQUEST + b"x", "io_or_format_error", id="trailing-token"),
        pytest.param(
            _VALID_REQUEST.replace(
                b'"request_id":"request-1"',
                b'"request_id":"request-1","request_id":"other"',
            ),
            "io_or_format_error",
            id="duplicate-decoded-field",
        ),
        pytest.param(
            _VALID_REQUEST.replace(
                b'"configuration":{"note":"\xe2\x82\xac"}', b'"configuration":NaN'
            ),
            "io_or_format_error",
            id="nonfinite-number",
        ),
        pytest.param(
            _VALID_REQUEST.replace(
                b'"configuration":{"note":"\xe2\x82\xac"}', b'"configuration":1e9999'
            ),
            "io_or_format_error",
            id="binary64-overflow",
        ),
        pytest.param(
            _VALID_REQUEST.replace(
                b'"configuration":{"note":"\xe2\x82\xac"}',
                b'"configuration":' + (b"[" * 64) + b"0" + (b"]" * 64),
            ),
            "io_or_format_error",
            id="excessive-depth",
        ),
        pytest.param(b" " * (16 * 1024 * 1024 + 1), "io_or_format_error", id="oversized"),
        pytest.param(b"[]", "usage_or_configuration_error", id="non-object-root"),
        pytest.param(
            _VALID_REQUEST.replace(b'"verb":"forward"', b'"unknown":true,"verb":"forward"'),
            "usage_or_configuration_error",
            id="unknown-top-level-field",
        ),
        pytest.param(
            _VALID_REQUEST.replace(b'"allow_substitution":false,', b""),
            "usage_or_configuration_error",
            id="missing-required-field",
        ),
        pytest.param(
            _VALID_REQUEST.replace(b'"request_id":"request-1"', b'"request_id":1'),
            "usage_or_configuration_error",
            id="wrong-scalar-type",
        ),
        pytest.param(
            _VALID_REQUEST.replace(
                b'"engine_id":"python_engine"', b'"extra":0,"engine_id":"python_engine"'
            ),
            "usage_or_configuration_error",
            id="unknown-execution-field",
        ),
        pytest.param(
            _VALID_REQUEST.replace(b'"byte_count":"3"', b'"extra":0,"byte_count":"3"'),
            "usage_or_configuration_error",
            id="unknown-input-field",
        ),
        pytest.param(
            _VALID_REQUEST.replace(b'"name":"result"', b'"extra":0,"name":"result"'),
            "usage_or_configuration_error",
            id="unknown-output-field",
        ),
        pytest.param(
            _VALID_REQUEST.replace(b'"allow_substitution":false', b'"allow_substitution":0'),
            "usage_or_configuration_error",
            id="wrong-boolean-type",
        ),
        pytest.param(
            _VALID_REQUEST.replace(b'"inputs":[{', b'"inputs":{"item":{').replace(
                b'}],"output_directory"', b'}},"output_directory"'
            ),
            "usage_or_configuration_error",
            id="wrong-collection-type",
        ),
        pytest.param(
            _VALID_REQUEST.replace(b'"inputs":[{', b'"inputs":[null,{'),
            "usage_or_configuration_error",
            id="null-input-item",
        ),
    ),
)
def test_should_refuse_request_when_bytes_or_closed_schema_are_invalid(
    payload: bytes,
    failure_class: str,
) -> None:
    # Given: malformed bytes or a strict JSON value outside the closed request schema

    # When: request decoding and shape admission classify the exact refusal
    # Then: each retained negative control exposes its required protocol failure class
    _assert_request_refusal(payload, failure_class)


def test_should_defer_semantic_admission_when_request_shape_is_valid() -> None:
    # Given: a closed envelope with unsupported semantic identities
    payload = _VALID_REQUEST.replace(
        b"kamerton:engine_protocol:1.0", b"unsupported:protocol:9", 1
    ).replace(b'"verb":"forward"', b'"verb":"unknown-verb"')
    payload = payload.replace(b'"sha256":"' + (b"0" * 64) + b'"', b'"sha256":"bad"')

    # When: only the shared parsing operation is invoked
    request = parse_request(payload)

    # Then: downstream runner admission retains version, verb, and artifact authority
    assert request.contract_id == "unsupported:protocol:9"
    assert request.verb == "unknown-verb"
    assert request.inputs[0].sha256 == "bad"


class WhenCacheAndGradientRequestsJoinPersistedProducerRecords:
    def should_join_the_original_cache_without_claiming_live_engine_authority(self) -> None:
        # Given: the structural original-forward wire receipt, with a relocatable cache path
        document = _cache_report_document()
        payload = rfc8785.dumps(document)
        parsed = producer_records.cache_producer_document(payload)
        cache = dict(document["outputs"][1], path="relocated/cache.tpk")
        request_document = _request_document()
        request_document["inputs"] = [cache]
        request = parse_request(rfc8785.dumps(cast(Any, request_document)))
        snapshot = document["provenance"]["snapshots"][0]
        fields = producer_records.CacheSnapshotProducerFields(
            consumed_versions=current_consumed_versions(),
            producer_identity={"structural_fixture": True},
        )
        # When: the canonical leaves shape and join only the supplied report-local facts
        joined, inputs, observed = producer_records.cache_producer_records(request, parsed)
        expected = producer_records.cache_snapshot_projection(
            snapshot,
            fields,
            content_identity(inputs["input"]),
            snapshot["execution_identities"],
            {"sha256": "8" * 64},
        )
        producer_records.require_cache_snapshot_join(
            observed,
            expected,
            parsed,
            {name: parsed[name] for name in ("requested_execution", "resolved_execution")},
        )
        producer_records.require_snapshot_fingerprints([observed], "6" * 64, "7" * 64)
        # Another generation's wire fingerprint is not a claim about the current image.
        producer_records.require_snapshot_fingerprints([observed], "9" * 64, "0" * 64)
        # Then: exact original facts survive relocation; no runtime or source attestation is added
        assert joined == document and observed == expected == snapshot
        assert inputs["parameters"].name == "parameters"
        assert producer_records.producer_document(payload) == document

    @pytest.mark.parametrize(
        "verb",
        (
            pytest.param("backward", id="backward"),
            pytest.param("backward-from-cache", id="backward-from-cache"),
            pytest.param("train-step", id="train-step"),
        ),
    )
    def should_join_gradients_only_to_the_supplied_parameter_and_gradient_contents(
        self, verb: str
    ) -> None:
        # Given: the selected native-producer role set, not an engine or model evaluation
        document = (
            _update_report_document() if verb == "train-step" else _producer_report_document(verb)
        )
        references = [
            document["inputs"][0],
            next(item for item in document["outputs"] if item["name"] == "gradient_snapshot"),
        ]
        request_document = _request_document()
        request_document["inputs"] = [
            dict(item, path="relocated/" + item["name"]) for item in references
        ]
        request = parse_request(rfc8785.dumps(cast(Any, request_document)))
        # When: the report-local content and provenance joins execute
        inputs = update_records.gradient_producer_inputs(request, document)
        update_records.require_gradient_provenance(document, "6" * 64)
        # Then: paths are irrelevant but the required route-specific role set is exact
        assert inputs["parameters"].sha256 == references[0]["sha256"]
        assert set(inputs) == {item["name"] for item in document["inputs"]}

    @pytest.mark.parametrize(
        "case",
        (
            pytest.param("status", id="status"),
            pytest.param("exit", id="exit"),
            pytest.param("error", id="error"),
            pytest.param("verb", id="verb"),
            pytest.param("provenance", id="provenance"),
            pytest.param("roles", id="roles"),
            pytest.param("target-pair", id="target-pair"),
            pytest.param("reset-dependency", id="reset-dependency"),
            pytest.param("format", id="format"),
            pytest.param("cache-content", id="cache-content"),
        ),
    )
    def should_refuse_counterfeit_original_cache_authority(self, case: str) -> None:
        # Given: an authentic structural cache reference with one counterfeit producer field
        document = _cache_report_document()
        request_document = _request_document()
        request_document["inputs"] = [dict(document["outputs"][1])]
        request = parse_request(rfc8785.dumps(cast(Any, request_document)))
        code, message = 4, "cache producer report is not a successful operation"
        if case == "status":
            document["status"] = "failed"
        elif case == "exit":
            document["exit_code"] = False
        elif case == "error":
            document["error"] = {"reason_code": "failed", "message": "failed"}
        elif case in ("verb", "provenance"):
            if case == "verb":
                document["verb"] = "backward"
            else:
                document["provenance"]["selftest"] = {}
            code, message = 2, "cache authority requires its successful original forward report"
        elif case == "roles":
            document["outputs"].pop(0)
            message = "cache producer artifact roles differ from its route"
        elif case == "target-pair":
            document["inputs"].append(_producer_reference("target"))
            message = "cache producer artifact roles differ from its route"
        elif case == "reset-dependency":
            document["inputs"].append(_producer_reference("last_reset_event"))
            code, message = 2, "forward producer last_reset_event requires parameter_state_report"
        elif case == "format":
            document["inputs"][0]["media_type"] = "wrong"
            code, message = 2, "forward producer tensor role has the wrong format"
        else:
            document["outputs"][1]["sha256"] = "0" * 64
            code, message = 2, "cache bytes are not the original producer output"
        # When: cache authority is joined to the caller-authenticated content reference
        # Then: the exact route/content failure precedes any live-state or numerical work
        with pytest.raises(RecordAdmissionError) as refusal:
            producer_records.cache_producer_records(request, document)
        _assert_wire_refusal(refusal.value, code, message)

    @pytest.mark.parametrize(
        "case", (pytest.param("snapshot", id="snapshot"), pytest.param("execution", id="execution"))
    )
    def should_refuse_stale_snapshot_or_execution_wire_assertions(self, case: str) -> None:
        # Given: the saved cache snapshot and independently supplied expected wire facts
        report = _cache_report_document()
        snapshot = report["provenance"]["snapshots"][0]
        expected = dict(snapshot)
        execution = {name: report[name] for name in ("requested_execution", "resolved_execution")}
        if case == "snapshot":
            expected["graph_decision_sha256"] = "0" * 64
        else:
            execution["resolved_execution"] = dict(report["resolved_execution"], device_id="other")
        # When: snapshot and execution identities are joined as exact canonical records
        # Then: either changed fact invalidates the original-cache association
        with pytest.raises(RecordAdmissionError) as refusal:
            producer_records.require_cache_snapshot_join(snapshot, expected, report, execution)
        _assert_wire_refusal(
            refusal.value,
            2,
            "cache snapshot is stale or belongs to another producer, build, route or payload",
        )

    @pytest.mark.parametrize(
        "case",
        (
            pytest.param("status", id="status"),
            pytest.param("verb", id="verb"),
            pytest.param("input-role", id="input-role"),
            pytest.param("output-format", id="output-format"),
            pytest.param("reset-dependency", id="reset-dependency"),
            pytest.param("parameter-content", id="parameter-content"),
            pytest.param("gradient-content", id="gradient-content"),
        ),
    )
    def should_refuse_gradient_route_or_content_substitution(self, case: str) -> None:
        # Given: a native backward wire producer and the current parameter/gradient references
        report = _producer_report_document("backward")
        request_document = _request_document()
        request_document["inputs"] = [dict(report["inputs"][0]), dict(report["outputs"][1])]
        request = parse_request(rfc8785.dumps(cast(Any, request_document)))
        code, message = 2, "gradient producer artifacts differ from current parameters or gradients"
        if case == "status":
            report["status"] = "failed"
            code, message = 4, "gradient authority requires a successful producer"
        elif case == "verb":
            report["verb"] = "forward"
            message = "gradient authority requires a native backward producer"
        elif case == "input-role":
            report["inputs"].pop()
            code, message = 4, "gradient producer artifact roles differ from its route"
        elif case == "output-format":
            report["outputs"][0]["media_type"] = "wrong"
            message = "gradient producer roles or formats differ from its implemented route"
        elif case == "reset-dependency":
            report["inputs"].append(_producer_reference("last_reset_event"))
            message = "backward producer last_reset_event requires parameter_state_report"
        else:
            report["inputs" if case == "parameter-content" else "outputs"][
                0 if case == "parameter-content" else 1
            ]["sha256"] = "0" * 64
        # When: the selected backward route is joined to current content
        # Then: neither a different gradient nor an unrelated route can supply authority
        with pytest.raises(RecordAdmissionError) as refusal:
            update_records.gradient_producer_inputs(request, report)
        _assert_wire_refusal(refusal.value, code, message)

    @pytest.mark.parametrize(
        "case",
        (
            pytest.param("steps", id="steps"),
            pytest.param("selftest", id="selftest"),
            pytest.param("update", id="update"),
            pytest.param("configuration", id="configuration"),
            pytest.param("generation", id="generation"),
        ),
    )
    def should_refuse_unrelated_gradient_provenance(self, case: str) -> None:
        # Given: an ordinary backward receipt, or a train-step with a different incoming generation
        report = (
            _update_report_document()
            if case == "generation"
            else _producer_report_document("backward")
        )
        message = "ordinary gradient producer has unrelated provenance"
        if case in ("steps", "selftest"):
            report["provenance"]["train_steps" if case == "steps" else "selftest"] = (
                [1] if case == "steps" else {}
            )
        elif case in ("update", "configuration"):
            report["provenance"][
                "update_evidence" if case == "update" else "source_state_configuration_sha256"
            ] = {}
            message = "backward gradient producer cannot carry optimizer evidence"
        else:
            message = "gradient snapshot differs from its incoming optimizer generation"
        # When: the native gradient provenance is joined to the incoming generation
        # Then: unrelated selftest/update/step evidence cannot authorize the gradient
        with pytest.raises(RecordAdmissionError) as refusal:
            update_records.require_gradient_provenance(report, "0" * 64)
        _assert_wire_refusal(refusal.value, 2, message)
