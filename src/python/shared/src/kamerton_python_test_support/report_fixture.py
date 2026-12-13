"""Retained exact-byte ordinary report fixture; no engine evidence or numerical generation."""

from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    freeze_protocol_json_object,
)
from kamerton_canonical.runner.protocol.request_records import RequestedExecution


def deferred_execution() -> RequestedExecution:
    return RequestedExecution(
        engine_id="deferred",
        backend_id="deferred",
        provider_id="deferred",
        configuration_id="deferred",
        target_id="deferred",
        device_id="deferred",
        master_dtype="deferred",
        compute_dtype="deferred",
        accumulation_dtype="deferred",
        storage_dtype="deferred",
        materialization_permission="deferred",
    )


def known_report(request_sha256: str) -> EngineReport:
    execution = deferred_execution()
    return EngineReport(
        contract_id="kamerton:engine_protocol:1.0",
        request_id="request-1",
        request_sha256=request_sha256,
        verb="selftest",
        status="success",
        exit_code=0,
        requested_execution=execution,
        resolved_execution=execution,
        inputs=(),
        outputs=(),
        refusal=None,
        error=None,
        capabilities=None,
        provenance=freeze_protocol_json_object({"z": "€", "a": 1.0}),
    )


def execution_bytes() -> bytes:
    return (
        b'{"accumulation_dtype":"deferred","backend_id":"deferred",'
        b'"compute_dtype":"deferred","configuration_id":"deferred",'
        b'"device_id":"deferred","engine_id":"deferred",'
        b'"master_dtype":"deferred",'
        b'"materialization_permission":"deferred","provider_id":"deferred",'
        b'"storage_dtype":"deferred","target_id":"deferred"}'
    )


def known_report_bytes(request_sha256: str) -> bytes:
    execution = execution_bytes()
    return (
        b'{"capabilities":null,"contract_id":"kamerton:engine_protocol:1.0",'
        b'"error":null,"exit_code":0,"inputs":[],"outputs":[],'
        b'"provenance":{"a":1,"z":"\xe2\x82\xac"},"refusal":null,'
        b'"request_id":"request-1","request_sha256":"'
        + request_sha256.encode("ascii")
        + b'","requested_execution":'
        + execution
        + b',"resolved_execution":'
        + execution
        + b',"status":"success","verb":"selftest"}'
    )
