"""Truthful CPU snapshot projection into the existing capability report/evidence contract."""

from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.cpu_capability_query import (
    CpuCapabilityQuery,
    cpu_json,
    cpu_quote,
    cpu_text,
    cpu_repeatability,
    cpu_residency,
    cpu_source_type_present,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _usage,
    _unimplemented,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    _relative_path,
)
from kamerton_mojo.runner.types import ArtifactReference


def _cpu_argv(query: CpuCapabilityQuery) raises OperationFailure -> String:
    var value = String("[")
    for index in range(len(query.producer_argv)):
        if index != 0:
            value += ","
        value += cpu_quote(query.producer_argv[index])
    return value + "]"


def _cpu_key_fields(
    query: CpuCapabilityQuery,
) raises OperationFailure -> String:
    var key = cpu_text(query.device_key)
    return String(key[byte = 1 : key.byte_length() - 1])


def _cpu_dtype_rows(
    query: CpuCapabilityQuery,
) raises OperationFailure -> String:
    var value = String("[")
    for dtype in [String("bf16"), "fp32"]:
        if dtype == "fp32":
            value += ","
        value += (
            '{"dtype":'
            + cpu_quote(dtype)
            + ',"library_accelerated":"not_claimed",'
            + '"native_matrix_core_on_this_device":"not_claimed","type_present":'
            + ("true" if cpu_source_type_present(query, dtype) else "false")
            + "}"
        )
    return value + "]"


def _cpu_query_rows(
    query: CpuCapabilityQuery,
) raises OperationFailure -> String:
    var value = String("[")
    for dtype in [String("bf16"), "fp32"]:
        for kind in [
            String("library_accelerated"),
            "native_matrix_core_on_this_device",
            "type_present",
        ]:
            if value != "[":
                value += ","
            var identity = (
                "mojo.cpu_scalar.project_owned_scalar." + dtype + "." + kind
            )
            value += '{"dtype":' + cpu_quote(dtype)
            if kind != "type_present":
                value += ',"missing_proof":"cpu_scalar_emitted_hardware_witness_unavailable"'
            value += ',"predicate_id":' + cpu_quote(identity)
            value += ',"predicate_kind":' + cpu_quote(kind)
            value += ',"predicate_value":'
            value += (
                "true" if cpu_source_type_present(query, dtype) else "false"
            ) if kind == "type_present" else '"not_claimed"'
            value += (
                ',"query_id":'
                + cpu_quote("mojo_cpu_snapshot." + dtype + "." + kind)
                + "}"
            )
    return (
        value
        + ',{"dtype":null,"predicate_id":"mojo.cpu_scalar.project_owned_scalar.target_identity_observed",'
        + '"predicate_kind":"target_identity_observed","predicate_value":true,'
        + '"query_id":"posix_gethostname_current_process"}]'
    )


def _cpu_topology_queries(
    query: CpuCapabilityQuery,
) raises OperationFailure -> String:
    # Non-exposure is the actual CPU snapshot API's answer, not a claim that
    # hardware lacks these features. No absent value becomes a zero or false.
    if query.snapshot.runtime_topology_exposed():
        raise _unimplemented("cpu_exposed_topology_projection_not_implemented")
    var value = String("[")
    for slot in [
        String("compute_unit_count"),
        "wave_width",
        "shared_memory_size",
        "cache_hierarchy.l1.capacity",
        "cache_hierarchy.l1.line_size",
        "cache_hierarchy.l2.capacity",
        "cache_hierarchy.l2.line_size",
        "cache_hierarchy.llc.capacity",
        "cache_hierarchy.llc.line_size",
    ]:
        if value != "[":
            value += ","
        value += (
            '{"query_id":"mojo_cpu_snapshot_topology_exposure",'
            + '"reason_code":"cpu_snapshot_topology_not_exposed",'
            + '"runtime_topology_exposed":false,"slot_identifier":'
            + cpu_quote(slot)
            + ',"slot_state":"not_exposed"}'
        )
    return value + "]"


def encode_cpu_capability_evidence(
    query: CpuCapabilityQuery,
) raises OperationFailure -> List[UInt8]:
    return canonical(
        cpu_json(
            '{"device_key":'
            + cpu_text(query.device_key)
            + ',"producer_argv":'
            + _cpu_argv(query)
            + ',"producer_identity_sha256":'
            + cpu_quote(query.producer_sha256)
            + ',"queries":'
            + _cpu_query_rows(query)
            + ',"repeatability":'
            + cpu_repeatability(query)
            + ',"resident_forward_sequence":'
            + cpu_residency(query, True)
            + ',"selftest_fixture_roster_sha256":'
            + cpu_quote(query.roster_sha256)
            + ',"topology_queries":'
            + _cpu_topology_queries(query)
            + ',"training_state_residency":'
            + cpu_residency(query, False)
            + "}"
        )
    )


def _cpu_reference(
    query: CpuCapabilityQuery,
    artifact: ArtifactReference,
    pointer: String,
    question: String,
) raises OperationFailure -> String:
    return (
        '{"evidence_byte_count":'
        + cpu_quote(artifact.byte_count())
        + ',"evidence_json_pointer":'
        + cpu_quote(pointer)
        + ',"evidence_media_type":'
        + cpu_quote(artifact.media_type())
        + ',"evidence_path":'
        + cpu_quote(artifact.path())
        + ',"evidence_sha256":'
        + cpu_quote(artifact.sha256())
        + ',"executed_device_identity":'
        + cpu_text(query.device_key)
        + ',"producer_argv":'
        + _cpu_argv(query)
        + ',"producer_exit_code":0,"producer_identity_sha256":'
        + cpu_quote(query.producer_sha256)
        + ',"provenance_class":"runtime_query","query_id":'
        + cpu_quote(question)
        + "}"
    )


def _cpu_topology_slot(
    query: CpuCapabilityQuery, artifact: ArtifactReference, index: Int
) raises OperationFailure -> String:
    return (
        '{"non_exposure_evidence":'
        + _cpu_reference(
            query,
            artifact,
            "/topology_queries/" + String(index) + "/slot_state",
            "mojo_cpu_snapshot_topology_exposure",
        )
        + ',"reason_code":"cpu_snapshot_topology_not_exposed","slot_state":"not_exposed"}'
    )


def _cpu_topology(
    query: CpuCapabilityQuery, artifact: ArtifactReference
) raises OperationFailure -> String:
    var value = '{"compute_unit_count":' + _cpu_topology_slot(
        query, artifact, 0
    )
    value += ',"wave_width":' + _cpu_topology_slot(query, artifact, 1)
    value += ',"shared_memory_size":' + _cpu_topology_slot(query, artifact, 2)
    value += ',"cache_hierarchy":{'
    var index = 3
    for level in [String("l1"), "l2", "llc"]:
        if index != 3:
            value += ","
        value += (
            cpu_quote(level)
            + ':{"capacity":'
            + _cpu_topology_slot(query, artifact, index)
        )
        value += (
            ',"line_size":'
            + _cpu_topology_slot(query, artifact, index + 1)
            + "}"
        )
        index += 2
    return value + "}}"


def _cpu_predicate_rows(
    query: CpuCapabilityQuery,
    artifact: ArtifactReference,
    retained_bytes: List[UInt8],
) raises OperationFailure -> String:
    var rows = array(field(_json_value(retained_bytes), "queries"))
    var value = String("[")
    for index in range(len(rows)):
        if index != 0:
            value += ","
        var answer = cpu_text(field(rows[index], "predicate_value"))
        value += "{" + _cpu_key_fields(query) + ',"evidence_reference":'
        if answer == '"not_claimed"':
            value += 'null,"missing_proof":' + cpu_text(
                field(rows[index], "missing_proof")
            )
        else:
            value += _cpu_reference(
                query,
                artifact,
                "/queries/" + String(index) + "/predicate_value",
                text(field(rows[index], "query_id")),
            )
        value += ',"predicate_id":' + cpu_text(
            field(rows[index], "predicate_id")
        )
        value += ',"predicate_value":' + answer + "}"
    return value + "]"


def encode_cpu_capabilities(
    query: CpuCapabilityQuery,
    artifact: ArtifactReference,
    retained_bytes: List[UInt8],
) raises OperationFailure -> List[UInt8]:
    if (
        artifact.name() != "capability_evidence"
        or artifact.contract_id() != "kamerton:engine_protocol:1.0"
        or artifact.media_type() != "application/json"
        or not _relative_path(artifact.path())
        or artifact.byte_count() != String(len(retained_bytes))
        or artifact.sha256() != _digest(retained_bytes)
        or retained_bytes != encode_cpu_capability_evidence(query)
    ):
        raise _usage("cpu_capability_retained_evidence_differs")
    return canonical(
        cpu_json(
            '{"device_rows":[{'
            + _cpu_key_fields(query)
            + ',"dtype_capabilities":'
            + _cpu_dtype_rows(query)
            + ',"instruction_routes":[],"topology":'
            + _cpu_topology(query, artifact)
            + '}],"dtype_denominator_id":"kamerton:engine_protocol:1.0",'
            + '"predicate_rows":'
            + _cpu_predicate_rows(query, artifact, retained_bytes)
            + ',"repeatability":'
            + cpu_repeatability(query)
            + ',"resident_forward_sequence":'
            + cpu_residency(query, True)
            + ',"selftest_fixture_roster_sha256":'
            + cpu_quote(query.roster_sha256)
            + ',"training_state_residency":'
            + cpu_residency(query, False)
            + "}"
        )
    )
