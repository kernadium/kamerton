"""Private query artifact/reference framing, never public capability admission.

Unknown outcomes disclose not_claimed and their missing proof, never false.
Callers still owe actual runtime observations for booleans,
regular retained file publication and source/producer verification. These pure
joins cannot create selected registration or an accepted capabilities result.
"""

from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
    _append_json_string_array,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuBoundRuntimeQuery,
    PrivateMaxGpuQueryBinding,
    _private_max_repeatability_bytes,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical, field
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    _relative_path,
)
from kamerton_mojo.runner.types import ArtifactReference, RunnerJsonValue
from kamerton_mojo.runner.capability.max_gpu_cache_evidence import (
    encode_private_max_cache_observation,
)


def _append_bytes(mut output: List[UInt8], bytes: List[UInt8]):
    for byte in bytes:
        output.append(byte)


def _append_query(
    mut output: List[UInt8], query: PrivateMaxGpuBoundRuntimeQuery
) raises OperationFailure:
    var value = query.value()
    _append_ascii(output, '{"detail_identifier":')
    _append_json_string(output, query.observation.detail_identifier)
    _append_ascii(output, ',"dtype":')
    _append_json_string(output, query.observation.dtype)
    if not value:
        _append_ascii(output, ',"missing_proof":')
        _append_json_string(output, query.missing_proof())
    _append_ascii(output, ',"predicate_id":')
    _append_json_string(output, query.registration.predicate_id)
    _append_ascii(output, ',"predicate_kind":')
    _append_json_string(output, query.observation.predicate_kind)
    _append_ascii(output, ',"predicate_value":')
    _append_max_capability_answer(output, query)
    _append_ascii(output, ',"query_id":')
    _append_json_string(output, query.registration.query_id)
    _append_ascii(output, ',"query_operation_id":')
    _append_json_string(output, query.observation.query_identifier)
    _append_ascii(output, "}")


def _append_max_capability_answer(
    mut output: List[UInt8], query: PrivateMaxGpuBoundRuntimeQuery
) raises OperationFailure:
    var value = query.value()
    if value:
        _append_ascii(output, "true" if value.value() else "false")
    else:
        _ = query.missing_proof()
        _append_json_string(output, "not_claimed")


def _max_query_publication_status(selected_registration: Bool) -> String:
    # This describes the authenticated catalog binding, not runtime qualification.
    return "selected" if selected_registration else "unselected"


def encode_private_max_gpu_query_evidence(
    binding: PrivateMaxGpuQueryBinding,
) raises OperationFailure -> List[UInt8]:
    binding.require_complete_observations()
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"cache_query":')
    _append_bytes(
        bytes,
        canonical(
            encode_private_max_cache_observation(binding.facts.cache_query)
        ),
    )
    _append_ascii(bytes, ',"device_key":')
    _append_bytes(bytes, canonical(binding.device_key))
    _append_ascii(bytes, ',"producer_argv":')
    _append_json_string_array(bytes, binding.producer_argv)
    _append_ascii(bytes, ',"producer_identity":')
    _append_bytes(bytes, binding.producer_bytes)
    _append_ascii(bytes, ',"producer_identity_sha256":')
    _append_json_string(bytes, binding.producer_sha256)
    _append_ascii(bytes, ',"publication_status":')
    _append_json_string(
        bytes, _max_query_publication_status(binding.selected_registration)
    )
    _append_ascii(bytes, ',"queries":[')
    for index in range(6):
        if index != 0:
            _append_ascii(bytes, ",")
        _append_query(bytes, binding.queries[index])
    _append_ascii(
        bytes,
        ',{"detail_identifier":"max_retained_owner_raw_tuple_observed","dtype":null,"predicate_id":',
    )
    _append_json_string(bytes, binding.target_registration.predicate_id)
    _append_ascii(
        bytes,
        ',"predicate_kind":"target_identity_observed","predicate_value":true,"query_id":',
    )
    _append_json_string(bytes, binding.target_registration.query_id)
    _append_ascii(
        bytes,
        ',"query_operation_id":"max_retained_context_identity_after_query_v1"}],"repeatability":',
    )
    _append_bytes(
        bytes,
        _private_max_repeatability_bytes(
            binding.training_state_residency_bytes
        ),
    )
    # Both declared routes use the ordinary retained prediction owner. This is
    # an implementation declaration, not a speed, repeatability or ISA verdict.
    _append_ascii(bytes, ',"resident_forward_sequence":')
    _append_bytes(bytes, binding.training_state_residency_bytes)
    _append_ascii(
        bytes,
        ',"schema":"kamerton.mojo_max_query/v1","selftest_fixture_roster_sha256":',
    )
    _append_json_string(bytes, binding.full_roster_sha256)
    _append_ascii(bytes, ',"training_state_residency":')
    _append_bytes(bytes, binding.training_state_residency_bytes)
    _append_ascii(bytes, "}")
    return bytes^


def prospective_private_max_gpu_evidence_reference(
    binding: PrivateMaxGpuQueryBinding,
    index: Int,
    artifact: ArtifactReference,
    retained_bytes: List[UInt8],
) raises OperationFailure -> RunnerJsonValue:
    if (
        index < 0
        or index > 6
        or artifact.name() != "capability_evidence"
        or artifact.contract_id() != "kamerton:engine_protocol:1.0"
        or artifact.media_type() != "application/json"
        or not _relative_path(artifact.path())
        or artifact.byte_count() != String(len(retained_bytes))
        or artifact.sha256() != _digest(retained_bytes)
        or retained_bytes != encode_private_max_gpu_query_evidence(binding)
    ):
        raise _usage("max_query_retained_evidence_identity_mismatch")
    return private_max_predicate_evidence_reference(binding, index, artifact)


def private_max_predicate_evidence_reference(
    binding: PrivateMaxGpuQueryBinding,
    index: Int,
    artifact: ArtifactReference,
) raises OperationFailure -> RunnerJsonValue:
    if index != 6 and not binding.queries[index].value():
        raise _usage("max_not_claimed_has_no_proving_evidence_reference")
    var registration = (
        binding.target_registration if index
        == 6 else binding.queries[index].registration
    )
    var pointer = "/queries/" + String(index) + "/predicate_value"
    if registration.evaluation_classification() == "compile_target":
        var observed = binding.queries[index].value()
        if not observed:
            raise _unimplemented("max_compiled_route_observation_unavailable")
        var bytes = _private_max_evidence_reference_prefix(
            binding, pointer, artifact, "compile_target"
        )
        _append_ascii(bytes, ',"capability_predicate":{"predicate_id":')
        _append_json_string(bytes, registration.predicate_id)
        _append_ascii(bytes, ',"predicate_value":')
        _append_ascii(bytes, "true" if observed.value() else "false")
        _append_ascii(bytes, '},"target_identity":')
        _append_bytes(
            bytes, canonical(field(binding.device_key, "target_identity"))
        )
        _append_ascii(bytes, "}")
        return _json_value(bytes)
    var query_id = (
        binding.target_registration.query_id if index
        == 6 else binding.queries[index].registration.query_id
    )
    return private_max_runtime_evidence_reference(
        binding,
        query_id,
        pointer,
        artifact,
    )


def private_max_runtime_evidence_reference(
    binding: PrivateMaxGpuQueryBinding,
    query_id: String,
    pointer: String,
    artifact: ArtifactReference,
) raises OperationFailure -> RunnerJsonValue:
    # The enclosing evidence encoder authenticates the entire retained artifact;
    # this helper only frames the exact existing runtime-query reference delta.
    var bytes = _private_max_evidence_reference_prefix(
        binding, pointer, artifact, "runtime_query"
    )
    _append_ascii(bytes, ',"executed_device_identity":')
    _append_bytes(bytes, canonical(binding.device_key))
    _append_ascii(bytes, ',"query_id":')
    _append_json_string(bytes, query_id)
    _append_ascii(bytes, "}")
    return _json_value(bytes)


def _private_max_evidence_reference_prefix(
    binding: PrivateMaxGpuQueryBinding,
    pointer: String,
    artifact: ArtifactReference,
    provenance_class: String,
) raises OperationFailure -> List[UInt8]:
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"evidence_byte_count":')
    _append_json_string(bytes, artifact.byte_count())
    _append_ascii(bytes, ',"evidence_json_pointer":')
    _append_json_string(bytes, pointer)
    _append_ascii(
        bytes, ',"evidence_media_type":"application/json","evidence_path":'
    )
    _append_json_string(bytes, artifact.path())
    _append_ascii(bytes, ',"evidence_sha256":')
    _append_json_string(bytes, artifact.sha256())
    _append_ascii(bytes, ',"producer_argv":')
    _append_json_string_array(bytes, binding.producer_argv)
    _append_ascii(bytes, ',"producer_exit_code":0,"producer_identity_sha256":')
    _append_json_string(bytes, binding.producer_sha256)
    _append_ascii(bytes, ',"provenance_class":')
    _append_json_string(bytes, provenance_class)
    return bytes^
