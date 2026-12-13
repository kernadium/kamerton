"""Prepared MAX result assembly; installation remains separate.

All booleans and references come from the retained complete assessment. No
missing proof is coerced to a boolean; not_claimed has a named reason and null proof.
instruction route is claimed by this binding: a true native-matrix predicate
requires a separate actual emitted-path join and cannot pass this encoder.
"""

from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
    _private_max_repeatability_bytes,
)
from kamerton_mojo.runner.capability.max_gpu_query_evidence import (
    _append_bytes,
    _append_max_capability_answer,
    private_max_predicate_evidence_reference,
)
from kamerton_mojo.runner.capability.max_gpu_topology_evidence import (
    private_max_topology_result,
    require_private_max_complete_artifact,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.types import ArtifactReference, RunnerJsonValue


def _private_max_dtype_rows(
    binding: PrivateMaxGpuQueryBinding,
) raises OperationFailure -> RunnerJsonValue:
    binding.require_complete_observations()
    var bytes = List[UInt8]()
    _append_ascii(bytes, "[")
    for dtype_index in range(2):
        if dtype_index != 0:
            _append_ascii(bytes, ",")
        var dtypes: List[String] = ["bf16", "fp32"]
        _append_ascii(bytes, '{"dtype":')
        _append_json_string(bytes, dtypes[dtype_index])
        for kind_index in range(3):
            ref query = binding.queries[dtype_index * 3 + kind_index]
            var observed = query.value()
            if (
                query.registration.kind == "native_matrix_core_on_this_device"
                and Bool(observed)
                and observed.value()
            ):
                raise _unimplemented("max_native_matrix_emitted_path_required")
            _append_ascii(bytes, ",")
            _append_json_string(bytes, query.registration.kind)
            _append_ascii(bytes, ":")
            _append_max_capability_answer(bytes, query)
        _append_ascii(bytes, "}")
    _append_ascii(bytes, "]")
    return _json_value(bytes)


def _append_device_key_fields(
    mut bytes: List[UInt8], binding: PrivateMaxGpuQueryBinding
) raises OperationFailure:
    var key = canonical(binding.device_key)
    # Remove only the outer braces of the authenticated closed five-field key.
    for index in range(1, len(key) - 1):
        bytes.append(key[index])


def _private_max_predicate_rows(
    binding: PrivateMaxGpuQueryBinding, artifact: ArtifactReference
) raises OperationFailure -> RunnerJsonValue:
    var bytes = List[UInt8]()
    _append_ascii(bytes, "[")
    for index in range(7):
        if index != 0:
            _append_ascii(bytes, ",")
        var registration = (
            binding.target_registration if index
            == 6 else binding.queries[index].registration
        )
        var value = Optional(True)
        if index != 6:
            value = binding.queries[index].value()
        _append_ascii(bytes, "{")
        _append_device_key_fields(bytes, binding)
        _append_ascii(bytes, ',"evidence_reference":')
        if value:
            _append_bytes(
                bytes,
                canonical(
                    private_max_predicate_evidence_reference(
                        binding, index, artifact
                    )
                ),
            )
        else:
            _append_ascii(bytes, 'null,"missing_proof":')
            _append_json_string(bytes, binding.queries[index].missing_proof())
        _append_ascii(bytes, ',"predicate_id":')
        _append_json_string(bytes, registration.predicate_id)
        _append_ascii(bytes, ',"predicate_value":')
        if index == 6:
            _append_ascii(bytes, "true")
        else:
            _append_max_capability_answer(bytes, binding.queries[index])
        _append_ascii(bytes, "}")
    _append_ascii(bytes, "]")
    return _json_value(bytes)


def encode_private_max_capabilities_result(
    binding: PrivateMaxGpuQueryBinding,
    artifact: ArtifactReference,
    retained_bytes: List[UInt8],
) raises OperationFailure -> List[UInt8]:
    require_private_max_complete_artifact(binding, artifact, retained_bytes)
    var dtype_rows = _private_max_dtype_rows(binding)
    var topology = private_max_topology_result(
        binding, artifact, retained_bytes
    )
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"device_rows":[{')
    _append_device_key_fields(bytes, binding)
    _append_ascii(bytes, ',"dtype_capabilities":')
    _append_bytes(bytes, canonical(dtype_rows))
    _append_ascii(bytes, ',"instruction_routes":[],"topology":')
    _append_bytes(bytes, canonical(topology))
    _append_ascii(
        bytes,
        '}],"dtype_denominator_id":"kamerton:engine_protocol:1.0","predicate_rows":',
    )
    _append_bytes(
        bytes, canonical(_private_max_predicate_rows(binding, artifact))
    )
    _append_ascii(bytes, ',"selftest_fixture_roster_sha256":')
    _append_json_string(bytes, binding.full_roster_sha256)
    _append_ascii(bytes, ',"repeatability":')
    _append_bytes(
        bytes,
        _private_max_repeatability_bytes(
            binding.training_state_residency_bytes
        ),
    )
    _append_ascii(bytes, ',"resident_forward_sequence":')
    _append_bytes(bytes, binding.training_state_residency_bytes)
    _append_ascii(bytes, ',"training_state_residency":')
    _append_bytes(bytes, binding.training_state_residency_bytes)
    _append_ascii(bytes, "}")
    return canonical(_json_value(bytes))
