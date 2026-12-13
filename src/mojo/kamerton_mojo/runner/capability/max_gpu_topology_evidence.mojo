"""Nine closed topology slots over complete independent engine facts.

Unknown facts cannot be serialized into a public-shaped result. Non-exposure
requires an actual engine observation, not absence of an attribute in a manual.
"""

from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    validate_max_gpu_topology,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityQueryError,
)
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
)
from kamerton_mojo.runner.capability.max_gpu_query_evidence import (
    _append_bytes,
    encode_private_max_gpu_query_evidence,
    private_max_runtime_evidence_reference,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    _relative_path,
)
from kamerton_mojo.runner.types import ArtifactReference, RunnerJsonValue


def _require_topology(
    binding: PrivateMaxGpuQueryBinding,
) raises OperationFailure:
    try:
        validate_max_gpu_topology(binding.topology, True)
    except error:
        if error == MaxGpuCapabilityQueryError.observation_unavailable:
            raise _unimplemented("max_topology_observation_unavailable")
        raise _usage("max_topology_observation_invalid")


def _topology_query_values(
    binding: PrivateMaxGpuQueryBinding,
) raises OperationFailure -> RunnerJsonValue:
    _require_topology(binding)
    var bytes = List[UInt8]()
    _append_ascii(bytes, "[")
    for index in range(9):
        if index != 0:
            _append_ascii(bytes, ",")
        ref fact = binding.topology[index]
        _append_ascii(bytes, '{"observation_scope":')
        _append_json_string(bytes, fact.observation_scope)
        _append_ascii(bytes, ',"query_id":')
        _append_json_string(bytes, fact.query_identifier)
        _append_ascii(bytes, ',"slot_identifier":')
        _append_json_string(bytes, fact.slot_identifier)
        if fact.non_exposure_reason:
            _append_ascii(bytes, ',"reason_code":')
            _append_json_string(bytes, fact.non_exposure_reason.value())
            _append_ascii(bytes, ',"slot_state":"not_exposed"}')
        else:
            _append_ascii(bytes, ',"slot_state":"reported","value":')
            if fact.scalar:
                _append_json_string(bytes, String(fact.scalar.value()))
            else:
                _append_ascii(bytes, '{"bytes_per_instance":')
                _append_json_string(
                    bytes, String(fact.bytes_per_instance.value())
                )
                _append_ascii(bytes, ',"instance_count":')
                _append_json_string(bytes, String(fact.instance_count.value()))
                _append_ascii(bytes, ',"sharing_scope_id":')
                _append_json_string(bytes, fact.sharing_scope_id.value())
                _append_ascii(bytes, "}")
            _append_ascii(bytes, "}")
    _append_ascii(bytes, "]")
    return _json_value(bytes)


def encode_private_max_gpu_complete_evidence(
    binding: PrivateMaxGpuQueryBinding,
) raises OperationFailure -> List[UInt8]:
    var bytes = encode_private_max_gpu_query_evidence(binding)
    _ = bytes.pop()
    _append_ascii(bytes, ',"topology_queries":')
    _append_bytes(bytes, canonical(_topology_query_values(binding)))
    _append_ascii(bytes, "}")
    return canonical(_json_value(bytes))


def require_private_max_complete_artifact(
    binding: PrivateMaxGpuQueryBinding,
    artifact: ArtifactReference,
    retained_bytes: List[UInt8],
) raises OperationFailure:
    if (
        artifact.name() != "capability_evidence"
        or artifact.contract_id() != "kamerton:engine_protocol:1.0"
        or artifact.media_type() != "application/json"
        or not _relative_path(artifact.path())
        or artifact.byte_count() != String(len(retained_bytes))
        or artifact.sha256() != _digest(retained_bytes)
        or retained_bytes != encode_private_max_gpu_complete_evidence(binding)
    ):
        raise _usage("max_complete_evidence_identity_mismatch")


def _topology_slot(
    binding: PrivateMaxGpuQueryBinding, index: Int, artifact: ArtifactReference
) raises OperationFailure -> RunnerJsonValue:
    var values = _topology_query_values(binding)
    ref fact = binding.topology[index]
    var pointer = "/topology_queries/" + String(index)
    var bytes = List[UInt8]()
    if fact.non_exposure_reason:
        _append_ascii(bytes, '{"non_exposure_evidence":')
        _append_bytes(
            bytes,
            canonical(
                private_max_runtime_evidence_reference(
                    binding,
                    fact.query_identifier,
                    pointer + "/slot_state",
                    artifact,
                )
            ),
        )
        _append_ascii(bytes, ',"reason_code":')
        _append_json_string(bytes, fact.non_exposure_reason.value())
        _append_ascii(bytes, ',"slot_state":"not_exposed"}')
    else:
        _append_ascii(bytes, '{"provenance":')
        _append_bytes(
            bytes,
            canonical(
                private_max_runtime_evidence_reference(
                    binding, fact.query_identifier, pointer + "/value", artifact
                )
            ),
        )
        _append_ascii(bytes, ',"slot_state":"reported","value":')
        var rows = array(values)
        _append_bytes(bytes, canonical(field(rows[index], "value")))
        _append_ascii(bytes, "}")
    return _json_value(bytes)


def private_max_topology_result(
    binding: PrivateMaxGpuQueryBinding,
    artifact: ArtifactReference,
    retained_bytes: List[UInt8],
) raises OperationFailure -> RunnerJsonValue:
    require_private_max_complete_artifact(binding, artifact, retained_bytes)
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"cache_hierarchy":{')
    for level in range(3):
        if level != 0:
            _append_ascii(bytes, ",")
        var names: List[String] = ["l1", "l2", "llc"]
        _append_json_string(bytes, names[level])
        _append_ascii(bytes, ':{"capacity":')
        _append_bytes(
            bytes, canonical(_topology_slot(binding, 3 + level * 2, artifact))
        )
        _append_ascii(bytes, ',"line_size":')
        _append_bytes(
            bytes, canonical(_topology_slot(binding, 4 + level * 2, artifact))
        )
        _append_ascii(bytes, "}")
    _append_ascii(bytes, '},"compute_unit_count":')
    _append_bytes(bytes, canonical(_topology_slot(binding, 0, artifact)))
    _append_ascii(bytes, ',"shared_memory_size":')
    _append_bytes(bytes, canonical(_topology_slot(binding, 2, artifact)))
    _append_ascii(bytes, ',"wave_width":')
    _append_bytes(bytes, canonical(_topology_slot(binding, 1, artifact)))
    _append_ascii(bytes, "}")
    return _json_value(bytes)
