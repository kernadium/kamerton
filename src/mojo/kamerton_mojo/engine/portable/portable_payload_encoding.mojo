"""Engine-core serialization for explicit MAX cache/checkpoint payload ports."""

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine.portable.portable_cache_validation import (
    _cache_budget,
    validate_activation_cache_payload,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
    _tensor_pack_records,
)
from kamerton_mojo.engine.state import EngineStateArtifact, _parameter_plan
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    write_tensor_pack,
    hash_tensor_pack,
)


def encode_portable_checkpoint_payload(
    records: List[PortableTensorPayload],
) raises -> Tuple[List[UInt8], String]:
    var decoded = _tensor_pack_records(records)
    try:
        var pack = write_tensor_pack(
            decoded,
            ResourceBudget(UInt64(Int32.MAX), UInt32.MAX, UInt64(Int32.MAX)),
        )
        var digest = hash_tensor_pack(pack)
        return (pack^, digest)
    except error:
        raise Error(error.identifier())


def encode_portable_max_cache_payload(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    execution: ExecutionConfiguration,
    records: List[PortableTensorPayload],
    parameter_generation_id: String,
    parameter_fingerprint_sha256: String,
) raises -> List[UInt8]:
    var width = max(
        UInt64(model.input_width()),
        max(
            UInt64(model.model_width()),
            max(
                UInt64(model.intermediate_width()), UInt64(model.output_width())
            ),
        ),
    )
    var budget: ResourceBudget
    try:
        budget = _cache_budget(
            _parameter_plan(model), workload, UInt64(model.block_count()), width
        )
    except _:
        raise Error("max_cache:budget_invalid")
    var bytes: List[UInt8]
    var digest: String
    var decoded: List[TensorRecord]
    try:
        decoded = _tensor_pack_records(records)
    except _:
        raise Error("max_cache:payload_encoding_failed")
    try:
        bytes = write_tensor_pack(decoded, budget)
        digest = hash_tensor_pack(bytes)
    except _:
        raise Error("max_cache:payload_encoding_failed")
    # Preserve the existing independent role/shape/dtype/finite/budget checks.
    try:
        var artifact = EngineStateArtifact(
            UInt64(len(bytes)),
            digest,
            parameter_generation_id,
            parameter_fingerprint_sha256,
        )
        _ = validate_activation_cache_payload(
            model, workload, execution, bytes, artifact
        )
    except error:
        raise Error("max_cache:" + error.identifier())
    return bytes^
