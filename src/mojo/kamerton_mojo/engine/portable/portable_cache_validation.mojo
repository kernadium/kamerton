"""Engine-owned activation-cache TensorPack grammar and parameter validation."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    ParameterShapePlan,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.parameter_shapes import _block_name
from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.data_type.finite_values import (
    _validate_bfloat16_bits,
    _validate_binary32_bits,
)
from kamerton_mojo.engine.errors import EngineStateError
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.kernels.core.forward_kernels import round_fp32_to_bf16_bits
from kamerton_mojo.engine.state import (
    EngineStateArtifact,
    _checked_add,
    _checked_multiply,
    _descriptor,
    _map_tensorpack_error,
    _parameter_plan,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    read_tensor_pack,
)
from kamerton_mojo.tensorpack.tensor_view_projection import _view_from_record
from kamerton_mojo.tensorpack.wire import (
    _FILE_HEADER_BYTES,
    _PAYLOAD_ALIGNMENT,
    _RECORD_HEADER_BYTES,
)


def _cache_budget(
    plan: ParameterShapePlan,
    workload: WorkloadConfiguration,
    block_count: UInt64,
    maximum_width: UInt64,
) raises EngineStateError -> ResourceBudget:
    var count = _checked_add(
        UInt64(plan.descriptor_count()),
        _checked_add(6, _checked_multiply(7, block_count)),
    )
    if count > UInt64(UInt32.MAX):
        raise EngineStateError.state_resource_overflow
    var maximum_elements = _checked_multiply(
        UInt64(workload.batch_size()), maximum_width
    )
    var maximum_name_bytes = UInt64(
        len(
            String(
                "blocks.00000000.normalization.inverse_root_mean_square"
            ).as_bytes()
        )
    )
    for index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(index))
        var elements: UInt64
        try:
            elements = descriptor.shape().checked_element_count()
        except _:
            raise EngineStateError.parameter_inventory_mismatch
        maximum_elements = max(maximum_elements, elements)
        maximum_name_bytes = max(
            maximum_name_bytes,
            UInt64(
                len(descriptor.canonical_name().as_bytes())
                + len(String("parameters.").as_bytes())
            ),
        )
    var maximum_payload = _checked_multiply(maximum_elements, 4)
    var metadata = _checked_add(
        UInt64(_RECORD_HEADER_BYTES + 16 + _PAYLOAD_ALIGNMENT - 1),
        maximum_name_bytes,
    )
    return ResourceBudget(
        _checked_add(
            UInt64(_FILE_HEADER_BYTES),
            _checked_multiply(count, _checked_add(metadata, maximum_payload)),
        ),
        UInt32(count),
        _checked_multiply(count, maximum_payload),
    )


def _require_finite_view(view: TensorView) raises EngineStateError:
    var dtype = view.element_data_type().identifier()
    if dtype != "fp32" and dtype != "bf16":
        raise EngineStateError.parameter_inventory_mismatch
    var storage = view.storage_bits()
    for bits in storage:
        if dtype == "fp32":
            try:
                _validate_binary32_bits(UInt32(bits))
            except _:
                raise EngineStateError.non_finite
        else:
            try:
                _validate_bfloat16_bits(UInt16(bits))
            except _:
                raise EngineStateError.non_finite


@fieldwise_init
struct _CachePayloadRole(Movable):
    var name: String
    var dimensions: List[UInt64]
    var dtype: String


def _append_parameter_cache_payload_roles(
    plan: ParameterShapePlan,
    dtype: String,
    mut roles: List[_CachePayloadRole],
) raises EngineStateError:
    """Append exact canonical parameter cache roles before activation roles."""
    for index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(index))
        var dimensions: List[UInt64]
        try:
            dimensions = descriptor.shape().dimensions()
        except _:
            raise EngineStateError.parameter_inventory_mismatch
        roles.append(
            _CachePayloadRole(
                "parameters." + descriptor.canonical_name(), dimensions^, dtype
            )
        )


def _cache_payload_roles(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    execution: ExecutionConfiguration,
) raises EngineStateError -> List[_CachePayloadRole]:
    var plan = _parameter_plan(model)
    var roles = List[_CachePayloadRole]()
    var dtype = execution.storage_data_type().identifier()
    _append_parameter_cache_payload_roles(plan, dtype, roles)
    var batch = UInt64(workload.batch_size())
    var residual: List[UInt64] = [batch, UInt64(model.model_width())]
    var intermediate: List[UInt64] = [batch, UInt64(model.intermediate_width())]
    roles.append(
        _CachePayloadRole("input", [batch, UInt64(model.input_width())], dtype)
    )
    roles.append(_CachePayloadRole("input_projection", residual.copy(), dtype))
    for index in range(model.block_count()):
        var prefix: String
        try:
            prefix = _block_name(Int32(index), "normalization")
        except _:
            raise EngineStateError.parameter_inventory_mismatch
        roles.append(
            _CachePayloadRole(prefix + ".normalized", residual.copy(), dtype)
        )
        roles.append(
            _CachePayloadRole(prefix + ".mean_square", [batch], "fp32")
        )
        roles.append(
            _CachePayloadRole(
                prefix + ".inverse_root_mean_square", [batch], "fp32"
            )
        )
        for suffix in [
            "up_projection",
            "gate_projection",
            "gated_activation",
            "residual_stream",
        ]:
            try:
                prefix = _block_name(Int32(index), suffix)
            except _:
                raise EngineStateError.parameter_inventory_mismatch
            roles.append(
                _CachePayloadRole(
                    prefix,
                    residual.copy() if suffix
                    == "residual_stream" else intermediate.copy(),
                    dtype,
                )
            )
    roles.append(
        _CachePayloadRole(
            "final_normalization.normalized", residual.copy(), dtype
        )
    )
    roles.append(
        _CachePayloadRole("final_normalization.mean_square", [batch], "fp32")
    )
    roles.append(
        _CachePayloadRole(
            "final_normalization.inverse_root_mean_square", [batch], "fp32"
        )
    )
    roles.append(
        _CachePayloadRole(
            "output", [batch, UInt64(model.output_width())], dtype
        )
    )
    return roles^


def _activation_cache_budget(
    model: ModelConfiguration, workload: WorkloadConfiguration
) raises EngineStateError -> ResourceBudget:
    var plan = _parameter_plan(model)
    var maximum_width = max(
        UInt64(model.input_width()),
        max(
            UInt64(model.model_width()),
            max(
                UInt64(model.intermediate_width()), UInt64(model.output_width())
            ),
        ),
    )
    return _cache_budget(
        plan, workload, UInt64(model.block_count()), maximum_width
    )


def validate_activation_cache_payload(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    execution: ExecutionConfiguration,
    bytes: List[UInt8],
    artifact: EngineStateArtifact,
) raises EngineStateError -> List[TensorRecord]:
    """Read and validate the complete activation-cache grammar without forward replay."""
    if UInt64(len(bytes)) != artifact.byte_count():
        raise EngineStateError.state_byte_count_mismatch
    var budget = _activation_cache_budget(model, workload)
    var records: List[TensorRecord]
    try:
        records = read_tensor_pack(bytes, artifact.sha256(), budget).records()
    except error:
        raise _map_tensorpack_error(error)
    var roles = _cache_payload_roles(model, workload, execution)
    if len(records) != len(roles):
        raise EngineStateError.parameter_inventory_mismatch
    for role_index in range(len(roles)):
        var found = False
        for index in range(len(records)):
            if records[index].name() != roles[role_index].name:
                continue
            found = True
            if (
                records[index].element_data_type().identifier()
                != roles[role_index].dtype
                or records[index].shape() != roles[role_index].dimensions
            ):
                raise EngineStateError.parameter_inventory_mismatch
            var view: TensorView
            try:
                view = _view_from_record(records[index])
            except error:
                raise _map_tensorpack_error(error)
            _require_finite_view(view)
        if not found:
            raise EngineStateError.parameter_inventory_mismatch
    return records^


def _find_validated_record_view(
    records: List[TensorRecord], name: String
) raises EngineStateError -> TensorView:
    for index in range(len(records)):
        if records[index].name() == name:
            try:
                return _view_from_record(records[index])
            except error:
                raise _map_tensorpack_error(error)
    raise EngineStateError.parameter_inventory_mismatch


def validate_activation_cache_parameters(
    engine: InitializedEngine,
    execution: ExecutionConfiguration,
    records: List[TensorRecord],
) raises EngineStateError:
    """Verify cached compute parameters match the bound engine masters."""
    var dtype = execution.storage_data_type().identifier()
    if dtype != "fp32" and dtype != "bf16":
        raise EngineStateError.parameter_inventory_mismatch
    for index in range(Int(engine.parameter_count())):
        var name: String
        var master_bits: List[UInt64]
        try:
            name = engine.parameter_name_at(UInt64(index))
            master_bits = engine.parameter_storage_bits_at(UInt64(index))
        except _:
            raise EngineStateError.parameter_inventory_mismatch
        var actual = _find_validated_record_view(records, "parameters." + name)
        var actual_bits = actual.storage_bits()
        if len(actual_bits) != len(master_bits):
            raise EngineStateError.parameter_fingerprint_mismatch
        for elem in range(len(master_bits)):
            var expected_word = master_bits[elem]
            if dtype == "bf16":
                expected_word = UInt64(
                    round_fp32_to_bf16_bits(
                        bitcast[DType.float32](UInt32(expected_word))
                    )
                )
            if actual_bits[elem] != expected_word:
                raise EngineStateError.parameter_fingerprint_mismatch
