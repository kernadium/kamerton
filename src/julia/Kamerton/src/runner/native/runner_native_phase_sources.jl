"""Native forward result retaining original sources, with no optimizer state consumption."""
struct _NativeForwardPhase
    configuration::ConfigurationRecord
    input::RunnerArtifactPayload
    parameters::ParameterRegistry
    engine::InitializedEngine
    result::GraphForwardResult
end

"""Original native forward/backward sources, before any execution-dtype conversion."""
struct _NativeBackwardPhase
    configuration::ConfigurationRecord
    input::RunnerArtifactPayload
    target::RunnerArtifactPayload
    parameters::ParameterRegistry
    result::GraphBackwardResult
    gradient_sha256::String
end

"""Wrap decoded host values in the runner's unchanged canonical row-major layout."""
function _runner_canonical_tensor_view(values, shape::Tuple, dtype::TensorDType)
    strides = _canonical_row_major_strides(shape)
    return TensorView(
        values;
        rank = length(shape),
        shape_dimensions = shape,
        strides_elements = strides,
        storage_offset_elements = UInt64(0),
        storage_extent_elements = length(values),
        axis_order = _expected_axis_order(strides),
        transform = NormalizedLayoutTransform(
            ntuple(axis -> UInt8(axis - 1), length(shape)),
            ntuple(_ -> UInt64(1), length(shape)),
        ),
        element_dtype = dtype,
    )
end

function _native_phase_tensor(
    artifact::RunnerArtifactPayload,
    role::String,
    shape::Tuple,
    dtype::TensorDType;
    expected_name::Union{Nothing,String} = nothing,
)
    reference = artifact.reference
    reference.contract_id == "kamerton:tensorpack:1.0" &&
    reference.media_type == "application/vnd.kamerton.tensorpack.v1" ||
        throw(RunnerError(:invalid_phase_authority, "$role requires a TensorPack source"))
    # The artifact owns immutable authenticated bytes. The inner tensor name is part
    # of that content identity; outer role/path spelling is deliberately excluded.
    payload = _runner_bytes(artifact.bytes)
    RunnerArtifactPayload(reference, payload)
    payload_count = prod(big.(shape)) * _dtype_byte_count(dtype)
    # Derived TensorPack bound: the header, one rank-at-most-two metadata entry,
    # maximum 512-byte canonical name, and 64-byte payload alignment occupy 640 bytes.
    metadata_bound = 640
    payload_count + metadata_bound <= min(typemax(Int), typemax(UInt64)) || throw(
        RunnerError(:invalid_phase_authority, "$role exceeds native host address space"),
    )
    budget = TensorPackResourceBudget(
        maximum_file_byte_count = payload_count + metadata_bound,
        maximum_tensor_count = 1,
        maximum_total_payload_byte_count = payload_count,
    )
    records = read_tensor_pack(
        payload;
        expected_sha256 = reference.sha256,
        resource_budget = budget,
    )
    record = _require_native_phase_tensor_record(records, role, shape, dtype, expected_name)
    values = if dtype === FP32
        _float32_values(record.payload_storage)
    elseif dtype === UINT32
        bytes = _payload_bytes(record)
        UInt32[_read_u32(bytes, index) for index = 1:4:length(bytes)]
    else
        throw(
            RunnerError(
                :invalid_phase_authority,
                "$role dtype is unsupported by native host graph",
            ),
        )
    end
    return _runner_canonical_tensor_view(values, shape, dtype)
end

function _native_phase_profile(configuration::ConfigurationRecord)
    execution = configuration.execution_configuration
    _runner_require_host_execution(execution)
    execution.compute_dtype === :fp32 && return FP32_DIAGNOSTIC
    execution.compute_dtype === :bf16 && return BFLOAT16_CONFORMANCE
    throw(CapabilityRefused("native_host_phase_compute_dtype_unsupported"))
end

function _require_native_phase_tensor_record(records, role, shape, dtype, expected_name)
    length(records) == 1 && only(records).shape == shape && only(records).dtype === dtype ||
        throw(RunnerError(:invalid_tensor_value, "$role tensor shape or dtype differs"))
    record = only(records)
    (expected_name === nothing || record.name == expected_name) || throw(
        RunnerError(
            :invalid_tensor_value,
            "$role tensor name differs from its protocol role",
        ),
    )
    return record
end

"""Keep original wire authentication in the runner, invoked lazily under the native lock."""
function _runner_native_phase_sources(
    configuration,
    input::RunnerArtifactPayload,
    target::RunnerArtifactPayload,
)
    source_tensor =
        () -> begin
            model = configuration.model_configuration
            workload = configuration.workload_configuration
            source_input = _native_phase_tensor(
                input,
                "input",
                (workload.batch_size, model.input_width),
                FP32,
            )
            target_shape, target_dtype =
                workload.loss_identity === :mean_squared_error ?
                ((workload.batch_size, model.output_width), FP32) :
                ((workload.batch_size,), UINT32)
            source_target =
                _native_phase_tensor(target, "target", target_shape, target_dtype)
            return (;
                input = source_input,
                target = source_target,
                input_sha256 = input.reference.sha256,
                target_sha256 = target.reference.sha256,
                failure = _runner_native_error,
            )
        end
    return (;
        input_name = input.reference.name,
        target_name = target.reference.name,
        source_tensor,
    )
end
