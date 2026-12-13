isdefined(@__MODULE__, :test_initialization_input) ||
    include("../initialization/initialization_test_support.jl")
using SHA


function optimizer_test_record(;
    optimizer_variant = :adamw32,
    input_width = 2,
    model_width = 2,
    intermediate_width = 3,
    output_width = 2,
    output_bias = true,
    execution_configuration = ExecutionConfiguration(
        engine_id = "julia",
        backend_id = "cpu_blas",
        provider_id = "julia_project_owned_blas",
        configuration_id = "optimizer_test",
        target_id = "native",
        device_id = "cpu",
        master_dtype = :fp32,
        compute_dtype = :fp32,
        accumulation_dtype = :fp32,
        storage_dtype = :fp32,
        materialization_permission = "none",
    ),
)
    model = ModelConfiguration(
        input_width = input_width,
        model_width = model_width,
        intermediate_width = intermediate_width,
        block_count = 1,
        output_width = output_width,
        output_bias = output_bias,
        rms_epsilon = 1.0e-6,
    )
    optimizer = OptimizerConfiguration(
        variant_payload = OptimizerVariantPayload(),
        optimizer_variant = optimizer_variant,
        learning_rate = 0.01,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.1,
    )
    return ConfigurationRecord(
        workload_configuration = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :mean_squared_error,
        ),
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        optimizer_configuration = optimizer,
        execution_configuration = execution_configuration,
    )
end

function optimizer_test_gradients(parameters::ParameterRegistry; value = 0.25f0)
    gradients = Dict{String,TensorView}()
    for entry in parameters
        count = Int(entry.descriptor.shape.checked_element_count)
        gradients[entry.descriptor.name.canonical_name] =
            canonical_tensor_view(fill(value, count), entry.descriptor.shape.dimensions)
    end
    return Kamerton.GradientRegistry(parameters, gradients, Val(:owned))
end

"""Flip one stored moment byte without changing its authenticated member identity."""
function corrupt_optimizer_tensorpack(dump::OptimizerStateDump)
    bytes = Vector{UInt8}(codeunits(dump.state_tensorpack_storage))
    bytes[end] = xor(bytes[end], UInt8(1))
    return OptimizerStateDump(
        dump.descriptor_storage,
        String(bytes),
        dump.neuron_reset_generation_ledger_storage,
        dump.artifact,
    )
end

function optimizer_test_payload(values::Vector{Float32})
    bytes = Vector{UInt8}(undef, 4 * length(values))
    for index in eachindex(values)
        bits = reinterpret(UInt32, values[index])
        offset = 4 * (index - 1)
        bytes[offset+1] = UInt8(bits & 0xff)
        bytes[offset+2] = UInt8((bits >> 8) & 0xff)
        bytes[offset+3] = UInt8((bits >> 16) & 0xff)
        bytes[offset+4] = UInt8(bits >> 24)
    end
    return bytes
end

struct OptimizerTestResetProvider <: AbstractOptimizerResetMaterialProvider
    model::ModelConfiguration
    corrupt_digest::Bool
end

function optimizer_test_tensor_material(name, axis, fixed_index, values, corrupt_digest)
    payload = optimizer_test_payload(values)
    digest = bytes2hex(sha256(payload))
    corrupt_digest && (digest = "ff"^32)
    return OptimizerResetTensorMaterial(
        parameter_name = name,
        axis = axis,
        fixed_index = fixed_index,
        extent = length(values),
        payload = payload,
        payload_sha256 = digest,
    )
end

function Kamerton.materialize_reset(
    provider::OptimizerTestResetProvider,
    request::OptimizerResetMaterialRequest,
)
    plan = plan_parameter_shapes(provider.model)
    slices = OptimizerResetSliceMaterial[]
    for selection in request.selections
        coordinate = selection.coordinate
        material = materialize_neuron_reset_weight_slices(
            provider.model,
            test_initialization_input(
                parse(UInt64, request.parameter_seed_identity[3:end]; base = 16),
            ),
            NeuronResetSliceAddress(
                Int(coordinate.block_number),
                Int(coordinate.intermediate_index),
                Int(selection.neuron_reset_generation),
            ),
        )
        block_offset = 4 * Int(coordinate.block_number)
        push!(
            slices,
            OptimizerResetSliceMaterial(
                selection,
                optimizer_test_tensor_material(
                    plan[3+block_offset].name.canonical_name,
                    :row,
                    coordinate.intermediate_index,
                    up_projection_row(material),
                    provider.corrupt_digest,
                ),
                optimizer_test_tensor_material(
                    plan[4+block_offset].name.canonical_name,
                    :row,
                    coordinate.intermediate_index,
                    gate_projection_row(material),
                    false,
                ),
                optimizer_test_tensor_material(
                    plan[5+block_offset].name.canonical_name,
                    :column,
                    coordinate.intermediate_index,
                    down_projection_column(material),
                    false,
                ),
            ),
        )
    end
    return OptimizerResetMaterialResult(
        request,
        "kamerton:reset-material-provider:1.0",
        request.parameter_seed_identity,
        "kamerton:prng:neuron-reset-weight-slices:1",
        request.initialization_lineage_identity_sha256,
        Tuple(slices),
    )
end

optimizer_test_initialization(record) = test_initialization_record(
    record.model_configuration;
    optimizer = record.optimizer_configuration,
)
optimizer_test_ledger(record) =
    NeuronResetGenerationLedger(optimizer_test_initialization(record).sha256)

function optimizer_test_reset_request(record, parameters, state_and_ledger)
    bindings = OptimizerStateBindings(record, parameters)
    state_dump = dump_state(bindings, state_and_ledger)
    ledger_payload =
        Vector{UInt8}(codeunits(state_dump.neuron_reset_generation_ledger_storage))
    authorities = OptimizerResetAuthorityValues(
        configuration_identity = CONFIGURATION_CONTRACT_ID,
        configuration_sha256 = bindings.configuration_sha256,
        current_parameter_generation_id = parameters.parameter_generation_id.value,
        parameter_seed_identity = "0x0000000000000000",
        generation_ledger_sha256 = bytes2hex(sha256(ledger_payload)),
        initialization_event_identity_sha256 = state_and_ledger.neuron_reset_generation_ledger.initialization_event_identity_sha256,
        action_identity_sha256 = "02"^32,
        neuron_reset_prng_identity = Kamerton._consumed_versions()["spec_versions"]["neuron_reset_prng"],
    )
    request = OptimizerResetRequest(
        parameters,
        state_and_ledger,
        (OptimizerResetCoordinate(0, 1),),
        ledger_payload,
        authorities,
    )
    return bindings, request
end

function optimizer_test_moment_bytes(storage::Binary32MomentStorage)
    return Vector{UInt8}(codeunits(storage.value_storage))
end

function optimizer_test_moment_bytes(storage::BlockwiseQ8MomentStorage)
    return vcat(
        Vector{UInt8}(codeunits(storage.code_storage)),
        Vector{UInt8}(codeunits(storage.scale_storage)),
    )
end

include("optimizer_golden_test_support.jl")
