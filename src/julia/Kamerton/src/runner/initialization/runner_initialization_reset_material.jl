"""Runner-owned composition of ordinary initialization lineage with the optimizer's port."""
struct _InitializationResetMaterialProvider <: AbstractOptimizerResetMaterialProvider
    model::ModelConfiguration
    configuration_sha256::String
    initialization::InitializationRecord
    input::AuthenticatedInitializationInput

    function _InitializationResetMaterialProvider(
        configuration::ConfigurationRecord,
        initialization::InitializationRecord,
    )
        _require_initialization_record(configuration.model_configuration, initialization)
        configuration.optimizer_configuration isa OptimizerConfiguration &&
        initialization.initial_state_tensorpack_or_null !== nothing || throw(
            OptimizerError(
                :invalid_reset_authority,
                "training reset requires initial optimizer state lineage",
            ),
        )
        payload = initialization_input_bytes(initialization.parameter_seed)
        input = decode_initialization_input(
            payload;
            expected_byte_count = length(payload),
            expected_sha256 = initialization_input_sha256(payload),
        )
        new(
            configuration.model_configuration,
            configuration_sha256(serialize_configuration(configuration)),
            initialization,
            input,
        )
    end
end

function _initialization_completed_reset_request(
    configuration::ConfigurationRecord,
    initialization::InitializationRecord,
    reset_plan,
    action_identity,
    before,
    after,
    material_replay,
    q8_replay,
)
    _require_initialization_record(configuration.model_configuration, initialization)
    return CompletedResetValidationRequest(
        initialization.parameter_seed,
        initialization.sha256,
        configuration,
        reset_plan,
        action_identity,
        before,
        after,
        material_replay,
        q8_replay,
    )
end

function _initialization_reset_tensor(name, axis, fixed_index, values)
    payload = Vector{UInt8}(codeunits(_float32_storage(values)))
    return OptimizerResetTensorMaterial(
        parameter_name = name,
        axis = axis,
        fixed_index = fixed_index,
        extent = length(values),
        payload = payload,
        payload_sha256 = bytes2hex(sha256(payload)),
    )
end

function materialize_reset(
    provider::_InitializationResetMaterialProvider,
    request::OptimizerResetMaterialRequest,
)
    initialization = _require_initialization_record(provider.model, provider.initialization)
    request.configuration_identity == CONFIGURATION_CONTRACT_ID &&
    request.configuration_sha256 == provider.configuration_sha256 &&
    request.initialization_lineage_identity_sha256 == initialization.sha256 &&
    request.parameter_seed_identity ==
    "0x" * string(initialization.parameter_seed; base = 16, pad = 16) &&
    request.neuron_reset_prng_identity ==
    _consumed_versions()["spec_versions"]["neuron_reset_prng"] || throw(
        OptimizerError(
            :invalid_reset_authority,
            "reset request differs from authenticated configuration or initialization lineage",
        ),
    )
    plan = plan_parameter_shapes(provider.model)
    slices = Tuple(
        map(request.selections) do selection
            coordinate = selection.coordinate
            material = materialize_neuron_reset_weight_slices(
                provider.model,
                provider.input,
                NeuronResetSliceAddress(
                    coordinate.block_number,
                    coordinate.intermediate_index,
                    selection.neuron_reset_generation,
                ),
            )
            offset = 4 * Int(coordinate.block_number)
            OptimizerResetSliceMaterial(
                selection,
                _initialization_reset_tensor(
                    plan[3+offset].name.canonical_name,
                    :row,
                    coordinate.intermediate_index,
                    up_projection_row(material),
                ),
                _initialization_reset_tensor(
                    plan[4+offset].name.canonical_name,
                    :row,
                    coordinate.intermediate_index,
                    gate_projection_row(material),
                ),
                _initialization_reset_tensor(
                    plan[5+offset].name.canonical_name,
                    :column,
                    coordinate.intermediate_index,
                    down_projection_column(material),
                ),
            )
        end,
    )
    return OptimizerResetMaterialResult(
        request,
        "kamerton:reset-material-provider:1.0",
        request.parameter_seed_identity,
        "kamerton:prng:neuron-reset-weight-slices:1",
        request.initialization_lineage_identity_sha256,
        slices,
    )
end
