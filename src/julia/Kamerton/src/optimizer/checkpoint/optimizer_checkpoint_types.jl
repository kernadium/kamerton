struct _OptimizerStateProvenance
    configuration_sha256::String
    compatibility::OptimizerStateCompatibility
    parameter_generation_id::String
    state_sha256::String
    ledger_sha256::String
end

"""The indivisible optimizer persistence/adoption value, retaining authenticated source provenance."""
struct OptimizerStateAndLedger
    optimizer_state::OptimizerState
    neuron_reset_generation_ledger::NeuronResetGenerationLedger
    source_provenance::Union{Nothing,_OptimizerStateProvenance}
end

OptimizerStateAndLedger(state::OptimizerState, ledger::NeuronResetGenerationLedger) =
    OptimizerStateAndLedger(state, ledger, nothing)

struct _OptimizerPayloadIdentity
    byte_count::UInt64
    sha256::String
end

Base.:(==)(left::_OptimizerPayloadIdentity, right::_OptimizerPayloadIdentity) =
    left.byte_count == right.byte_count && left.sha256 == right.sha256

"""Authenticated identities for the exact three-member optimizer checkpoint."""
struct OptimizerStateArtifact
    descriptor_byte_count::UInt64
    descriptor_sha256::String
    configuration_sha256::String
    optimizer_variant::Symbol
    parameter_generation_id::ParameterGenerationId
    state_tensorpack::_OptimizerPayloadIdentity
    neuron_reset_generation_ledger::_OptimizerPayloadIdentity
end

"""Privately captured descriptor, TensorPack, and reset-ledger checkpoint members."""
struct OptimizerStateDump
    descriptor_storage::String
    state_tensorpack_storage::String
    neuron_reset_generation_ledger_storage::String
    artifact::OptimizerStateArtifact

    function OptimizerStateDump(
        descriptor_storage::String,
        state_tensorpack_storage::String,
        neuron_reset_generation_ledger_storage::String,
        artifact::OptimizerStateArtifact,
    )
        1 <= ncodeunits(descriptor_storage) <= 1404 || throw(
            OptimizerError(
                :payload_extent_out_of_bounds,
                "optimizer descriptor exceeds its closed byte bound",
            ),
        )
        1 <=
        ncodeunits(neuron_reset_generation_ledger_storage) <=
        _OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT || throw(
            OptimizerError(
                :payload_extent_out_of_bounds,
                "optimizer reset ledger exceeds the compatibility member bound",
            ),
        )
        1 <= ncodeunits(state_tensorpack_storage) &&
        UInt64(ncodeunits(state_tensorpack_storage)) <=
        artifact.state_tensorpack.byte_count || throw(
            OptimizerError(
                :payload_extent_out_of_bounds,
                "optimizer state TensorPack exceeds its artifact byte bound",
            ),
        )
        new(
            descriptor_storage,
            state_tensorpack_storage,
            neuron_reset_generation_ledger_storage,
            artifact,
        )
    end
end

"""Immutable live authorities required by optimizer persistence."""
struct OptimizerStateBindings
    model_configuration::ModelConfiguration
    optimizer_configuration::OptimizerConfiguration
    configuration_sha256::String
    compatibility::OptimizerStateCompatibility
    parameter_registry::AbstractParameterRegistry

    function OptimizerStateBindings(
        configuration::ConfigurationRecord,
        parameter_registry::AbstractParameterRegistry,
    )
        optimizer = configuration.optimizer_configuration
        optimizer isa OptimizerConfiguration || throw(
            OptimizerError(
                :missing_optimizer_configuration,
                "optimizer persistence requires a training configuration",
            ),
        )
        _same_model_configuration(
            configuration.model_configuration,
            parameter_registry_model(parameter_registry),
        ) || throw(
            OptimizerError(
                :parameter_plan_mismatch,
                "parameter registry disagrees with the configuration model",
            ),
        )
        digest = configuration_sha256(serialize_configuration(configuration))
        compatibility = derive_optimizer_state_compatibility(configuration)
        new(
            configuration.model_configuration,
            optimizer,
            digest,
            compatibility,
            parameter_registry,
        )
    end
end
