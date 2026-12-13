function _optimizer_dump_source_identity(
    bindings::OptimizerStateBindings,
    candidate::OptimizerStateAndLedger,
    state_identity::_OptimizerPayloadIdentity,
    ledger_identity::_OptimizerPayloadIdentity,
)
    provenance = candidate.source_provenance
    source_configuration_sha = bindings.configuration_sha256
    compatibility = bindings.compatibility
    if provenance !== nothing
        difference = _first_optimizer_compatibility_difference(
            provenance.compatibility,
            compatibility,
        )
        difference === nothing || throw(
            OptimizerError(
                :configuration_mismatch,
                "optimizer compatibility differs at $difference",
            ),
        )
        _is_sha256(provenance.configuration_sha256) &&
        provenance.parameter_generation_id ==
        bindings.parameter_registry.parameter_generation_id.value &&
        provenance.state_sha256 == state_identity.sha256 &&
        provenance.ledger_sha256 == ledger_identity.sha256 || throw(
            OptimizerError(
                :state_provenance_mismatch,
                "source provenance belongs to different state bytes",
            ),
        )
        source_configuration_sha = provenance.configuration_sha256
        compatibility = provenance.compatibility
    end
    return source_configuration_sha, compatibility
end

function _authenticate_optimizer_dump_descriptor(
    bindings::OptimizerStateBindings,
    descriptor_bytes::Vector{UInt8},
    artifact::OptimizerStateArtifact,
)
    UInt64(length(descriptor_bytes)) == artifact.descriptor_byte_count &&
    bytes2hex(sha256(descriptor_bytes)) == artifact.descriptor_sha256 || throw(
        OptimizerError(
            :descriptor_authentication_failed,
            "optimizer descriptor bytes disagree with their external identity",
        ),
    )
    descriptor = _decode_optimizer_descriptor(descriptor_bytes)
    descriptor.configuration_sha == artifact.configuration_sha256 || throw(
        OptimizerError(:configuration_mismatch, "optimizer configuration identity differs"),
    )
    difference = _first_optimizer_compatibility_difference(
        descriptor.compatibility,
        bindings.compatibility,
    )
    difference === nothing || throw(
        OptimizerError(
            :configuration_mismatch,
            "optimizer compatibility differs at $difference",
        ),
    )
    descriptor.variant === bindings.optimizer_configuration.optimizer_variant &&
    descriptor.variant === artifact.optimizer_variant || throw(
        OptimizerError(
            :optimizer_variant_mismatch,
            "optimizer persisted variant differs from the live configuration",
        ),
    )
    _validate_parameter_registry(bindings.model_configuration, bindings.parameter_registry)
    descriptor.generation.value ==
    bindings.parameter_registry.parameter_generation_id.value &&
    descriptor.generation.value == artifact.parameter_generation_id.value || throw(
        OptimizerError(
            :parameter_generation_mismatch,
            "optimizer persisted state belongs to a different parameter generation",
        ),
    )
    return descriptor
end

"""Serialize state plus reset-continuity ledger and independently reread the result."""
function dump_state(bindings::OptimizerStateBindings, candidate::OptimizerStateAndLedger)
    _validate_parameter_registry(bindings.model_configuration, bindings.parameter_registry)
    _validate_optimizer_state(
        bindings.model_configuration,
        bindings.optimizer_configuration,
        bindings.parameter_registry.parameter_generation_id,
        candidate.optimizer_state,
    )
    _validate_ledger(bindings.model_configuration, candidate.neuron_reset_generation_ledger)
    budget = _optimizer_state_budget(
        bindings.model_configuration,
        bindings.optimizer_configuration.optimizer_variant,
    )
    records =
        _optimizer_state_records(candidate.optimizer_state, bindings.model_configuration)
    state_bytes = write_tensor_pack(records)
    UInt64(length(state_bytes)) == budget.maximum_file_byte_count || throw(
        OptimizerError(
            :state_inventory_mismatch,
            "serialized optimizer TensorPack extent disagrees with its exact layout",
        ),
    )
    ledger_bytes = _encode_neuron_reset_ledger(
        bindings.model_configuration,
        candidate.neuron_reset_generation_ledger,
    )
    UInt64(length(ledger_bytes)) <= _OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT || throw(
        OptimizerError(
            :payload_extent_out_of_bounds,
            "optimizer reset ledger exceeds the compatibility member bound",
        ),
    )
    state_identity = _payload_identity(state_bytes)
    ledger_identity = _payload_identity(ledger_bytes)
    source_configuration_sha, compatibility = _optimizer_dump_source_identity(
        bindings,
        candidate,
        state_identity,
        ledger_identity,
    )
    descriptor_bytes = _encode_optimizer_descriptor(
        source_configuration_sha,
        compatibility,
        bindings.optimizer_configuration.optimizer_variant,
        bindings.parameter_registry.parameter_generation_id,
        state_identity,
        ledger_identity,
    )
    length(descriptor_bytes) <= 1404 || throw(
        OptimizerError(
            :payload_extent_out_of_bounds,
            "optimizer descriptor exceeds its closed byte bound",
        ),
    )
    artifact = OptimizerStateArtifact(
        UInt64(length(descriptor_bytes)),
        bytes2hex(sha256(descriptor_bytes)),
        source_configuration_sha,
        bindings.optimizer_configuration.optimizer_variant,
        bindings.parameter_registry.parameter_generation_id,
        state_identity,
        ledger_identity,
    )
    dump = OptimizerStateDump(
        String(descriptor_bytes),
        String(state_bytes),
        String(ledger_bytes),
        artifact,
    )
    load_state(bindings, dump)
    _validate_parameter_registry(bindings.model_configuration, bindings.parameter_registry)
    return dump
end

"""Authenticate all three checkpoint members before exposing one adoption candidate."""
function load_state(bindings::OptimizerStateBindings, dump::OptimizerStateDump)
    1 <= ncodeunits(dump.descriptor_storage) <= 1404 &&
    1 <= ncodeunits(dump.state_tensorpack_storage) &&
    1 <=
    ncodeunits(dump.neuron_reset_generation_ledger_storage) <=
    _OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT || throw(
        OptimizerError(
            :payload_extent_out_of_bounds,
            "optimizer checkpoint member exceeds its closed byte bound",
        ),
    )
    descriptor_bytes = Vector{UInt8}(codeunits(dump.descriptor_storage))
    ledger_bytes = Vector{UInt8}(codeunits(dump.neuron_reset_generation_ledger_storage))
    artifact = dump.artifact
    descriptor =
        _authenticate_optimizer_dump_descriptor(bindings, descriptor_bytes, artifact)
    budget = _optimizer_state_budget(
        bindings.model_configuration,
        bindings.optimizer_configuration.optimizer_variant,
    )
    UInt64(ncodeunits(dump.state_tensorpack_storage)) <= budget.maximum_file_byte_count ||
        throw(
            OptimizerError(
                :payload_extent_out_of_bounds,
                "optimizer state TensorPack exceeds its model-shape resource budget",
            ),
        )
    state_bytes = codeunits(dump.state_tensorpack_storage)
    _require_payload_identity(
        state_bytes,
        descriptor.state_identity,
        artifact.state_tensorpack,
    )
    _require_payload_identity(
        ledger_bytes,
        descriptor.ledger_identity,
        artifact.neuron_reset_generation_ledger,
    )
    ledger = _decode_neuron_reset_ledger(bindings.model_configuration, ledger_bytes)
    records = read_tensor_pack(
        state_bytes;
        expected_sha256 = descriptor.state_identity.sha256,
        resource_budget = budget,
    )
    state = _state_from_records(bindings, records)
    _validate_optimizer_state(
        bindings.model_configuration,
        bindings.optimizer_configuration,
        bindings.parameter_registry.parameter_generation_id,
        state,
    )
    _validate_parameter_registry(bindings.model_configuration, bindings.parameter_registry)
    provenance = _OptimizerStateProvenance(
        descriptor.configuration_sha,
        descriptor.compatibility,
        descriptor.generation.value,
        descriptor.state_identity.sha256,
        descriptor.ledger_identity.sha256,
    )
    return OptimizerStateAndLedger(state, ledger, provenance)
end
