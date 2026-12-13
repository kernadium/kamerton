# Native engine identity, not a cross-engine hash or a process-wire matching rule.
const _OPTIMIZER_TRANSACTION_GENERATION_DOMAIN = "kamerton:julia:optimizer-transaction-generation:v1\0"

function _optimizer_transaction_digest(domain::String, fields)
    digest = SHA.SHA2_256_CTX()
    SHA.update!(digest, codeunits(_OPTIMIZER_TRANSACTION_GENERATION_DOMAIN))
    _optimizer_device_update_digest_text!(digest, domain)
    for field in fields
        _optimizer_device_update_digest_text!(digest, field)
    end
    return bytes2hex(SHA.digest!(digest))
end

function _float32_little_endian_bytes(values::Vector{Float32})
    ENDIAN_BOM == 0x04030201 ||
        error("little-endian host byte order is required for Float32 TensorPack hashing")
    for index in eachindex(values)
        isfinite(values[index]) ||
            throw(OptimizerError(:nonfinite_state, "optimizer value is nonfinite"))
    end
    return reinterpret(UInt8, values)
end

function _optimizer_gradient_sha256(
    parameters::AbstractParameterRegistry,
    snapshot::Vector{Vector{Float32}},
)
    entries = Tuple(
        (;
            name = parameter_registry_descriptor(entry).name.canonical_name,
            dtype = FP32,
            shape = parameter_registry_descriptor(entry).shape.dimensions,
            payload = _float32_little_endian_bytes(snapshot[index]),
        ) for (index, entry) in enumerate(parameters)
    )
    return _hash_tensor_pack_entries(entries)
end

function _optimizer_state_sha256(model::ModelConfiguration, state::OptimizerState)
    entries = Tuple(
        (;
            name = record.name,
            dtype = record.dtype,
            shape = record.shape,
            payload = codeunits(record.payload_storage),
        ) for record in _optimizer_state_records(state, model)
    )
    return _hash_tensor_pack_entries(entries)
end

_optimizer_freeze_sha256(selection::OptimizerFreezeSelection) = bytes2hex(
    sha256(
        _canonical_json(
            Dict{String,Any}(
                "frozen_cohort_ordinals" =>
                    [string(value) for value in selection.frozen_cohort_ordinals],
            ),
        ),
    ),
)

function _optimizer_configuration_sha256(configuration::OptimizerConfiguration)
    return bytes2hex(
        sha256(
            _canonical_json(
                Dict{String,Any}(
                    "optimizer_variant" => String(configuration.optimizer_variant),
                    "variant_payload" => Dict{String,Any}(),
                    "learning_rate" => configuration.learning_rate,
                    "weight_decay" => configuration.weight_decay,
                    "beta_one" => configuration.beta_one,
                    "beta_two" => configuration.beta_two,
                    "optimizer_epsilon" => configuration.optimizer_epsilon,
                ),
            ),
        ),
    )
end

function _require_optimizer_phase_sources(
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    sources::_OptimizerPhaseSources,
)
    _same_model_configuration(sources.configuration.model_configuration, model) &&
    sources.configuration.optimizer_configuration isa OptimizerConfiguration &&
    _optimizer_configuration_sha256(
        sources.configuration.optimizer_configuration::OptimizerConfiguration,
    ) == _optimizer_configuration_sha256(configuration) || throw(
        OptimizerError(
            :configuration_mismatch,
            "apply differs from its original phase configuration",
        ),
    )
    workload = sources.configuration.workload_configuration
    workload isa WorkloadConfiguration && workload.loss_identity !== nothing || throw(
        OptimizerError(
            :invalid_phase_authority,
            "apply requires the original loss workload",
        ),
    )
    all(
        _is_sha256,
        (
            sources.input_sha256,
            sources.target_sha256,
            sources.initialization_sha256,
            sources.ledger_sha256,
        ),
    ) && (
        sources.last_reset_event_sha256 === nothing ||
        _is_sha256(sources.last_reset_event_sha256)
    ) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "phase source identity is not an authenticated SHA-256",
        ),
    )
    return nothing
end

_optimizer_phase_source_fields(sources::_OptimizerPhaseSources) = (
    configuration_sha256(serialize_configuration(sources.configuration)),
    sources.input_sha256,
    sources.target_sha256,
    sources.initialization_sha256,
    sources.ledger_sha256,
    something(sources.last_reset_event_sha256, ""),
)

function _optimizer_resident_apply_generation(
    sources::_OptimizerPhaseSources,
    prior_generation::ParameterGenerationId,
    next_update_count::UInt64,
    freeze::OptimizerFreezeSelection,
)
    # The admitted prior generation carries the joined parameter/state lineage.
    # Private owners validate lifetime only; their addresses never enter this digest.
    return ParameterGenerationId(
        _optimizer_transaction_digest(
            "resident-graph-apply",
            (
                prior_generation.value,
                string(next_update_count),
                _optimizer_freeze_sha256(freeze),
                _optimizer_phase_source_fields(sources)...,
            ),
        ),
    )
end

function _optimizer_apply_generation(
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    request::OptimizerStepRequest,
    snapshot,
)
    parameters = request.parameter_registry
    generation = parameter_registry_generation(parameters).value
    fingerprint = _optimizer_parameter_fingerprint(parameters).value
    gradient_sha = _optimizer_gradient_sha256(parameters, snapshot)
    state_sha = _optimizer_state_sha256(model, request.optimizer_state)
    freeze_sha = _optimizer_freeze_sha256(request.freeze_selection)
    context = request.transaction_context
    common = (generation, fingerprint, state_sha, gradient_sha, freeze_sha)
    if context isa _OptimizerOnlyContext
        return ParameterGenerationId(
            _optimizer_transaction_digest(
                "optimizer-only",
                (
                    common...,
                    model_sha256(model),
                    _optimizer_configuration_sha256(configuration),
                ),
            ),
        )
    end
    _require_optimizer_phase_sources(model, configuration, context.sources)
    all(
        _is_sha256,
        (
            context.source_parameter_generation_id,
            context.source_parameter_fingerprint,
            context.source_state_sha256,
            context.gradient_sha256,
        ),
    ) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "phase identity is not an authenticated SHA-256",
        ),
    )
    (generation, fingerprint, state_sha, gradient_sha) == (
        context.source_parameter_generation_id,
        context.source_parameter_fingerprint,
        context.source_state_sha256,
        context.gradient_sha256,
    ) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "apply source parameter, state, or gradient identity changed",
        ),
    )
    # Use the shared O(1) resident graph-apply lineage domain so standalone apply-optimizer,
    # train-step, and locked resident train emit identical generation IDs while standalone
    # callers still authenticate borrowed parameter/state/gradient bytes above.
    return _optimizer_resident_apply_generation(
        context.sources,
        ParameterGenerationId(generation),
        request.optimizer_state.cohort_ages.update_count + UInt64(1),
        request.freeze_selection,
    )
end

function _optimizer_device_update_digest_text!(digest, value::String)
    payload = codeunits(value)
    count = UInt64(length(payload))
    for shift = 56:-8:0
        SHA.update!(digest, (UInt8((count >> shift) & UInt64(0xff)),))
    end
    SHA.update!(digest, payload)
    return nothing
end
