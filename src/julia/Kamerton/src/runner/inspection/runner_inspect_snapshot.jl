"""Owned immutable diagnostic values decoded from authenticated evidence, never a graph rerun."""
struct _RunnerDiagnosticEngineSnapshot <: AbstractDiagnosticEngineSnapshot
    configuration_sha256::String
    generation_id::String
    identity_sha256::String
    parameters::Tuple
    gradients::Union{Nothing,Tuple}
    neurons::Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}
    layers::Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}
    losses::Union{Nothing,DiagnosticNumericSeries}
end

diagnostic_configuration_sha256(value::_RunnerDiagnosticEngineSnapshot) =
    value.configuration_sha256
diagnostic_parameter_generation_id(value::_RunnerDiagnosticEngineSnapshot) =
    value.generation_id
diagnostic_snapshot_identity(value::_RunnerDiagnosticEngineSnapshot) = value.identity_sha256
diagnostic_parameter(value::_RunnerDiagnosticEngineSnapshot, index::Int) =
    value.parameters[index+1]
diagnostic_parameter_gradient(value::_RunnerDiagnosticEngineSnapshot, index::Int) =
    value.gradients === nothing ? nothing : value.gradients[index+1]
diagnostic_neuron_signal(
    value::_RunnerDiagnosticEngineSnapshot,
    block::Int,
    signal::Symbol,
) = get(value.neurons, (block, signal), nothing)
diagnostic_layer_signal(
    value::_RunnerDiagnosticEngineSnapshot,
    layer::Int,
    signal::Symbol,
) = get(value.layers, (layer, signal), nothing)
diagnostic_per_sample_losses(value::_RunnerDiagnosticEngineSnapshot) = value.losses

"""Map retained capture ports without substituting aligned final [B,D] for final [B,O]."""
function _runner_inspect_capture_signals!(configuration, capture, neurons, layers)
    records = Dict(record.name => record for record in capture.records)
    matrix(record) = DiagnosticNumericMatrix(
        record.shape[1],
        record.shape[2],
        first(_tolerance_record_values(record)),
    )
    blocks = Int(configuration.model_configuration.block_count)
    if "gated_activation_gradients" in capture.groups
        for block = 0:(blocks-1)
            neurons[(block, :gradient)] =
                matrix(records[_block_prefix(block)*"gated_activation_gradient"])
        end
    end
    if "layer_activation_gradients" in capture.groups
        for layer = 0:(blocks-1)
            layers[(layer, :activation_gradient)] = matrix(
                records["layers."*lpad(string(layer), 8, '0')*".activation_gradient"],
            )
        end
        # The aligned final store is authenticated but is not an existing metric's port.
    end
    "output_gradient" in capture.groups &&
        (layers[(blocks, :activation_gradient)] = matrix(records["output_gradient"]))
    return "per_sample_losses" in capture.groups ?
           DiagnosticNumericSeries(
        first(_tolerance_record_values(records["per_sample_loss"])),
    ) : nothing
end

struct _RunnerDiagnosticOptimizerSnapshot <: AbstractDiagnosticOptimizerSnapshot
    configuration_sha256::String
    generation_id::String
    identity_sha256::String
    variant::Symbol
    states::Tuple
end

diagnostic_configuration_sha256(value::_RunnerDiagnosticOptimizerSnapshot) =
    value.configuration_sha256
diagnostic_parameter_generation_id(value::_RunnerDiagnosticOptimizerSnapshot) =
    value.generation_id
diagnostic_snapshot_identity(value::_RunnerDiagnosticOptimizerSnapshot) =
    value.identity_sha256
diagnostic_optimizer_variant(value::_RunnerDiagnosticOptimizerSnapshot) = value.variant
diagnostic_optimizer_parameter_state(
    value::_RunnerDiagnosticOptimizerSnapshot,
    index::Int,
) = value.states[index+1]
diagnostic_first_moment_codebook(::_RunnerDiagnosticOptimizerSnapshot) =
    DiagnosticNumericSeries(Float64.(_q8_codebooks()[1]))

function _runner_inspect_optimizer(
    configuration,
    parameters,
    descriptor,
    artifact,
    identities,
)
    bindings = OptimizerStateBindings(configuration, parameters)
    descriptor.configuration_sha ==
    configuration_sha256(serialize_configuration(configuration)) &&
    descriptor.variant === bindings.optimizer_configuration.optimizer_variant &&
    _first_optimizer_compatibility_difference(
        descriptor.compatibility,
        bindings.compatibility,
    ) === nothing ||
        throw(_runner_producer_mismatch("inspection optimizer configuration differs"))
    descriptor.generation == parameters.parameter_generation_id ||
        throw(_runner_producer_mismatch("inspection optimizer generation differs"))
    bytes = _runner_bytes(artifact.bytes)
    _require_payload_identity(bytes, descriptor.state_identity, descriptor.state_identity)
    records = read_tensor_pack(
        bytes;
        expected_sha256 = descriptor.state_identity.sha256,
        resource_budget = _optimizer_state_budget(
            configuration.model_configuration,
            descriptor.variant,
        ),
    )
    state = _state_from_records(bindings, records)
    _validate_optimizer_state(
        configuration.model_configuration,
        bindings.optimizer_configuration,
        parameters.parameter_generation_id,
        state,
    )
    first, second = _cohort_products(state.cohort_ages)
    states = Tuple(
        begin
            count = Int(entry.descriptor.shape.checked_element_count)
            ordinals = Tuple(
                Int(
                    _cohort_ordinal(
                        configuration.model_configuration,
                        entry.descriptor,
                        UInt64(index-1),
                    ),
                )+1 for index = 1:count
            )
            moment = state.parameter_states[parameter_index]
            DiagnosticOptimizerParameterSnapshot(
                DiagnosticNumericSeries(_tolerance_moment_values(moment.first_moment)),
                DiagnosticNumericSeries(_tolerance_moment_values(moment.second_moment)),
                DiagnosticNumericSeries([first[index] for index in ordinals]),
                DiagnosticNumericSeries([second[index] for index in ordinals]),
                moment.first_moment isa BlockwiseQ8MomentStorage,
            )
        end for (parameter_index, entry) in enumerate(parameters)
    )
    return _RunnerDiagnosticOptimizerSnapshot(
        configuration_sha256(serialize_configuration(configuration)),
        parameters.parameter_generation_id.value,
        bytes2hex(sha256(_canonical_json(identities))),
        descriptor.variant,
        states,
    )
end

function _runner_inspect_cache_signals(executor, configuration, parameters, cache, route)
    schema = "kamerton.julia_" * String(route) * "_cache/v1"
    cache.metadata["schema"] == schema || throw(
        RunnerError(
            :invalid_cache_encoding,
            "inspection cache belongs to another native codec",
        ),
    )
    cache.metadata["parameter_fingerprint_sha256"] ==
    _parameter_generation_id(parameters.entries).value ||
        throw(_runner_producer_mismatch("inspection cache parameter fingerprint differs"))
    if route === :host
        _runner_host_cache_state(
            executor,
            configuration,
            parameters,
            cache.records,
            cache.metadata,
        )
    else
        bytes2hex(sha256(write_tensor_pack(cache.records))) ==
        cache.metadata["integrity_digest"] || throw(
            _runner_producer_mismatch(
                "inspection native retained inventory digest differs",
            ),
        )
    end
    expected =
        route === :host ? _runner_graph_cache_plan(configuration) :
        _runner_device_cache_plan(configuration)
    _runner_cache_tensor_views(configuration, cache.records; expected)
    rows = Dict(record.name => record for record in cache.records)
    matrix(name) = begin
        record = rows[name]
        values, _ = _tolerance_record_values(record)
        DiagnosticNumericMatrix(record.shape[1], record.shape[2], values)
    end
    neurons, layers = Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}(),
    Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}()
    for block = 0:(Int(configuration.model_configuration.block_count)-1)
        prefix = _block_prefix(block)
        neurons[(block, :activation)] = matrix(prefix * "gated_activation")
        neurons[(block, :gate_preactivation)] = matrix(prefix * "gate_projection")
        layers[(block, :activation)] = matrix(prefix * "next_residual_stream")
    end
    layers[(Int(configuration.model_configuration.block_count), :activation)] =
        matrix("final_normalization.normalized")
    return neurons, layers
end
