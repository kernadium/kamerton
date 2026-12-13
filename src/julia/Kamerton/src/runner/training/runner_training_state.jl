"""
Authenticate the complete incoming state (PROTOCOL-001 parameter_generation_authority.state_consumers): the descriptor's
generation is adopted and the fingerprint recomputed; a later state is adopted only through its producer
report, the initial state only under the initial-state rule; the ledger names the record, and
`last_reset_event` is present exactly when the ledger has entries.
"""
function _runner_training_state(configuration::ConfigurationRecord, artifacts::Dict)
    initialization, descriptor_bytes, descriptor =
        _runner_decode_optimizer_bindings(artifacts)
    parameter_artifact = artifacts["parameters"]
    parameters = _runner_forward_parameters(
        configuration,
        parameter_artifact;
        generation = descriptor.generation,
    )
    state = _runner_load_optimizer_state(
        configuration,
        parameters,
        artifacts,
        descriptor_bytes,
        descriptor,
    )
    ledger = state.neuron_reset_generation_ledger
    ledger.initialization_event_identity_sha256 == initialization.sha256 || throw(
        OptimizerError(
            :invalid_phase_authority,
            "ledger and initialization lineage differ",
        ),
    )
    adopted = _runner_state_producer_generation(artifacts; consumer = :state)
    if adopted === nothing
        _runner_initial_training_state(
            initialization,
            state,
            parameter_artifact.reference,
            artifacts["optimizer_state_tensorpack"].reference,
        ) || throw(
            RunnerError(
                :invalid_request,
                "a later training state requires parameter_state_report (PROTOCOL-001 state_consumers)",
            ),
        )
        _native_require_fresh_training_authority(
            configuration,
            parameters,
            initialization,
            ledger,
        )
    else
        adopted == descriptor.generation.value || throw(
            _runner_producer_mismatch(
                "the producer's generation is not the optimizer descriptor's",
            ),
        )
    end
    history = _runner_last_reset_event(artifacts)
    _native_apply_lineage(
        configuration,
        initialization,
        ledger,
        state.optimizer_state.optimizer_variant,
        history,
    )
    return (; initialization, descriptor, parameters, state, history)
end

"""Decode persisted lineage and descriptor without adopting any parameter generation."""
function _runner_decode_optimizer_bindings(artifacts)
    record_artifact = artifacts["initialization_record"]
    initialization = _runner_optimizer_persisted("initialization record") do
        decode_initialization_record(
            Vector{UInt8}(codeunits(record_artifact.bytes));
            expected_byte_count = record_artifact.reference.byte_count,
            expected_sha256 = record_artifact.reference.sha256,
        )
    end
    descriptor_bytes = Vector{UInt8}(codeunits(artifacts["optimizer_state"].bytes))
    descriptor = _runner_optimizer_persisted(
        () -> _decode_optimizer_descriptor(descriptor_bytes),
        "optimizer descriptor",
    )
    return initialization, descriptor_bytes, descriptor
end

"""Authenticate the same persisted optimizer dump under the caller's parameter authority."""
function _runner_load_optimizer_state(
    configuration,
    parameters,
    artifacts,
    descriptor_bytes,
    descriptor,
)
    artifact = OptimizerStateArtifact(
        UInt64(length(descriptor_bytes)),
        bytes2hex(sha256(descriptor_bytes)),
        descriptor.configuration_sha,
        descriptor.variant,
        descriptor.generation,
        descriptor.state_identity,
        descriptor.ledger_identity,
    )
    return load_state(
        OptimizerStateBindings(configuration, parameters),
        OptimizerStateDump(
            artifacts["optimizer_state"].bytes,
            artifacts["optimizer_state_tensorpack"].bytes,
            artifacts["neuron_reset_ledger"].bytes,
            artifact,
        ),
    )
end

const _COMPUTE_RUN_STATUS_SUBNORMAL_BIAS = Int64(1_000_000_000_000)
const _COMPUTE_TRAIN_OWNER_ID_LOCK = ReentrantLock()
const _COMPUTE_TRAIN_OWNER_ID_COUNTER = Ref(UInt64(0))

function _next_compute_train_owner_id()
    return lock(_COMPUTE_TRAIN_OWNER_ID_LOCK) do
        _COMPUTE_TRAIN_OWNER_ID_COUNTER[] += UInt64(1)
    end
end

mutable struct ComputeTrainTransferCounts
    full_payload_uploads::UInt64
    full_payload_downloads::UInt64
    status_word_reads::UInt64
    loss_scalar_reads::UInt64
end

ComputeTrainTransferCounts() =
    ComputeTrainTransferCounts(UInt64(0), UInt64(0), UInt64(0), UInt64(0))

_compute_blocks_to_tuple(::Tuple{}) = ()
function _compute_blocks_to_tuple(blocks::Tuple)
    blk = first(blocks)
    return (
        blk.normalization_scale,
        blk.up_weight,
        blk.gate_weight,
        blk.down_weight,
        _compute_blocks_to_tuple(Base.tail(blocks))...,
    )
end

function _compute_params_to_tuple(params)
    core = (
        params.input_weight,
        _compute_blocks_to_tuple(params.blocks)...,
        params.final_scale,
        params.output_weight,
    )
    return params.output_bias === nothing ? core : (core..., params.output_bias)
end

function _compute_tuple_to_params(model::ModelConfiguration, flat::Tuple)
    n_blocks = Int(model.block_count)
    blocks = ntuple(n_blocks) do idx
        base = 1 + 4 * (idx - 1)
        ComputeBlockParameters(flat[base+1], flat[base+2], flat[base+3], flat[base+4])
    end
    tail_idx = 1 + 4 * n_blocks
    bias = model.output_bias ? flat[tail_idx+3] : nothing
    return ComputeModelParameters(flat[1], blocks, flat[tail_idx+1], flat[tail_idx+2], bias)
end

function _compute_decode_run_status_word(word::Int64)
    if word >= Int64(0)
        return (:ok, Int(word))
    elseif word < -_COMPUTE_RUN_STATUS_SUBNORMAL_BIAS
        return (:subnormal, Int(-word - Int64(1) - _COMPUTE_RUN_STATUS_SUBNORMAL_BIAS))
    end
    return (:nonfinite, Int(-word - Int64(1)))
end

function _compute_require_training_workload(configuration::ConfigurationRecord)
    workload = configuration.workload_configuration
    workload isa WorkloadConfiguration && workload.loss_identity !== nothing ||
        throw(ConfigurationError("compute training requires a nonnull workload and loss"))
    return workload
end

function _compute_loss_kind_from_configuration(configuration::ConfigurationRecord)
    workload = _compute_require_training_workload(configuration)
    workload.loss_identity === :mean_squared_error && return Val(:mse)
    workload.loss_identity === :softmax_cross_entropy && return Val(:softmax_cross_entropy)
    throw(
        ConfigurationError("unsupported compute loss identity: $(workload.loss_identity)"),
    )
end

function _compute_require_training_optimizer_config(configuration::ConfigurationRecord)
    opt = configuration.optimizer_configuration
    opt isa OptimizerConfiguration ||
        throw(ConfigurationError("compute training requires an optimizer configuration"))
    return opt
end

function _compute_require_initialization_record(initialization)
    initialization isa InitializationRecord || throw(
        OptimizerError(
            :invalid_phase_authority,
            "training requires an authenticated InitializationRecord",
        ),
    )
    return initialization
end

function _compute_admit_training_load(
    configuration::ConfigurationRecord,
    parameters::AbstractParameterRegistry,
    state_and_ledger::OptimizerStateAndLedger,
    initialization,
    last_reset_event,
)
    model = configuration.model_configuration
    opt_cfg = _compute_require_training_optimizer_config(configuration)
    loss_kind = _compute_loss_kind_from_configuration(configuration)
    init_rec = _compute_require_initialization_record(initialization)
    _validate_parameter_registry(model, parameters)
    expected_gen = parameter_registry_generation(parameters)
    _validate_optimizer_state(
        model,
        opt_cfg,
        expected_gen,
        state_and_ledger.optimizer_state,
    )
    reset_history = _native_reset_history(
        configuration,
        init_rec,
        state_and_ledger.neuron_reset_generation_ledger,
        opt_cfg.optimizer_variant,
        last_reset_event,
    )
    return (; model, opt_cfg, loss_kind, init_rec, expected_gen, reset_history)
end

function _compute_validate_run_phase_sources(
    configuration::ConfigurationRecord,
    model::ModelConfiguration,
    opt_cfg::OptimizerConfiguration,
    initialization::InitializationRecord,
    ledger::NeuronResetGenerationLedger,
    last_reset_event::Union{Nothing,_NativeResetHistory},
    identities,
)
    ledger_sha, event_sha = _native_apply_lineage(
        configuration,
        initialization,
        ledger,
        opt_cfg.optimizer_variant,
        last_reset_event,
    )
    for id_pair in identities
        _require_optimizer_phase_sources(
            model,
            opt_cfg,
            _OptimizerPhaseSources(
                configuration,
                id_pair.input_sha256,
                id_pair.target_sha256,
                initialization.sha256,
                ledger_sha,
                event_sha,
            ),
        )
    end
    return ledger_sha, event_sha
end

function _compute_require_reset_lineage_authorities(
    owner,
    authorities::OptimizerResetAuthorityValues,
)
    expected_seed = "0x" * string(owner.initialization.parameter_seed; base = 16, pad = 16)
    authorities.initialization_event_identity_sha256 == owner.initialization.sha256 &&
    authorities.parameter_seed_identity == expected_seed || throw(
        OptimizerError(
            :invalid_phase_authority,
            "reset authorities disagree with authenticated initialization lineage",
        ),
    )
    return nothing
end

function _compute_synchronize_train_state(owner, extra = ())
    opt_state = owner.optimizer_state
    return backend_synchronize(
        owner.backend,
        (
            owner.params,
            opt_state.moments,
            opt_state.first_beta_products,
            opt_state.second_beta_products,
            owner.run_status,
            owner.last_loss,
            extra...,
        ),
    )
end

function _compute_training_step_prototype_arrays(configuration::ConfigurationRecord)
    model = configuration.model_configuration
    exp = _compute_expected_batch_types(configuration)
    batch, in_w, out_w = _native_dimensions(
        (exp.workload.batch_size, model.input_width, model.output_width),
        "compute training prototype",
    )
    in_host =
        exp.in_eltype === Float32 ? zeros(Float32, batch, in_w) :
        compute_cast(Core.BFloat16, zeros(Float32, batch, in_w))
    tgt_host =
        exp.tgt_eltype === Float32 ? zeros(Float32, batch, out_w) :
        compute_cast(Core.BFloat16, zeros(Float32, batch, out_w))
    return in_host, tgt_host
end

"""
Pre-compile the whole-step training executable for `freeze_selection` without consuming
batch inputs or mutating resident parameters, moments, beta products, or update count.
"""
function compute_prepare_training_step!(owner, freeze_selection::OptimizerFreezeSelection)
    _compute_require_active_owner(owner)
    model = owner.configuration.model_configuration
    active_d =
        backend_array(owner.backend, _compute_active_cohort_mask(model, freeze_selection))
    in_host, tgt_host = _compute_training_step_prototype_arrays(owner.configuration)
    in_d = backend_array(owner.backend, in_host)
    tgt_d = backend_array(owner.backend, tgt_host)
    opt_state = owner.optimizer_state
    return backend_execution_scope(owner.backend) do
        backend_prepare_step(
            owner.backend,
            _compute_whole_step_kernel!,
            owner.backend,
            owner.params,
            opt_state.moments,
            opt_state.first_beta_products,
            opt_state.second_beta_products,
            owner.run_status,
            owner.last_loss,
            in_d,
            tgt_d,
            active_d,
            opt_state.codebooks,
            owner.specs,
            owner.hyper,
            owner.loss_kind,
            owner.rms_epsilon;
            donate = true,
            sync = false,
        )
    end
end

function _compute_advance_host_lineage!(
    owner,
    freeze_selection::OptimizerFreezeSelection,
    identities,
    ledger_sha::String,
    event_sha::Union{Nothing,String},
    done::Int;
    record_transitions::Bool = false,
)
    transitions = record_transitions ? Vector{Tuple{String,String}}(undef, done) : nothing
    done == 0 && return transitions
    opt_state = owner.optimizer_state
    period = length(identities)
    last_incoming = owner.last_incoming_parameter_generation_id
    for offset = 1:done
        id_pair = identities[mod1(Int(owner.step_cursor) + offset, period)]
        sources = _OptimizerPhaseSources(
            owner.configuration,
            id_pair.input_sha256,
            id_pair.target_sha256,
            owner.initialization.sha256,
            ledger_sha,
            event_sha,
        )
        last_incoming = opt_state.parameter_generation_id.value
        opt_state.update_count += UInt64(1)
        opt_state.parameter_generation_id = _optimizer_resident_apply_generation(
            sources,
            opt_state.parameter_generation_id,
            opt_state.update_count,
            freeze_selection,
        )
        if transitions !== nothing
            transitions[offset] = (last_incoming, opt_state.parameter_generation_id.value)
        end
    end
    owner.last_incoming_parameter_generation_id = last_incoming
    owner.step_cursor += UInt64(done)
    return transitions
end

function _compute_finalize_run_status!(
    owner,
    freeze_selection::OptimizerFreezeSelection,
    identities,
    ledger_sha::String,
    event_sha::Union{Nothing,String},
    status_word::Int64,
    count::Int;
    step_losses::Union{Nothing,Vector{Float32}} = nothing,
    record_step_losses::Bool = false,
)
    status_kind, done = _compute_decode_run_status_word(status_word)
    transitions = _compute_advance_host_lineage!(
        owner,
        freeze_selection,
        identities,
        ledger_sha,
        event_sha,
        done;
        record_transitions = record_step_losses,
    )
    if status_kind === :subnormal
        throw(CapabilityRefused("reactant_subnormal_semantics_unavailable"))
    elseif status_kind !== :ok
        throw(
            OptimizerError(
                :nonfinite_update,
                "training run failed at step $(done + 1) after $(done) completed steps",
            ),
        )
    end
    done == count || throw(
        OptimizerError(
            :invalid_phase_authority,
            "training run completed count ($done) differs from requested ($count)",
        ),
    )
    if record_step_losses
        step_losses !== nothing && transitions !== nothing && length(step_losses) == done ||
            throw(
                OptimizerError(
                    :invalid_phase_authority,
                    "recorded step losses are incomplete for completed count ($done)",
                ),
            )
        step_records = Tuple(
            (;
                incoming_parameter_generation_id = transitions[idx][1],
                outgoing_parameter_generation_id = transitions[idx][2],
                loss = step_losses[idx],
            ) for idx = 1:done
        )
        return (;
            completed_steps = done,
            total_steps = Int(owner.step_cursor),
            parameter_generation_id = owner.optimizer_state.parameter_generation_id,
            step_records,
        )
    end
    return (;
        completed_steps = done,
        total_steps = Int(owner.step_cursor),
        parameter_generation_id = owner.optimizer_state.parameter_generation_id,
    )
end
