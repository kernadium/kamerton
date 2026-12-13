"""
Whole-step compiled training (`compute_train_step!` / `compute_train_run!`) composing
`engine` forward+backward with `optimizer` resident AdamW32 / Hybrid Blockwise Q8 updates
into ONE executable with `donated_args=:auto`, in-step conditional `select` rollback
(no A/B state slots), a sticky per-`RUN` device status word read once at the end of `RUN`
after synchronizing on the last-state dependency, and resident `compute_train_reset_neurons!`.
"""

mutable struct ComputeTrainOwner{
    Backend<:AbstractComputeBackend,
    Params<:ComputeModelParameters,
    OptState<:ComputeResidentOptimizerState,
    StatusArr<:AbstractVector,
    LossArr<:AbstractVector,
    Specs<:Tuple,
    LossKind<:Val,
}
    owner_id::UInt64
    backend::Backend
    configuration::ConfigurationRecord
    initialization::InitializationRecord
    params::Params
    optimizer_state::OptState
    run_status::StatusArr
    last_loss::LossArr
    specs::Specs
    hyper::_ComputeOptimizerHyperparameters
    loss_kind::LossKind
    rms_epsilon::Float32
    step_cursor::UInt64
    last_incoming_parameter_generation_id::Union{Nothing,String}
    transfer_counts::ComputeTrainTransferCounts
    _staged_batches::Vector{_ComputeStagedBatchEntry}
    retired::Bool
end

"""
Validate canonical FP32 source input and FP32/UInt32 source target `TensorView`s against
`owner.configuration`, derive (and authenticate any supplied) canonical source TensorPack
digests BEFORE casting or one-hot expansion, place their execution arrays privately onto
`owner.backend`, and return an immutable owner-bound `ComputeStagedBatchSlot` handle.
"""
function compute_place_training_batch(
    owner::ComputeTrainOwner,
    input_source::TensorView,
    target_source::TensorView;
    input_sha256::Union{Nothing,AbstractString} = nothing,
    target_sha256::Union{Nothing,AbstractString} = nothing,
)
    _compute_require_active_owner(owner)
    staged = _compute_prepare_staged_batch_arrays(
        owner.configuration,
        input_source,
        target_source,
        input_sha256,
        target_sha256;
        verify_derived = true,
    )
    return _compute_place_staged_batch(owner, staged)
end

"""
Decode and authenticate ordinary `RunnerArtifactPayload` input/target TensorPacks against
`owner.configuration`, preserve their original `reference.sha256` digests BEFORE casting
or one-hot expansion, place their execution arrays privately onto `owner.backend`, and
return an immutable owner-bound `ComputeStagedBatchSlot` handle.
"""
function compute_place_training_batch(
    owner::ComputeTrainOwner,
    input_artifact::RunnerArtifactPayload,
    target_artifact::RunnerArtifactPayload,
)
    _compute_require_active_owner(owner)
    staged = _compute_prepare_artifact_batch_arrays(
        owner.configuration,
        input_artifact,
        target_artifact,
    )
    return _compute_place_staged_batch(owner, staged)
end

"""
Load authenticated host parameters, optimizer state, and neuron reset ledger ONCE onto
`backend` to create a resident `ComputeTrainOwner` (`full_payload_uploads == 1`).
"""
function compute_load_training(
    backend::AbstractComputeBackend,
    configuration::ConfigurationRecord,
    parameters::AbstractParameterRegistry,
    state_and_ledger::OptimizerStateAndLedger;
    initialization::Union{Nothing,InitializationRecord} = nothing,
    last_reset_event = nothing,
)
    return _compute_load_training_on(
        _ -> backend,
        configuration,
        parameters,
        state_and_ledger;
        initialization,
        last_reset_event,
    )
end

"""Validate host state before selecting or opening the requested device."""
function _compute_load_training_on(
    select_backend::Function,
    configuration,
    parameters,
    state_and_ledger;
    initialization,
    last_reset_event = nothing,
)
    admitted = _compute_admit_training_load(
        configuration,
        parameters,
        state_and_ledger,
        initialization,
        last_reset_event,
    )
    backend = select_backend(configuration)
    specs = _compute_parameter_cohort_specs(admitted.model)
    hyper = _compute_optimizer_hyperparameters(admitted.opt_cfg)
    _uses_blockwise_q8(admitted.opt_cfg.optimizer_variant, admitted.model) &&
        _require_blockwise_q8_supported(backend)
    host_params = compute_parameters_from_registry(admitted.model, parameters)
    placed_params = compute_place_parameters(backend, host_params)
    placed_opt = compute_place_optimizer_state(
        backend,
        admitted.model,
        admitted.opt_cfg,
        admitted.expected_gen,
        state_and_ledger.optimizer_state,
        state_and_ledger.neuron_reset_generation_ledger;
        last_reset_event = admitted.reset_history,
    )
    run_status = backend_array(backend, Int64[0])
    last_loss = backend_array(backend, Float32[0.0f0])
    counts = ComputeTrainTransferCounts()
    counts.full_payload_uploads += UInt64(1)
    return ComputeTrainOwner(
        _next_compute_train_owner_id(),
        backend,
        configuration,
        admitted.init_rec,
        placed_params,
        placed_opt,
        run_status,
        last_loss,
        specs,
        hyper,
        admitted.loss_kind,
        Float32(admitted.model.rms_epsilon),
        UInt64(0),
        nothing,
        counts,
        _ComputeStagedBatchEntry[],
        false,
    )
end

"""
Single-executable whole-step kernel: forward + Enzyme/Enzyme-MLIR backward + whole-model
AdamW32 / Hybrid Blockwise Q8 update + sticky per-`RUN` status word + in-place conditional
`select` commit for `donated_args=:auto` (zero A/B state slots).

When `step_losses` and `slot_indices` are supplied (ordinary multi-step `train`), also
writes each committed step's scalar loss into slot `cur_word + 1` in-place with zero
per-step host transfers.
"""
function _compute_whole_step_kernel!(
    backend::AbstractComputeBackend,
    params::ComputeModelParameters,
    moments::Tuple,
    first_bp::AbstractVector,
    second_bp::AbstractVector,
    run_status::AbstractVector,
    last_loss::AbstractVector,
    input::AbstractMatrix,
    target::AbstractMatrix,
    active_cohorts::AbstractVector,
    codebooks::_ComputeQ8Codebooks,
    specs::Tuple,
    hyper::_ComputeOptimizerHyperparameters,
    loss_kind::Val,
    rms_epsilon::Float32,
    step_losses::Union{Nothing,AbstractVector} = nothing,
    slot_indices::Union{Nothing,AbstractVector} = nothing,
)
    cur_word = sum(run_status)
    prev_ok = cur_word >= Int64(0)
    inputs_ok = compute_all_finite(input, target) & _compute_model_params_all_finite(params)
    loss, _, grad_params, bwd_finite_ok, subnormal_ok = _compute_traced_loss_and_grad(
        backend,
        params,
        input,
        target,
        loss_kind,
        rms_epsilon,
    )
    param_tuple = _compute_params_to_tuple(params)
    grad_tuple = _compute_params_to_tuple(grad_params)
    cand_params, cand_moments, cand_bp1, cand_bp2, opt_ok =
        _compute_whole_model_optimizer_step(
            param_tuple,
            grad_tuple,
            moments,
            first_bp,
            second_bp,
            active_cohorts,
            codebooks,
            specs,
            hyper,
        )
    step_finite_ok = inputs_ok & bwd_finite_ok & opt_ok
    step_ok = subnormal_ok & step_finite_ok
    commit_ok = prev_ok & step_ok
    _compute_commit_optimizer_state!(
        commit_ok,
        param_tuple,
        cand_params,
        moments,
        cand_moments,
        first_bp,
        cand_bp1,
        second_bp,
        cand_bp2,
    )
    fail_word = ifelse(
        !step_finite_ok,
        -(cur_word + Int64(1)),
        -(cur_word + Int64(1) + _COMPUTE_RUN_STATUS_SUBNORMAL_BIAS),
    )
    next_word = ifelse(prev_ok, ifelse(step_ok, cur_word + Int64(1), fail_word), cur_word)
    run_status .= next_word
    last_loss .= ifelse.(commit_ok, loss, last_loss)
    if step_losses !== nothing && slot_indices !== nothing
        step_losses .= ifelse.(
            commit_ok .& (slot_indices .== (cur_word + Int64(1))),
            loss,
            step_losses,
        )
    end
    return nothing
end

"""
Execute `count` cyclic training steps inside ONE `RUN` using a single compiled whole-step
executable (`donated_args=:auto`, `sync=false`) with zero full-payload host transfers and
a sticky device status word read ONCE at the end of the `RUN` after synchronizing on the
last-state buffers.

When `record_step_losses=true` (ordinary multi-step `train`), allocates ONE device loss
buffer of length `count`, reads it ONCE at end of `RUN`, and returns per-step `step_records`
carrying exact `(incoming_parameter_generation_id, outgoing_parameter_generation_id, loss)`.
"""
function compute_train_run!(
    owner::ComputeTrainOwner,
    batches,
    freeze_selection::OptimizerFreezeSelection;
    count::Int = length(batches),
    batch_identities = nothing,
    record_step_losses::Bool = false,
)
    _compute_require_active_owner(owner)
    count >= 1 || throw(ConfigurationError("training RUN requires count >= 1"))
    isempty(batches) &&
        throw(ConfigurationError("training RUN requires at least one batch"))
    opt_state = owner.optimizer_state
    opt_state.update_count <= typemax(UInt64) - UInt64(count) || throw(
        OptimizerError(:update_count_exhausted, "optimizer update count is exhausted"),
    )
    entries, identities = _compute_validate_run_batches(owner, batches, batch_identities)
    model = owner.configuration.model_configuration
    opt_cfg = _compute_require_training_optimizer_config(owner.configuration)
    ledger_sha, event_sha = _compute_validate_run_phase_sources(
        owner.configuration,
        model,
        opt_cfg,
        owner.initialization,
        opt_state.neuron_reset_generation_ledger,
        opt_state.last_reset_event,
        identities,
    )
    active_mask = _compute_active_cohort_mask(model, freeze_selection)
    try
        active_d = backend_array(owner.backend, active_mask)
        owner.run_status = backend_array(owner.backend, Int64[0])
        step_losses_d =
            record_step_losses ? backend_array(owner.backend, zeros(Float32, count)) :
            nothing
        extra_args =
            step_losses_d === nothing ? () :
            (step_losses_d, backend_array(owner.backend, Int64.(1:count)))
        _compute_execute_run_loop!(owner, entries, active_d, count, extra_args)
        # Wait directly on the last-state buffers produced by the final step before status read / ACK.
        _compute_synchronize_train_state(
            owner,
            step_losses_d === nothing ? () : (step_losses_d,),
        )
        status_word = Int64(only(backend_to_host(owner.backend, owner.run_status)))
        owner.transfer_counts.status_word_reads += UInt64(1)
        step_losses_host = nothing
        if step_losses_d !== nothing && status_word >= Int64(0)
            step_losses_host =
                Vector{Float32}(backend_to_host(owner.backend, step_losses_d))
            owner.transfer_counts.loss_scalar_reads += UInt64(1)
        end
        return _compute_finalize_run_status!(
            owner,
            freeze_selection,
            identities,
            ledger_sha,
            event_sha,
            status_word,
            count;
            step_losses = step_losses_host,
            record_step_losses,
        )
    catch
        owner.retired = true
        rethrow()
    end
end

"""Execute one single compiled whole-step training step on `owner` using an owner-bound slot."""
function compute_train_step!(
    owner::ComputeTrainOwner,
    batch::ComputeStagedBatchSlot,
    freeze_selection::OptimizerFreezeSelection;
    input_sha256::Union{Nothing,AbstractString} = nothing,
    target_sha256::Union{Nothing,AbstractString} = nothing,
)
    _compute_require_active_owner(owner)
    (input_sha256 === nothing) == (target_sha256 === nothing) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "step digests must be supplied together or omitted together",
        ),
    )
    ids =
        input_sha256 === nothing ? nothing :
        ((; input_sha256 = String(input_sha256), target_sha256 = String(target_sha256)),)
    return compute_train_run!(
        owner,
        (batch,),
        freeze_selection;
        count = 1,
        batch_identities = ids,
    )
end

"""Authenticate canonical source `TensorView`s, place onto `owner.backend`, and execute one step."""
function compute_train_step!(
    owner::ComputeTrainOwner,
    input_source::TensorView,
    target_source::TensorView,
    freeze_selection::OptimizerFreezeSelection;
    input_sha256::Union{Nothing,AbstractString} = nothing,
    target_sha256::Union{Nothing,AbstractString} = nothing,
)
    _compute_require_active_owner(owner)
    batch = compute_place_training_batch(
        owner,
        input_source,
        target_source;
        input_sha256,
        target_sha256,
    )
    try
        return compute_train_run!(owner, (batch,), freeze_selection; count = 1)
    finally
        length(owner._staged_batches) == batch.slot_index && pop!(owner._staged_batches)
    end
end

function compute_train_step!(
    owner::ComputeTrainOwner,
    ::AbstractMatrix,
    ::AbstractMatrix,
    ::OptimizerFreezeSelection;
    input_sha256::Union{Nothing,AbstractString} = nothing,
    target_sha256::Union{Nothing,AbstractString} = nothing,
)
    _compute_require_active_owner(owner)
    throw(
        OptimizerError(
            :invalid_phase_authority,
            "compute_train_step! requires an owner-bound ComputeStagedBatchSlot or canonical source TensorViews",
        ),
    )
end

"""Read the single scalar `Float32` loss retained on device (called once at `FINISH`)."""
function compute_train_read_last_loss(owner::ComputeTrainOwner)
    _compute_require_active_owner(owner)
    _compute_synchronize_train_state(owner)
    owner.transfer_counts.loss_scalar_reads += UInt64(1)
    return Float32(only(backend_to_host(owner.backend, owner.last_loss)))
end

"""Materialize the resident parameters and optimizer state + ledger to host (called at `FINISH`)."""
function compute_train_dump_state(owner::ComputeTrainOwner)
    _compute_require_active_owner(owner)
    _compute_synchronize_train_state(owner)
    model = owner.configuration.model_configuration
    opt_cfg = _compute_require_training_optimizer_config(owner.configuration)
    owner.transfer_counts.full_payload_downloads += UInt64(1)
    flat_host =
        _compute_host_flat_params(owner.backend, _compute_params_to_tuple(owner.params))
    registry = _parameter_registry_from_values(
        model,
        flat_host,
        owner.optimizer_state.parameter_generation_id,
    )
    _validate_parameter_registry(model, registry)
    state_and_ledger = compute_optimizer_state_to_host(
        owner.backend,
        model,
        opt_cfg,
        owner.optimizer_state,
    )
    return (; parameter_registry = registry, state_and_ledger)
end

"""Execute a fail-closed resident `reset-neurons` transaction on `owner`."""
function compute_train_reset_neurons!(
    owner::ComputeTrainOwner,
    selected_coordinates,
    authorities::OptimizerResetAuthorityValues,
    material_provider::AbstractOptimizerResetMaterialProvider,
)
    _compute_require_active_owner(owner)
    _compute_require_reset_lineage_authorities(owner, authorities)
    _compute_synchronize_train_state(owner)
    model = owner.configuration.model_configuration
    opt_cfg = _compute_require_training_optimizer_config(owner.configuration)
    expected_cfg_sha = bytes2hex(sha256(serialize_configuration(owner.configuration)))
    result = compute_reset_neurons(
        owner.backend,
        model,
        opt_cfg,
        expected_cfg_sha,
        _compute_params_to_tuple(owner.params),
        owner.optimizer_state,
        selected_coordinates,
        authorities,
        material_provider,
    )
    result.resident_state.last_reset_event = _native_reset_history(
        owner.configuration,
        owner.initialization,
        result.resident_state.neuron_reset_generation_ledger,
        opt_cfg.optimizer_variant,
        result.candidate,
    )
    owner.params = _compute_tuple_to_params(model, result.resident_params)
    owner.optimizer_state = result.resident_state
    return result.candidate
end

_runner_resident_candidate(owner::ComputeTrainOwner, _checkpoint_candidate) =
    compute_train_dump_state(owner)

_runner_resident_training_products(
    request::RunnerRequest,
    sources,
    owner::ComputeTrainOwner;
    owned_runtime = nothing,
) = _compute_resident_training_products(request, sources, owner)

_runner_prepare_resident_training_session(
    request,
    sources,
    owner::ComputeTrainOwner;
    owned_runtime = nothing,
) = _compute_prepare_resident_training_session(request, sources, owner)
