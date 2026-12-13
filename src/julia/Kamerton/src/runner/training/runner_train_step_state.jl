"""Decode one supplied lineage or freeze artifact; malformation is an artifact failure (exit 4)."""
function _runner_optimizer_persisted(decode, role::String)
    try
        return decode()
    catch error
        error isa Union{OptimizerError,ConfigurationError,TensorPackFormatError} ||
            rethrow()
        throw(
            OptimizerError(
                :invalid_persisted_state,
                "$role is not an authentic artifact: " * sprint(showerror, error),
            ),
        )
    end
end

"""
The request-local freeze authority: exact canonical {"frozen_cohort_ordinals":[...]} bytes. The leaf
is request data, not persisted state (PROTOCOL-001 freeze_selection_leaf.lifetime): an unreadable
or noncanonical container is exit 4, a well-formed leaf with a wrong field or value is exit 2.
"""
function _runner_freeze_selection(
    model::ModelConfiguration,
    artifact::RunnerArtifactPayload,
)
    bytes = Vector{UInt8}(codeunits(artifact.bytes))
    document = try
        _parse_json(bytes)
    catch error
        error isa ConfigurationError || rethrow()
        throw(
            RunnerError(
                :invalid_input_encoding,
                "freeze selection is not strict JSON: " * error.message,
            ),
        )
    end
    _canonical_json(document) == bytes || throw(
        RunnerError(
            :invalid_input_encoding,
            "freeze selection is not canonical RFC 8785 JSON",
        ),
    )
    ordinals =
        document isa _JsonObject &&
        length(document.members) == 1 &&
        only(document.members).first == "frozen_cohort_ordinals" ?
        only(document.members).second : nothing
    ordinals isa Vector &&
    all(value -> value isa String && occursin(r"^(?:0|[1-9][0-9]*)\z", value), ordinals) ||
        throw(
            RunnerError(
                :invalid_request,
                "freeze selection must hold exactly frozen_cohort_ordinals as canonical unsigned decimal strings",
            ),
        )
    parsed = map(ordinals) do value
        ordinal = tryparse(UInt64, value)
        ordinal === nothing && throw(
            RunnerError(:invalid_request, "frozen cohort ordinal overflows uint64"),
        )
        ordinal
    end
    return OptimizerFreezeSelection(model, parsed)
end

"""Authenticate initial or producer-bound training state and its request-local freeze selection."""
function _runner_train_step_state(configuration::ConfigurationRecord, artifacts::Dict)
    admitted = _runner_training_state(configuration, artifacts)
    return (;
        admitted...,
        freeze = _runner_freeze_selection(
            configuration.model_configuration,
            artifacts["freeze_selection"],
        ),
    )
end

"""
The initial training state of `initialization`: its initial parameters and optimizer payload, update
count zero and an empty reset ledger (`parameter_generation_authority.initialization`).
"""
function _runner_initial_training_state(
    initialization::InitializationRecord,
    state::OptimizerStateAndLedger,
    parameters::RunnerArtifactReference,
    state_tensorpack::RunnerArtifactReference,
)
    initial_state = initialization.initial_state_tensorpack_or_null
    return initial_state !== nothing &&
           isempty(state.neuron_reset_generation_ledger.entries) &&
           state.optimizer_state.cohort_ages.update_count == 0 &&
           (parameters.byte_count, parameters.sha256) == (
               initialization.parameter_tensorpack.byte_count,
               initialization.parameter_tensorpack.sha256,
           ) &&
           (state_tensorpack.byte_count, state_tensorpack.sha256) ==
           (initial_state.byte_count, initial_state.sha256)
end

function _compute_require_active_owner(owner)
    owner.retired && throw(
        OptimizerError(
            :invalid_phase_authority,
            "training owner is retired after a previous execution failure",
        ),
    )
    return nothing
end

function _compute_place_staged_batch(owner, staged)
    slot_idx = length(owner._staged_batches) + 1
    _compute_validate_staged_batch_fields(
        owner.configuration,
        staged.input_host,
        staged.target_host,
        staged.input_sha256,
        staged.target_sha256,
        staged.compute_dtype,
        staged.loss_identity,
        slot_idx,
    )
    entry = _ComputeStagedBatchEntry(
        backend_array(owner.backend, staged.input_host),
        backend_array(owner.backend, staged.target_host),
        staged.input_sha256,
        staged.target_sha256,
        staged.compute_dtype,
        staged.loss_identity,
        Val(:owned),
    )
    push!(owner._staged_batches, entry)
    return ComputeStagedBatchSlot(
        owner.owner_id,
        slot_idx,
        entry.input_sha256,
        entry.target_sha256,
        Val(:owned),
    )
end

function _compute_execute_run_loop!(
    owner,
    batches,
    active_d::AbstractVector,
    count::Int,
    extra_args::Tuple = (),
)
    opt_state = owner.optimizer_state
    step_fn = backend_compile_step(
        owner.backend,
        _compute_whole_step_kernel!;
        donate = true,
        sync = false,
    )
    period = length(batches)
    backend_execution_scope(owner.backend) do
        for offset = 1:count
            slot = mod1(Int(owner.step_cursor) + offset, period)
            batch = batches[slot]
            step_fn(
                owner.backend,
                owner.params,
                opt_state.moments,
                opt_state.first_beta_products,
                opt_state.second_beta_products,
                owner.run_status,
                owner.last_loss,
                batch.input,
                batch.target,
                active_d,
                opt_state.codebooks,
                owner.specs,
                owner.hyper,
                owner.loss_kind,
                owner.rms_epsilon,
                extra_args...,
            )
        end
    end
    return nothing
end

function _compute_train_step_records_from_run(
    artifacts::Dict,
    ordinals,
    step_records::Tuple,
)
    return Any[
        _runner_train_step_record(
            artifacts,
            ordinals[idx];
            incoming = step_records[idx].incoming_parameter_generation_id,
            loss = step_records[idx].loss,
            outgoing = step_records[idx].outgoing_parameter_generation_id,
        ) for idx in eachindex(ordinals)
    ]
end

function _compute_stage_train_slots(owner, artifacts::Dict, ordinals)
    return Tuple(
        compute_place_training_batch(
            owner,
            artifacts["step_$(ordinal)_input"],
            artifacts["step_$(ordinal)_target"],
        ) for ordinal in ordinals
    )
end

function _compute_resident_training_products(request::RunnerRequest, sources, owner)
    request.verb == "train" || throw(
        RunnerError(
            :operation_not_implemented,
            "compute resident training products require train",
        ),
    )
    isempty(_runner_capture_groups(sources)) || throw(
        RunnerError(
            :operation_not_implemented,
            "capture preparation supports one train-step only",
        ),
    )
    admitted, artifacts, ordinals = sources.admitted, sources.artifacts, sources.ordinals
    slots = _compute_stage_train_slots(owner, artifacts, ordinals)
    run_res = compute_train_run!(
        owner,
        slots,
        admitted.freeze;
        count = length(slots),
        record_step_losses = true,
    )
    steps = _compute_train_step_records_from_run(artifacts, ordinals, run_res.step_records)
    return (; candidate = compute_train_dump_state(owner), steps)
end

function _compute_cyclic_training_session(request, sources, owner, slots)
    admitted, artifacts, ordinals = sources.admitted, sources.artifacts, sources.ordinals
    work_limit = sources.cyclic_step_limit::Int
    function run(count)
        compute_train_run!(
            owner,
            slots,
            admitted.freeze;
            count = Int(count),
            record_step_losses = false,
        )
        return Int(owner.step_cursor)
    end
    function finish()
        total = Int(owner.step_cursor)
        ordinal = ordinals[mod1(total, length(ordinals))]
        final_step = _runner_train_step_record(
            artifacts,
            ordinal;
            incoming = owner.last_incoming_parameter_generation_id::String,
            loss = compute_train_read_last_loss(owner),
            outgoing = owner.optimizer_state.parameter_generation_id.value,
        )
        return _runner_cyclic_train_result(
            request,
            owner.configuration,
            artifacts,
            admitted,
            compute_train_dump_state(owner),
            final_step,
            total,
        )
    end
    return (; work_limit, allows_positive_prefix = true, run, finish)
end

function _compute_linear_training_session(request, sources, owner, slots)
    admitted, artifacts, ordinals = sources.admitted, sources.artifacts, sources.ordinals
    steps = Any[]
    function run(count)
        start_step = Int(owner.step_cursor)
        run_res = compute_train_run!(
            owner,
            slots,
            admitted.freeze;
            count = Int(count),
            record_step_losses = true,
        )
        slice_ordinals = ordinals[(start_step+1):(start_step+Int(count))]
        append!(
            steps,
            _compute_train_step_records_from_run(
                artifacts,
                slice_ordinals,
                run_res.step_records,
            ),
        )
        return Int(owner.step_cursor)
    end
    function finish()
        return _runner_train_result(
            request,
            owner.configuration,
            artifacts,
            admitted,
            compute_train_dump_state(owner),
            steps,
        )
    end
    return (; work_limit = length(ordinals), allows_positive_prefix = false, run, finish)
end

function _compute_prepare_resident_training_session(request, sources, owner)
    slots = _compute_stage_train_slots(owner, sources.artifacts, sources.ordinals)
    sources.cyclic_step_limit !== nothing &&
        return _compute_cyclic_training_session(request, sources, owner, slots)
    return _compute_linear_training_session(request, sources, owner, slots)
end
