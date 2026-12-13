"""Compact historical reset authority with no parameter, moment or allocation owner."""
struct _NativeResetHistory
    event::OptimizerResetEvent
    event_payload::String
    event_sha256::String
end

function _native_require_reset_event_binding(
    event,
    last_reset_event,
    initialization,
    optimizer_variant,
    ledger_sha,
)
    _require_native_reset_event_identities(event)
    payload = _encode_reset_event(event)
    String(copy(payload)) == last_reset_event.event_payload &&
    bytes2hex(sha256(payload)) == last_reset_event.event_sha256 &&
    event.initialization_event_identity_sha256 == initialization.sha256 &&
    event.parameter_seed ==
    "0x" * string(initialization.parameter_seed; base = 16, pad = 16) &&
    event.optimizer_variant === optimizer_variant &&
    event.post_generation_ledger_sha256 == ledger_sha || throw(
        OptimizerError(
            :invalid_phase_authority,
            "last reset event differs from authenticated current lineage",
        ),
    )
    # The event's parameter generation is historical: later updates must not be
    # compared to its post-reset generation or cause reset replay.
    isempty(event.selected_slices) && throw(
        OptimizerError(:invalid_phase_authority, "last reset event has no selected slices"),
    )
    return nothing
end

function _native_require_reset_event_selections(event, model, ledger)
    previous = nothing
    for slice in event.selected_slices
        _require_native_reset_slice_fields(slice)
        coordinate = (slice.block_number, slice.intermediate_index)
        previous === nothing ||
            isless(previous, coordinate) ||
            throw(
                OptimizerError(
                    :invalid_phase_authority,
                    "last reset event coordinates are not canonical",
                ),
            )
        ordinal = _intermediate_cohort_ordinal(
            model,
            slice.block_number,
            slice.intermediate_index,
        )
        slice.update_cohort_ordinal == ordinal && any(
            entry ->
                (entry.block_number, entry.intermediate_index) == coordinate &&
                entry.neuron_reset_generation == slice.neuron_reset_generation,
            ledger.entries,
        ) || throw(
            OptimizerError(
                :invalid_phase_authority,
                "last reset event selection differs from ledger",
            ),
        )
        previous = coordinate
    end
    return nothing
end

function _native_apply_lineage(
    configuration::ConfigurationRecord,
    initialization::InitializationRecord,
    ledger::NeuronResetGenerationLedger,
    optimizer_variant::Symbol,
    last_reset_event,
)
    model = configuration.model_configuration
    _require_initialization_record(model, initialization)
    initialization.initial_state_tensorpack_or_null !== nothing || throw(
        OptimizerError(
            :invalid_phase_authority,
            "training requires initialization state lineage",
        ),
    )
    _validate_ledger(model, ledger)
    ledger.initialization_event_identity_sha256 == initialization.sha256 || throw(
        OptimizerError(
            :invalid_phase_authority,
            "ledger and initialization lineage differ",
        ),
    )
    ledger_sha = bytes2hex(sha256(_encode_neuron_reset_ledger(model, ledger)))
    if isempty(ledger.entries)
        last_reset_event === nothing || throw(
            OptimizerError(
                :invalid_phase_authority,
                "empty reset ledger forbids last-reset-event authority",
            ),
        )
        return ledger_sha, nothing
    end
    last_reset_event isa Union{OptimizerResetCandidate,_NativeResetHistory} || throw(
        OptimizerError(
            :invalid_phase_authority,
            "nonempty reset ledger requires the authenticated original native reset event",
        ),
    )
    event = last_reset_event.event
    _native_require_reset_event_binding(
        event,
        last_reset_event,
        initialization,
        optimizer_variant,
        ledger_sha,
    )
    _native_require_reset_event_selections(event, model, ledger)
    return ledger_sha, last_reset_event.event_sha256
end

"""Authenticate history at admission, then retain only the existing event's scalar metadata."""
function _native_reset_history(
    configuration::ConfigurationRecord,
    initialization::InitializationRecord,
    ledger::NeuronResetGenerationLedger,
    optimizer_variant::Symbol,
    authority,
)
    _native_apply_lineage(
        configuration,
        initialization,
        ledger,
        optimizer_variant,
        authority,
    )
    authority === nothing && return nothing
    event = authority.event
    # Copy the closed event fields, never a candidate or an extensible caller tuple.
    # In particular, no historical parameter/state allocation remains reachable.
    selections = Tuple(
        (
            block_number = slice.block_number,
            intermediate_index = slice.intermediate_index,
            neuron_reset_generation = slice.neuron_reset_generation,
            update_cohort_ordinal = slice.update_cohort_ordinal,
            up_projection_row_sha256 = String(slice.up_projection_row_sha256),
            gate_projection_row_sha256 = String(slice.gate_projection_row_sha256),
            down_projection_column_sha256 = String(slice.down_projection_column_sha256),
        ) for slice in event.selected_slices
    )
    compact_event = OptimizerResetEvent(
        event.action_identity_sha256,
        event.initialization_event_identity_sha256,
        event.policy_identity_sha256,
        event.parameter_seed,
        event.optimizer_variant,
        selections,
        event.pre_parameter_generation_id,
        event.post_parameter_generation_id,
        event.pre_generation_ledger_sha256,
        event.post_generation_ledger_sha256,
    )
    return _NativeResetHistory(
        compact_event,
        authority.event_payload,
        authority.event_sha256,
    )
end

function _require_native_reset_event_identities(event)
    all(
        _is_sha256,
        (
            event.action_identity_sha256,
            event.initialization_event_identity_sha256,
            event.pre_parameter_generation_id,
            event.post_parameter_generation_id,
            event.pre_generation_ledger_sha256,
            event.post_generation_ledger_sha256,
        ),
    ) && (
        event.policy_identity_sha256 === nothing ||
        _is_sha256(event.policy_identity_sha256)
    ) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "last reset event contains a malformed identity",
        ),
    )
    return nothing
end

function _require_native_reset_slice_fields(slice)
    slice.block_number isa UInt64 &&
    slice.intermediate_index isa UInt64 &&
    slice.update_cohort_ordinal isa UInt64 &&
    slice.neuron_reset_generation isa UInt32 &&
    all(
        _is_sha256,
        (
            slice.up_projection_row_sha256,
            slice.gate_projection_row_sha256,
            slice.down_projection_column_sha256,
        ),
    ) || throw(
        OptimizerError(
            :invalid_phase_authority,
            "last reset event contains a malformed selection",
        ),
    )
    return nothing
end
