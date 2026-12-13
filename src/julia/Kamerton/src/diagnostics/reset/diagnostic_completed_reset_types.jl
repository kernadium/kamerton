const _COMPLETED_RESET_SNAPSHOT_SCHEMA = "kamerton.educational-completed-reset-snapshot/v1"
const _COMPLETED_RESET_BINARY32 = "binary32"
const _COMPLETED_RESET_BLOCKWISE_Q8 = "blockwise_q8"
# contract: OPT-STATE-001 block_layout.block_size, as in the optimizer state it snapshots.
const _COMPLETED_RESET_Q8_BLOCK_SIZE = 256
const _COMPLETED_RESET_Q8_ELEMENT_THRESHOLD = UInt64(4096)
const _COMPLETED_RESET_MAXIMUM_GENERATION = 30_023_997

struct CompletedResetBinary32Payload
    bits::Tuple{Vararg{UInt32}}
    sha256::String

    function CompletedResetBinary32Payload(bits, sha256::AbstractString)
        bits isa Tuple ||
            bits isa AbstractVector ||
            throw(
                DiagnosticError(
                    :invalid_completed_reset,
                    "completed-reset binary32 payload must be finite",
                ),
            )
        all(
            value ->
                value isa Integer && !(value isa Bool) && 0 <= value <= typemax(UInt32),
            bits,
        ) || throw(
            DiagnosticError(
                :invalid_completed_reset,
                "completed-reset binary32 payload contains an invalid bit image",
            ),
        )
        new(Tuple(UInt32(value) for value in bits), String(sha256))
    end
end

struct CompletedResetBytePayload
    bytes::Tuple{Vararg{UInt8}}
    sha256::String

    function CompletedResetBytePayload(bytes, sha256::AbstractString)
        bytes isa Tuple ||
            bytes isa AbstractVector ||
            throw(
                DiagnosticError(
                    :invalid_completed_reset,
                    "completed-reset byte payload must be finite",
                ),
            )
        all(value -> value isa Integer && !(value isa Bool) && 0 <= value <= 255, bytes) ||
            throw(
                DiagnosticError(
                    :invalid_completed_reset,
                    "completed-reset byte payload contains an invalid byte",
                ),
            )
        new(Tuple(UInt8(value) for value in bytes), String(sha256))
    end
end

struct CompletedResetMomentSnapshot
    representation_id::String
    binary32::Union{Nothing,CompletedResetBinary32Payload}
    codes::Union{Nothing,CompletedResetBytePayload}
    scales::Union{Nothing,CompletedResetBinary32Payload}
end

struct CompletedResetParameterSnapshot
    canonical_name::String
    dimensions::Tuple{Vararg{UInt64}}
    parameter::CompletedResetBinary32Payload
    first_moment::CompletedResetMomentSnapshot
    second_moment::CompletedResetMomentSnapshot

    function CompletedResetParameterSnapshot(
        canonical_name::AbstractString,
        dimensions,
        parameter::CompletedResetBinary32Payload,
        first_moment::CompletedResetMomentSnapshot,
        second_moment::CompletedResetMomentSnapshot,
    )
        dimensions isa Tuple ||
            dimensions isa AbstractVector ||
            throw(
                DiagnosticError(
                    :invalid_completed_reset,
                    "completed-reset parameter dimensions must be finite",
                ),
            )
        all(value -> value isa Integer && !(value isa Bool) && value > 0, dimensions) ||
            throw(
                DiagnosticError(
                    :invalid_completed_reset,
                    "completed-reset parameter dimensions must be positive",
                ),
            )
        all(value -> value <= typemax(UInt64), dimensions) || throw(
            DiagnosticError(
                :invalid_completed_reset,
                "completed-reset parameter dimension exceeds unsigned 64-bit representation",
            ),
        )
        new(
            String(canonical_name),
            Tuple(UInt64(value) for value in dimensions),
            parameter,
            first_moment,
            second_moment,
        )
    end
end

struct CompletedResetCohortSnapshot
    first_beta_product::CompletedResetBinary32Payload
    second_beta_product::CompletedResetBinary32Payload
    update_count::UInt64

    function CompletedResetCohortSnapshot(
        first_beta_product::CompletedResetBinary32Payload,
        second_beta_product::CompletedResetBinary32Payload,
        update_count,
    )
        count = _diagnostic_checked_uint64(
            update_count,
            :invalid_completed_reset,
            "completed-reset update count must be an unsigned 64-bit integer",
        )
        new(first_beta_product, second_beta_product, count)
    end
end

struct CompletedResetLedgerEntrySnapshot
    block_number::Int
    intermediate_index::Int
    reset_generation::Int

    function CompletedResetLedgerEntrySnapshot(
        block_number,
        intermediate_index,
        reset_generation,
    )
        block = _diagnostic_checked_int(
            block_number,
            typemin(Int),
            typemax(Int),
            :invalid_completed_reset,
            "completed-reset ledger block number exceeds local integer representation",
        )
        intermediate = _diagnostic_checked_int(
            intermediate_index,
            typemin(Int),
            typemax(Int),
            :invalid_completed_reset,
            "completed-reset ledger intermediate index exceeds local integer representation",
        )
        generation = _diagnostic_checked_int(
            reset_generation,
            typemin(Int),
            typemax(Int),
            :invalid_completed_reset,
            "completed-reset ledger generation exceeds local integer representation",
        )
        new(block, intermediate, generation)
    end
end

struct CompletedResetLedgerSnapshot
    initialization_identity_sha256::String
    entries::Tuple{Vararg{CompletedResetLedgerEntrySnapshot}}
    canonical_payload::Tuple{Vararg{UInt8}}
    payload_sha256::String

    function CompletedResetLedgerSnapshot(
        initialization_identity_sha256::AbstractString,
        entries,
        canonical_payload,
        payload_sha256::AbstractString,
    )
        entries isa Tuple ||
            entries isa AbstractVector ||
            throw(
                DiagnosticError(
                    :invalid_completed_reset,
                    "completed-reset ledger entries must be finite",
                ),
            )
        all(value -> value isa CompletedResetLedgerEntrySnapshot, entries) || throw(
            DiagnosticError(
                :invalid_completed_reset,
                "completed-reset ledger entry is invalid",
            ),
        )
        payload = CompletedResetBytePayload(canonical_payload, payload_sha256)
        new(
            String(initialization_identity_sha256),
            Tuple(entries),
            payload.bytes,
            String(payload_sha256),
        )
    end
end

struct CompletedResetEventSliceSnapshot
    block_number::Int
    intermediate_index::Int
    update_cohort_ordinal::UInt64
    reset_generation::Int
    up_projection_row_sha256::String
    gate_projection_row_sha256::String
    down_projection_column_sha256::String

    function CompletedResetEventSliceSnapshot(
        block_number,
        intermediate_index,
        update_cohort_ordinal,
        reset_generation,
        up_projection_row_sha256::AbstractString,
        gate_projection_row_sha256::AbstractString,
        down_projection_column_sha256::AbstractString,
    )
        block = _diagnostic_checked_int(
            block_number,
            typemin(Int),
            typemax(Int),
            :invalid_completed_reset,
            "completed-reset event block number exceeds local integer representation",
        )
        intermediate = _diagnostic_checked_int(
            intermediate_index,
            typemin(Int),
            typemax(Int),
            :invalid_completed_reset,
            "completed-reset event intermediate index exceeds local integer representation",
        )
        cohort = _diagnostic_checked_uint64(
            update_cohort_ordinal,
            :invalid_completed_reset,
            "completed-reset event cohort must be an unsigned 64-bit integer",
        )
        generation = _diagnostic_checked_int(
            reset_generation,
            typemin(Int),
            typemax(Int),
            :invalid_completed_reset,
            "completed-reset event generation exceeds local integer representation",
        )
        new(
            block,
            intermediate,
            cohort,
            generation,
            String(up_projection_row_sha256),
            String(gate_projection_row_sha256),
            String(down_projection_column_sha256),
        )
    end
end

Base.:(==)(
    left::CompletedResetEventSliceSnapshot,
    right::CompletedResetEventSliceSnapshot,
) =
    left.block_number == right.block_number &&
    left.intermediate_index == right.intermediate_index &&
    left.update_cohort_ordinal == right.update_cohort_ordinal &&
    left.reset_generation == right.reset_generation &&
    left.up_projection_row_sha256 == right.up_projection_row_sha256 &&
    left.gate_projection_row_sha256 == right.gate_projection_row_sha256 &&
    left.down_projection_column_sha256 == right.down_projection_column_sha256

struct CompletedResetEventSnapshot
    action_identity_sha256::String
    initialization_identity_sha256::String
    policy_identity_sha256::Union{Nothing,String}
    parameter_seed::String
    optimizer_variant_id::String
    selected_slices::Tuple{Vararg{CompletedResetEventSliceSnapshot}}
    pre_parameter_generation_id::String
    post_parameter_generation_id::String
    pre_ledger_sha256::String
    post_ledger_sha256::String
    canonical_payload::Tuple{Vararg{UInt8}}
    payload_sha256::String

    function CompletedResetEventSnapshot(;
        action_identity_sha256,
        initialization_identity_sha256,
        policy_identity_sha256 = nothing,
        parameter_seed,
        optimizer_variant_id,
        selected_slices,
        pre_parameter_generation_id,
        post_parameter_generation_id,
        pre_ledger_sha256,
        post_ledger_sha256,
        canonical_payload,
        payload_sha256,
    )
        selected_slices isa Tuple ||
            selected_slices isa AbstractVector ||
            throw(
                DiagnosticError(
                    :invalid_completed_reset,
                    "reset event slices must be finite",
                ),
            )
        all(value -> value isa CompletedResetEventSliceSnapshot, selected_slices) ||
            throw(DiagnosticError(:invalid_completed_reset, "reset event slice is invalid"))
        payload = CompletedResetBytePayload(canonical_payload, String(payload_sha256))
        new(
            String(action_identity_sha256),
            String(initialization_identity_sha256),
            policy_identity_sha256 === nothing ? nothing : String(policy_identity_sha256),
            String(parameter_seed),
            String(optimizer_variant_id),
            Tuple(selected_slices),
            String(pre_parameter_generation_id),
            String(post_parameter_generation_id),
            String(pre_ledger_sha256),
            String(post_ledger_sha256),
            payload.bytes,
            String(payload_sha256),
        )
    end
end

struct CompletedResetStateSnapshot
    schema::String
    configuration_sha256::String
    parameter_generation_id::String
    optimizer_variant_id::String
    parameters::Tuple{Vararg{CompletedResetParameterSnapshot}}
    cohorts::CompletedResetCohortSnapshot
    ledger::CompletedResetLedgerSnapshot
    last_reset_event::Union{Nothing,CompletedResetEventSnapshot}

    function CompletedResetStateSnapshot(;
        schema,
        configuration_sha256,
        parameter_generation_id,
        optimizer_variant_id,
        parameters,
        cohorts,
        ledger,
        last_reset_event = nothing,
    )
        parameters isa Tuple ||
            parameters isa AbstractVector ||
            throw(
                DiagnosticError(
                    :invalid_completed_reset,
                    "completed-reset parameters must be finite",
                ),
            )
        all(value -> value isa CompletedResetParameterSnapshot, parameters) || throw(
            DiagnosticError(
                :invalid_completed_reset,
                "completed-reset parameter is invalid",
            ),
        )
        new(
            String(schema),
            String(configuration_sha256),
            String(parameter_generation_id),
            String(optimizer_variant_id),
            Tuple(parameters),
            cohorts,
            ledger,
            last_reset_event,
        )
    end
end

abstract type AbstractCompletedResetSnapshotSource end
capture_completed_reset_snapshot(::AbstractCompletedResetSnapshotSource) = throw(
    DiagnosticError(
        :invalid_completed_reset,
        "completed-reset snapshot source refused capture",
    ),
)

struct CompletedResetMaterialReplayRequest
    configuration_sha256::String
    current_parameter_generation_id::String
    parameter_seed::String
    initialization_identity_sha256::String
    selected_slices::Tuple{Vararg{CompletedResetEventSliceSnapshot}}
end

struct CompletedResetMaterialSlice
    selection::CompletedResetEventSliceSnapshot
    up_projection_row::CompletedResetBinary32Payload
    gate_projection_row::CompletedResetBinary32Payload
    down_projection_column::CompletedResetBinary32Payload
end

abstract type AbstractCompletedResetMaterialReplay end
replay_completed_reset_material(
    ::AbstractCompletedResetMaterialReplay,
    ::CompletedResetMaterialReplayRequest,
) = throw(
    DiagnosticError(:invalid_completed_reset, "completed-reset material replay refused"),
)

struct CompletedResetQ8ReplayRequest
    parameter::ParameterShapeDescriptor
    moment_kind::Symbol
    before::CompletedResetMomentSnapshot
    selected_elements::Tuple{Vararg{Bool}}
end

abstract type AbstractCompletedResetQ8Replay end
replay_completed_reset_q8(
    ::AbstractCompletedResetQ8Replay,
    ::CompletedResetQ8ReplayRequest,
) = throw(DiagnosticError(:invalid_completed_reset, "completed-reset q8 replay refused"))

struct CompletedResetValidationRequest
    parameter_seed::UInt64
    initialization_identity_sha256::String
    configuration::ConfigurationRecord
    reset_plan::DiagnosticResetPlan
    expected_action_identity_sha256::String
    before::AbstractCompletedResetSnapshotSource
    after::AbstractCompletedResetSnapshotSource
    material_replay::AbstractCompletedResetMaterialReplay
    q8_replay::AbstractCompletedResetQ8Replay
end

struct CompletedResetValidation
    pre_parameter_generation_id::String
    post_parameter_generation_id::String
    reset_event_sha256::String
    validated_selection_count::Int
end
