"""Strong GRAPH-001 coordinate for one gated intermediate member."""
struct OptimizerResetCoordinate
    block_number::UInt64
    intermediate_index::UInt64

    function OptimizerResetCoordinate(block_number, intermediate_index)
        block_number isa Integer &&
        !(block_number isa Bool) &&
        0 <= block_number <= typemax(UInt64) || throw(
            OptimizerError(
                :invalid_reset_selection,
                "reset block number must be an unsigned 64-bit integer",
            ),
        )
        intermediate_index isa Integer &&
        !(intermediate_index isa Bool) &&
        0 <= intermediate_index <= typemax(UInt64) || throw(
            OptimizerError(
                :invalid_reset_selection,
                "reset intermediate index must be an unsigned 64-bit integer",
            ),
        )
        new(UInt64(block_number), UInt64(intermediate_index))
    end
end

Base.isless(left::OptimizerResetCoordinate, right::OptimizerResetCoordinate) =
    (left.block_number, left.intermediate_index) <
    (right.block_number, right.intermediate_index)

struct OptimizerResetSelection
    coordinate::OptimizerResetCoordinate
    update_cohort_ordinal::UInt64
    neuron_reset_generation::UInt32
end

struct OptimizerResetMaterialRequest
    configuration_identity::String
    configuration_sha256::String
    current_parameter_generation_id::String
    parameter_seed_identity::String
    initialization_lineage_identity_sha256::String
    selections::Tuple{Vararg{OptimizerResetSelection}}
    neuron_reset_prng_identity::String
end

Base.:(==)(left::OptimizerResetMaterialRequest, right::OptimizerResetMaterialRequest) =
    left.configuration_identity == right.configuration_identity &&
    left.configuration_sha256 == right.configuration_sha256 &&
    left.current_parameter_generation_id == right.current_parameter_generation_id &&
    left.parameter_seed_identity == right.parameter_seed_identity &&
    left.initialization_lineage_identity_sha256 ==
    right.initialization_lineage_identity_sha256 &&
    left.selections == right.selections &&
    left.neuron_reset_prng_identity == right.neuron_reset_prng_identity

struct OptimizerResetTensorMaterial
    parameter_name::String
    axis::Symbol
    fixed_index::UInt64
    extent::UInt64
    payload_storage::String
    payload_sha256::String

    # source-exception: rules=SOURCE_COMPLEXITY; reason=Single constructor validates all closed OptimizerResetTensorMaterial field invariants together; owner=Julia Family
    function OptimizerResetTensorMaterial(;
        parameter_name,
        axis,
        fixed_index,
        extent,
        payload,
        payload_sha256,
    )
        parameter_name isa AbstractString &&
        axis in (:row, :column) &&
        fixed_index isa Integer &&
        !(fixed_index isa Bool) &&
        0 <= fixed_index <= typemax(UInt64) &&
        extent isa Integer &&
        !(extent isa Bool) &&
        1 <= extent <= typemax(UInt64) &&
        payload isa AbstractVector{UInt8} &&
        payload_sha256 isa AbstractString || throw(
            OptimizerError(:invalid_reset_material, "reset tensor material is malformed"),
        )
        new(
            String(parameter_name),
            axis,
            UInt64(fixed_index),
            UInt64(extent),
            String(Vector{UInt8}(payload)),
            String(payload_sha256),
        )
    end
end

struct OptimizerResetSliceMaterial
    selection::OptimizerResetSelection
    up_projection_row::OptimizerResetTensorMaterial
    gate_projection_row::OptimizerResetTensorMaterial
    down_projection_column::OptimizerResetTensorMaterial
end

struct OptimizerResetMaterialResult
    request::OptimizerResetMaterialRequest
    provider_identity::String
    seed_identity::String
    route_identity::String
    initialization_lineage_identity_sha256::String
    slices::Tuple{Vararg{OptimizerResetSliceMaterial}}
end

abstract type AbstractOptimizerResetMaterialProvider end

function materialize_reset end

function materialize_reset(
    ::AbstractOptimizerResetMaterialProvider,
    ::OptimizerResetMaterialRequest,
)
    throw(OptimizerError(:material_provider_refused, "reset material provider refused"))
end

Base.@kwdef struct OptimizerResetAuthorityValues
    configuration_identity::String
    configuration_sha256::String
    current_parameter_generation_id::String
    parameter_seed_identity::String
    generation_ledger_sha256::String
    initialization_event_identity_sha256::String
    action_identity_sha256::String
    policy_identity_sha256::Union{Nothing,String}=nothing
    neuron_reset_prng_identity::String
end

function _validated_reset_coordinates(selected_coordinates)
    selected_coordinates isa Tuple ||
        selected_coordinates isa AbstractVector ||
        throw(OptimizerError(:invalid_reset_selection, "reset selection must be finite"))
    coordinates = Tuple(selected_coordinates)
    all(value -> value isa OptimizerResetCoordinate, coordinates) || throw(
        OptimizerError(
            :invalid_reset_selection,
            "reset selection contains an invalid coordinate",
        ),
    )
    return coordinates
end

struct OptimizerResetRequest
    parameter_registry::AbstractParameterRegistry
    current::OptimizerStateAndLedger
    selected_coordinates::Tuple{Vararg{OptimizerResetCoordinate}}
    generation_ledger_payload::String
    authorities::OptimizerResetAuthorityValues

    function OptimizerResetRequest(
        parameter_registry::AbstractParameterRegistry,
        current::OptimizerStateAndLedger,
        selected_coordinates,
        generation_ledger_payload::AbstractVector{UInt8},
        authorities::OptimizerResetAuthorityValues,
    )
        coordinates = _validated_reset_coordinates(selected_coordinates)
        new(
            parameter_registry,
            current,
            coordinates,
            String(Vector{UInt8}(generation_ledger_payload)),
            authorities,
        )
    end
end

struct OptimizerResetEvent
    action_identity_sha256::String
    initialization_event_identity_sha256::String
    policy_identity_sha256::Union{Nothing,String}
    parameter_seed::String
    optimizer_variant::Symbol
    selected_slices::Tuple
    pre_parameter_generation_id::String
    post_parameter_generation_id::String
    pre_generation_ledger_sha256::String
    post_generation_ledger_sha256::String
end

struct OptimizerResetCandidate
    parameter_registry::AbstractParameterRegistry
    state_and_ledger::OptimizerStateAndLedger
    generation_ledger_payload::String
    generation_ledger_sha256::String
    event::OptimizerResetEvent
    event_payload::String
    event_sha256::String

    function OptimizerResetCandidate(
        model::ModelConfiguration,
        parameter_registry::AbstractParameterRegistry,
        state_and_ledger::OptimizerStateAndLedger,
        generation_ledger_payload::AbstractVector{UInt8},
        generation_ledger_sha256::AbstractString,
        event::OptimizerResetEvent,
        event_payload::AbstractVector{UInt8},
        event_sha256::AbstractString,
        ::Val{:owned},
    )
        ledger_sha, reset_sha = _authenticate_reset_candidate_payloads(
            generation_ledger_payload,
            event_payload,
            generation_ledger_sha256,
            event_sha256,
        )
        _encode_neuron_reset_ledger(
            model,
            state_and_ledger.neuron_reset_generation_ledger,
        ) == generation_ledger_payload && _encode_reset_event(event) == event_payload ||
            throw(
                OptimizerError(
                    :payload_authentication_failed,
                    "reset candidate value disagrees with its canonical payload",
                ),
            )
        generation = parameter_registry_generation(parameter_registry).value
        state = state_and_ledger.optimizer_state
        ledger = state_and_ledger.neuron_reset_generation_ledger
        state.parameter_generation_id.value == generation &&
        event.post_parameter_generation_id == generation &&
        event.post_generation_ledger_sha256 == ledger_sha &&
        event.initialization_event_identity_sha256 ==
        ledger.initialization_event_identity_sha256 &&
        event.optimizer_variant === state.optimizer_variant || throw(
            OptimizerError(
                :invalid_reset_authority,
                "reset candidate values do not share one generation and continuity authority",
            ),
        )
        new(
            parameter_registry,
            state_and_ledger,
            String(Vector{UInt8}(generation_ledger_payload)),
            ledger_sha,
            event,
            String(Vector{UInt8}(event_payload)),
            reset_sha,
        )
    end
end

function _authenticate_reset_candidate_payloads(
    generation_ledger_payload,
    event_payload,
    generation_ledger_sha256,
    event_sha256,
)
    1 <= length(generation_ledger_payload) <= _OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT &&
    1 <= length(event_payload) <= _OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT || throw(
        OptimizerError(
            :payload_extent_out_of_bounds,
            "reset candidate payload exceeds its closed byte bound",
        ),
    )
    ledger_sha = String(generation_ledger_sha256)
    reset_sha = String(event_sha256)
    _is_sha256(ledger_sha) &&
    _is_sha256(reset_sha) &&
    bytes2hex(sha256(generation_ledger_payload)) == ledger_sha &&
    bytes2hex(sha256(event_payload)) == reset_sha || throw(
        OptimizerError(
            :payload_authentication_failed,
            "reset candidate payload digest is inconsistent",
        ),
    )
    return (ledger_sha, reset_sha)
end
