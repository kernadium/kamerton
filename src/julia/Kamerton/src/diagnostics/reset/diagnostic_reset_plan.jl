function _diagnostic_inspected_reset_coordinates(request)
    available = Set{DiagnosticNeuronCoordinate}()
    for metric in request.inspection.metrics
        subject = metric.subject_id
        subject.level === :per_neuron || continue
        push!(
            available,
            DiagnosticNeuronCoordinate(
                subject.primary_ordinal,
                something(subject.member_ordinal),
            ),
        )
    end
    return available
end

function _diagnostic_capture_reset_coordinates(proposed, available)
    captured = DiagnosticNeuronCoordinate[]
    seen = Set{DiagnosticNeuronCoordinate}()
    for coordinate in proposed
        coordinate isa DiagnosticNeuronCoordinate || throw(
            DiagnosticError(
                :invalid_reset_plan,
                "diagnostic reset policy returned an invalid coordinate",
            ),
        )
        coordinate in available && !(coordinate in seen) || throw(
            DiagnosticError(
                :invalid_reset_plan,
                "diagnostic reset selections must be unique inspected neuron coordinates",
            ),
        )
        push!(seen, coordinate)
        push!(captured, coordinate)
    end
    sort!(captured)
    return captured
end

"""Strong GRAPH-001 coordinate proposed by a caller-owned diagnostic policy."""
struct DiagnosticNeuronCoordinate
    block_number::Int
    intermediate_index::Int

    function DiagnosticNeuronCoordinate(block_number, intermediate_index)
        block = _diagnostic_checked_int(
            block_number,
            0,
            typemax(Int),
            :invalid_reset_plan,
            "diagnostic reset block number must be a nonnegative local integer",
        )
        intermediate = _diagnostic_checked_int(
            intermediate_index,
            0,
            typemax(Int),
            :invalid_reset_plan,
            "diagnostic reset intermediate index must be a nonnegative local integer",
        )
        new(block, intermediate)
    end
end

Base.isless(left::DiagnosticNeuronCoordinate, right::DiagnosticNeuronCoordinate) =
    (left.block_number, left.intermediate_index) <
    (right.block_number, right.intermediate_index)

abstract type AbstractDiagnosticResetPolicy end

diagnostic_policy_identity(::AbstractDiagnosticResetPolicy) = throw(
    DiagnosticError(
        :invalid_reset_plan,
        "diagnostic reset policy lacks an authenticated identity",
    ),
)

select_reset_coordinates(::AbstractDiagnosticResetPolicy, ::DiagnosticInspection) =
    throw(DiagnosticError(:invalid_reset_plan, "diagnostic reset policy refused selection"))

struct DiagnosticResetPlanRequest
    configuration::ConfigurationRecord
    inspection::DiagnosticInspection
    policy::AbstractDiagnosticResetPolicy
end

struct DiagnosticResetPlan
    advisory_only::Bool
    configuration_sha256::String
    inspection_identity_sha256::String
    policy_identity_sha256::String
    selections::Tuple{Vararg{DiagnosticNeuronCoordinate}}
end

"""Validate and canonicalize advisory reset selections without executing a reset."""
function propose_reset_plan(request::DiagnosticResetPlanRequest)
    configuration_sha = configuration_sha256(serialize_configuration(request.configuration))
    request.inspection.configuration_sha256 == configuration_sha || throw(
        DiagnosticError(
            :invalid_inspection,
            "diagnostic inspection belongs to another configuration",
        ),
    )
    subjects, _ = _diagnostic_subjects(request.configuration.model_configuration)
    _diagnostic_authenticate_inspection(request.inspection, subjects)
    policy_identity = _diagnostic_require_sha256(
        diagnostic_policy_identity(request.policy),
        "diagnostic reset policy",
    )
    proposed = select_reset_coordinates(request.policy, request.inspection)
    proposed isa Tuple ||
        proposed isa AbstractVector ||
        throw(
            DiagnosticError(
                :invalid_reset_plan,
                "diagnostic reset policy returned a missing selection collection",
            ),
        )
    isempty(proposed) && throw(
        DiagnosticError(
            :invalid_reset_plan,
            "diagnostic reset policy must select at least one distinct update cohort",
        ),
    )
    available = _diagnostic_inspected_reset_coordinates(request)
    length(proposed) <= length(available) || throw(
        DiagnosticError(
            :invalid_reset_plan,
            "diagnostic reset policy returned more selections than inspected neurons",
        ),
    )
    captured = _diagnostic_capture_reset_coordinates(proposed, available)
    plan = DiagnosticResetPlan(
        true,
        configuration_sha,
        _diagnostic_require_sha256(
            request.inspection.inspection_identity_sha256,
            "diagnostic reset-plan inspection",
        ),
        policy_identity,
        Tuple(captured),
    )
    _diagnostic_authenticate_reset_plan(plan)
    return plan
end
