"""Canonical sorted set of complete frozen OPT-AGE-001 update-cohort ordinals."""
struct OptimizerFreezeSelection
    layout_identity::NTuple{4,UInt64}
    frozen_cohort_ordinals::Tuple{Vararg{UInt64}}

    function OptimizerFreezeSelection(
        model_configuration::ModelConfiguration,
        frozen_cohort_ordinals = (),
    )
        frozen_cohort_ordinals isa Tuple ||
            frozen_cohort_ordinals isa AbstractVector ||
            throw(
                OptimizerError(
                    :invalid_freeze_selection,
                    "freeze selection must be finite",
                ),
            )
        count = _optimizer_cohort_count(model_configuration)
        values = UInt64[]
        for ordinal in frozen_cohort_ordinals
            ordinal isa Integer && !(ordinal isa Bool) && 0 <= ordinal < count || throw(
                OptimizerError(
                    :invalid_freeze_selection,
                    "frozen cohort ordinal is outside the model layout",
                ),
            )
            push!(values, UInt64(ordinal))
        end
        issorted(values) && all(diff(values) .> 0) ||
            isempty(values) ||
            throw(
                OptimizerError(
                    :invalid_freeze_selection,
                    "frozen cohort ordinals must be strictly increasing",
                ),
            )
        new(_optimizer_layout_identity(model_configuration), Tuple(values))
    end
end

"""Explicit numerical-operator scope; this cannot establish graph phase authority."""
struct _OptimizerOnlyContext end

"""Actual original graph and lineage sources, independent of host/device storage."""
struct _OptimizerPhaseSources
    configuration::ConfigurationRecord
    input_sha256::String
    target_sha256::String
    initialization_sha256::String
    ledger_sha256::String
    last_reset_event_sha256::Union{Nothing,String}
end

"""Host apply additionally authenticates its borrowed numerical source bytes."""
struct _OptimizerPhaseContext
    sources::_OptimizerPhaseSources
    source_parameter_generation_id::String
    source_parameter_fingerprint::String
    source_state_sha256::String
    gradient_sha256::String
end

"""One immutable generation-bound apply request with explicit transaction scope."""
struct OptimizerStepRequest
    parameter_registry::AbstractParameterRegistry
    gradient_registry::AbstractGradientRegistry
    optimizer_state::OptimizerState
    freeze_selection::OptimizerFreezeSelection
    transaction_context::Union{_OptimizerOnlyContext,_OptimizerPhaseContext}
end

"""One complete parameter-and-state result ready for single adoption."""
struct OptimizerStepCandidate
    parameter_registry::AbstractParameterRegistry
    optimizer_state::OptimizerState
end
