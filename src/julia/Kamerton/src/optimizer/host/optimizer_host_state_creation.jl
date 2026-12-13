"""
    create_state(optimizer_configuration, model_configuration, parameter_registry)

Authenticate one complete parameter generation and construct fresh OPT-STATE-001 state.
"""
function create_state(
    optimizer_configuration::OptimizerConfiguration,
    model_configuration::ModelConfiguration,
    parameter_registry::AbstractParameterRegistry,
)
    plan = _validate_parameter_registry(model_configuration, parameter_registry)
    cohort_count = _optimizer_cohort_count(model_configuration)
    cohort_count <= typemax(Int) || throw(
        OptimizerError(
            :extent_unrepresentable,
            "optimizer cohort state exceeds local indexing",
        ),
    )
    _q8_codebooks()
    states = OptimizerParameterMomentState[]
    sizehint!(states, length(plan))
    for descriptor in plan
        first = _fresh_moment(optimizer_configuration.optimizer_variant, descriptor, :first)
        second =
            _fresh_moment(optimizer_configuration.optimizer_variant, descriptor, :second)
        push!(states, OptimizerParameterMomentState(descriptor, first, second))
    end
    products = fill(1.0f0, Int(cohort_count))
    ages = UpdateCohortAgeState(
        _float32_storage(products),
        _float32_storage(products),
        UInt64(0),
        Val(:owned),
    )
    candidate = OptimizerState(
        optimizer_configuration.optimizer_variant,
        Tuple(states),
        ages,
        parameter_registry_generation(parameter_registry),
        Val(:owned),
    )
    _validate_optimizer_state(
        model_configuration,
        optimizer_configuration,
        parameter_registry_generation(parameter_registry),
        candidate,
    )
    return candidate
end

function create_state(::Any, ::Any, ::Any)
    throw(
        OptimizerError(
            :invalid_state_creation,
            "optimizer state creation requires optimizer, model, and parameter-registry authorities",
        ),
    )
end

function _fresh_moment(variant::Symbol, descriptor::ParameterShapeDescriptor, kind::Symbol)
    count = descriptor.shape.checked_element_count
    count <= typemax(Int) || throw(
        OptimizerError(
            :extent_unrepresentable,
            "optimizer moment extent exceeds local indexing",
        ),
    )
    if _uses_blockwise_q8(variant, descriptor)
        zero_code = kind === :first ? _SIGNED_ZERO_CODE : _UNSIGNED_ZERO_CODE
        codes = fill(zero_code, Int(count))
        scales = fill(0.0f0, Int(_q8_scale_count(count)))
        return _q8_storage(kind, codes, scales)
    end
    return Binary32MomentStorage(_float32_storage(fill(0.0f0, Int(count))), Val(:owned))
end
