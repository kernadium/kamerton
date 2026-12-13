function _parameter_registry_from_values(
    model::ModelConfiguration,
    values_by_parameter::Vector{Vector{Float32}},
    parameter_generation_id::Union{Nothing,ParameterGenerationId} = nothing,
)
    plan = plan_parameter_shapes(model)
    length(values_by_parameter) == length(plan) || throw(
        OptimizerError(
            :parameter_inventory_mismatch,
            "parameter candidate has the wrong inventory",
        ),
    )
    entries = ParameterRegistryEntry[]
    sizehint!(entries, length(plan))
    for (descriptor, values) in zip(plan, values_by_parameter)
        length(values) == descriptor.shape.checked_element_count || throw(
            OptimizerError(
                :parameter_inventory_mismatch,
                "parameter candidate extent disagrees with GRAPH-001",
            ),
        )
        push!(
            entries,
            ParameterRegistryEntry(descriptor, _float32_storage(values), Val(:owned)),
        )
    end
    owned = Tuple(entries)
    return ParameterRegistry(
        model,
        owned,
        parameter_generation_id === nothing ? _parameter_generation_id(owned) :
        parameter_generation_id,
        Val(:owned),
    )
end

_optimizer_parameter_fingerprint(parameters::ParameterRegistry) =
    _parameter_generation_id(parameters.entries)
