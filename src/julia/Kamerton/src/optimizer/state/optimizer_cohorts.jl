_optimizer_layout_identity(model::ModelConfiguration) =
    (model.block_count, model.model_width, model.intermediate_width, model.output_width)

function _optimizer_cohort_count(model::ModelConfiguration)
    wide =
        big(2) * model.model_width +
        big(model.block_count) * (model.model_width + model.intermediate_width) +
        model.output_width
    wide <= typemax(UInt64) || throw(
        OptimizerError(
            :extent_unrepresentable,
            "optimizer cohort count overflows unsigned 64-bit arithmetic",
        ),
    )
    return UInt64(wide)
end

function _require_freeze_layout(
    selection::OptimizerFreezeSelection,
    model::ModelConfiguration,
)
    selection.layout_identity == _optimizer_layout_identity(model) || throw(
        OptimizerError(
            :invalid_freeze_selection,
            "freeze selection belongs to a different model layout",
        ),
    )
    return nothing
end

_cohort_is_frozen(selection::OptimizerFreezeSelection, ordinal::UInt64) =
    ordinal in selection.frozen_cohort_ordinals

function _intermediate_cohort_ordinal(
    model::ModelConfiguration,
    block_number::UInt64,
    intermediate_index::UInt64,
)
    block_number < model.block_count && intermediate_index < model.intermediate_width ||
        throw(
            OptimizerError(
                :invalid_reset_selection,
                "reset coordinate is outside GRAPH-001",
            ),
        )
    return model.model_width +
           block_number * (model.model_width + model.intermediate_width) +
           model.model_width +
           intermediate_index
end

function _cohort_layout_bases(
    model::ModelConfiguration,
    block_ordinal::Union{Nothing,UInt64},
)
    blocks_end =
        model.model_width +
        model.block_count * (model.model_width + model.intermediate_width)
    output_base = model.model_width + blocks_end
    block_base =
        block_ordinal === nothing ? UInt64(0) :
        model.model_width + block_ordinal * (model.model_width + model.intermediate_width)
    return blocks_end, output_base, block_base
end

function _cohort_ordinal(
    model::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
    element_number::UInt64,
)
    element_number < descriptor.shape.checked_element_count || throw(
        OptimizerError(
            :parameter_plan_mismatch,
            "parameter element is outside its descriptor",
        ),
    )
    blocks_end, output_base, block_base =
        _cohort_layout_bases(model, descriptor.block_ordinal)
    role = descriptor.graph_role
    role === :input_projection_weight && return element_number ÷ model.input_width
    role === :block_normalization_scale && return block_base + element_number
    role in (:block_up_projection_weight, :block_gate_projection_weight) &&
        return block_base + model.model_width + element_number ÷ model.model_width
    role === :block_down_projection_weight &&
        return block_base + model.model_width + element_number % model.intermediate_width
    role === :final_normalization_scale && return blocks_end + element_number
    role === :output_projection_weight &&
        return output_base + element_number ÷ model.model_width
    role === :output_projection_bias && return output_base + element_number
    throw(OptimizerError(:parameter_plan_mismatch, "unknown parameter graph role"))
end

function _parameter_cohort_ordinals(
    model::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
)
    n = Int(descriptor.shape.checked_element_count)
    n == 0 && return UInt64[]
    blocks_end, output_base, block_base =
        _cohort_layout_bases(model, descriptor.block_ordinal)
    role = descriptor.graph_role
    if role in
       (:block_normalization_scale, :final_normalization_scale, :output_projection_bias)
        base =
            role === :block_normalization_scale ? block_base :
            (role === :final_normalization_scale ? blocks_end : output_base)
        return base .+ UInt64.(0:(n-1))
    end
    rows, cols = Int.(descriptor.shape.dimensions)
    if role === :block_down_projection_weight
        return (block_base + model.model_width) .+ repeat(UInt64.(0:(cols-1)); outer = rows)
    elseif role in (
        :input_projection_weight,
        :block_up_projection_weight,
        :block_gate_projection_weight,
        :output_projection_weight,
    )
        base =
            role === :input_projection_weight ? UInt64(0) :
            (
                role === :output_projection_weight ? output_base :
                block_base + model.model_width
            )
        return base .+ repeat(UInt64.(0:(rows-1)); inner = cols)
    end
    throw(OptimizerError(:parameter_plan_mismatch, "unknown parameter graph role"))
end

function _parameter_cohort_vectors(
    model::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
    first_beta_products::Vector{Float32},
    second_beta_products::Vector{Float32},
    frozen_cohorts::Set{UInt64},
)
    ordinals = _parameter_cohort_ordinals(model, descriptor)
    indices = Int.(ordinals) .+ 1
    frozen_lookup = falses(length(first_beta_products))
    for ordinal in frozen_cohorts
        frozen_lookup[Int(ordinal)+1] = true
    end
    return first_beta_products[indices],
    second_beta_products[indices],
    Vector{Bool}(.!frozen_lookup[indices])
end

_uses_blockwise_q8(variant::Symbol, descriptor::ParameterShapeDescriptor) =
    variant === :hybrid_blockwise_adamw8bit &&
    descriptor.kind === :matrix_weight &&
    descriptor.shape.checked_element_count >= _OPTIMIZER_Q8_ELEMENT_THRESHOLD

# Matches canonical codec eligibility (inclusive >= 4096 elements per matrix weight; vectors stay
# FP32). When no matrix parameter meets the threshold, all optimizer moments remain FP32 and no
# blockwise-q8 state exists to require codec refusal under NUMERICS-001 on FTZ/DAZ routes.
_uses_blockwise_q8(variant::Symbol, model::ModelConfiguration) =
    variant === :hybrid_blockwise_adamw8bit &&
    any(descriptor -> _uses_blockwise_q8(variant, descriptor), plan_parameter_shapes(model))

_q8_scale_count(element_count::UInt64) =
    cld(element_count, UInt64(_OPTIMIZER_Q8_BLOCK_SIZE))

_uses_weight_decay(descriptor::ParameterShapeDescriptor) =
    descriptor.graph_role !== :output_projection_bias

function _validate_ledger(model::ModelConfiguration, ledger::NeuronResetGenerationLedger)
    _is_sha256(ledger.initialization_event_identity_sha256) || throw(
        OptimizerError(
            :invalid_neuron_reset_ledger,
            "ledger initialization identity is invalid",
        ),
    )
    _strictly_sorted_ledger(ledger.entries) || throw(
        OptimizerError(
            :invalid_neuron_reset_ledger,
            "ledger entries are not coordinate-sorted and unique",
        ),
    )
    for entry in ledger.entries
        entry.block_number < model.block_count &&
        entry.intermediate_index < model.intermediate_width &&
        1 <= entry.neuron_reset_generation <= _MAXIMUM_NEURON_RESET_GENERATION || throw(
            OptimizerError(
                :invalid_neuron_reset_ledger,
                "ledger entry is outside the model or PRNG-001 domain",
            ),
        )
    end
    return nothing
end

function _validate_parameter_registry(
    model::ModelConfiguration,
    registry::AbstractParameterRegistry,
)
    _same_model_configuration(model, parameter_registry_model(registry)) || throw(
        OptimizerError(
            :parameter_plan_mismatch,
            "parameter registry belongs to a different model",
        ),
    )
    plan = plan_parameter_shapes(model)
    length(registry) == length(plan) || throw(
        OptimizerError(
            :parameter_inventory_mismatch,
            "parameter registry count disagrees with GRAPH-001",
        ),
    )
    for index in eachindex(plan)
        _same_parameter_descriptor(
            parameter_registry_descriptor(registry[index]),
            plan[index],
        ) || throw(
            OptimizerError(
                :parameter_inventory_mismatch,
                "parameter registry order disagrees with GRAPH-001",
            ),
        )
    end
    # A parameter generation is the semantic freshness join. Exact parameter bytes are
    # authenticated independently by their checkpoint artifact at persistence boundaries.
    return plan
end

function _parameter_registry_from_values end
function _optimizer_parameter_fingerprint end

function _snapshot_gradients(
    model::ModelConfiguration,
    parameters::AbstractParameterRegistry,
    gradients::AbstractGradientRegistry,
)
    gradient_registry_generation(gradients).value ==
    parameter_registry_generation(parameters).value || throw(
        OptimizerError(
            :parameter_generation_mismatch,
            "gradient source generation does not match parameters",
        ),
    )
    plan = plan_parameter_shapes(model)
    length(gradients) == length(plan) || throw(
        OptimizerError(
            :gradient_inventory_mismatch,
            "gradient registry count disagrees with GRAPH-001",
        ),
    )
    snapshot = Vector{Vector{Float32}}(undef, length(plan))
    for index in eachindex(plan)
        entry = gradients[index]
        _same_parameter_descriptor(gradient_registry_descriptor(entry), plan[index]) ||
            throw(
                OptimizerError(
                    :gradient_inventory_mismatch,
                    "gradient registry order disagrees with GRAPH-001",
                ),
            )
        values = gradient_values(entry)
        all(isfinite, values) || throw(
            OptimizerError(
                :nonfinite_gradient,
                "gradient source contains a nonfinite value",
            ),
        )
        snapshot[index] = values
    end
    return snapshot
end

function _reauthenticate_gradient_snapshot(
    gradients::AbstractGradientRegistry,
    expected_generation::String,
    snapshot::Vector{Vector{Float32}},
)
    gradient_registry_generation(gradients).value == expected_generation || throw(
        OptimizerError(
            :gradient_source_changed,
            "gradient generation changed during the optimizer transaction",
        ),
    )
    length(gradients) == length(snapshot) || throw(
        OptimizerError(
            :gradient_source_changed,
            "gradient inventory changed during the optimizer transaction",
        ),
    )
    for index in eachindex(snapshot)
        observed = gradient_values(gradients[index])
        length(observed) == length(snapshot[index]) &&
        reinterpret(UInt32, observed) == reinterpret(UInt32, snapshot[index]) || throw(
            OptimizerError(
                :gradient_source_changed,
                "gradient bytes changed during the optimizer transaction",
            ),
        )
    end
    return nothing
end
