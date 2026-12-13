"""
Generic `AbstractArray` AdamW32 and Hybrid Blockwise 8-bit AdamW step, plus
resident whole-model optimizer state placement and host materialization.

Every update formula runs purely on generic whole arrays (`Array` and `TracedRArray`)
with zero backend-specific type hardcoding. Backends declaring FTZ/DAZ flushing refuse
blockwise 8-bit moment storage before executing numerical work (NUMERICS-001).
"""

@inline function _adamw_next_param(p, nf, ns, act, sc1, sc2, lr, eps, dec)
    v_hat = ns / sc2
    denom = sqrt(ifelse(act & (v_hat >= 0.0f0), v_hat, 0.0f0)) + eps
    return ifelse(act, (p * dec) - (lr * ((nf / sc1) / denom)), p)
end

@inline function _adamw_elem_ok(p, g, m1, m2, nf, ns, np, act, sc2, eps)
    v_hat = ns / sc2
    denom = sqrt(ifelse(act & (v_hat >= 0.0f0), v_hat, 0.0f0)) + eps
    return !act | (
        isfinite(p) & isfinite(g) & isfinite(m1) & isfinite(m2) & (m2 >= 0.0f0) &
        isfinite(v_hat) & (v_hat >= 0.0f0) & isfinite(denom) & isfinite(np) & isfinite(nf) &
        isfinite(ns)
    )
end

@inline _adamw_cohort_ok(bp1, bp2, act, c1, c2) =
    !act | (
        isfinite(bp1) & (bp1 >= 0.0f0) & (bp1 < 1.0f0) & !signbit(bp1) & isfinite(bp2) &
        (bp2 >= 0.0f0) & (bp2 < 1.0f0) & !signbit(bp2) & (c1 > 0.0f0) & (c2 > 0.0f0)
    )

"""
Whole-array OPT-STATE-001 AdamW parameter and moment update.

Applies decoupled weight decay and per-cohort bias correction in `Float32`,
preserving frozen elements verbatim via `active_mask`, and returns a branch-free
`all_finite` status flag alongside `(next_parameters, next_first, next_second)`.
"""
function compute_adamw_update(
    parameters::AbstractArray,
    gradients::AbstractArray,
    first_moments::AbstractArray,
    second_moments::AbstractArray,
    first_beta_products::AbstractArray,
    second_beta_products::AbstractArray,
    active_mask::AbstractArray;
    beta_one::Float32,
    beta_two::Float32,
    learning_rate::Float32,
    optimizer_epsilon::Float32,
    decay_multiplier::Float32,
    check_cohorts::Bool = true,
)
    one_minus_b1 = Float32(1.0f0 - beta_one)
    one_minus_b2 = Float32(1.0f0 - beta_two)
    p, g = compute_cast(Float32, parameters), compute_cast(Float32, gradients)
    m1, m2 = compute_cast(Float32, first_moments), compute_cast(Float32, second_moments)
    bp1 = compute_cast(Float32, first_beta_products)
    bp2 = compute_cast(Float32, second_beta_products)
    c1, c2 = 1.0f0 .- bp1, 1.0f0 .- bp2
    sc1, sc2 = ifelse.(active_mask, c1, 1.0f0), ifelse.(active_mask, c2, 1.0f0)
    next_first = ifelse.(active_mask, (beta_one .* m1) .+ (one_minus_b1 .* g), m1)
    next_second = ifelse.(active_mask, (beta_two .* m2) .+ (one_minus_b2 .* (g .* g)), m2)
    next_param = _adamw_next_param.(
        p,
        next_first,
        next_second,
        active_mask,
        sc1,
        sc2,
        learning_rate,
        optimizer_epsilon,
        decay_multiplier,
    )
    cohorts_ok =
        check_cohorts ?
        _compute_all_broadcast(_adamw_cohort_ok, bp1, bp2, active_mask, c1, c2) : true
    elems_ok = _compute_all_broadcast(
        _adamw_elem_ok,
        p,
        g,
        m1,
        m2,
        next_first,
        next_second,
        next_param,
        active_mask,
        sc2,
        optimizer_epsilon,
    )
    return (;
        parameters = next_param,
        first_moments = next_first,
        second_moments = next_second,
        all_finite = cohorts_ok & elems_ok,
    )
end

"""
Return the blockwise-q8 refusal message for `backend`, or `nothing` when allowed.

Reads the capability fields directly without permissive defaults so an incomplete
capability declaration fails closed rather than running blockwise q8 under FTZ/DAZ.
"""
function compute_blockwise_q8_refusal(backend::AbstractComputeBackend)
    caps = backend_capabilities(backend)
    policy = caps.subnormal_flush_policy
    supported = caps.blockwise_q8_supported
    if policy === :xla_cpu_ftz_daz_flushed_disclosed || !supported
        refusal = caps.blockwise_q8_refusal
        return refusal === nothing ? "blockwise_q8_storage_unavailable_under_ftz_daz" :
               String(refusal)
    end
    return nothing
end

function _require_blockwise_q8_supported(backend::AbstractComputeBackend)
    refusal = compute_blockwise_q8_refusal(backend)
    refusal === nothing || throw(CapabilityRefused(refusal))
    return nothing
end

struct _ComputeOptimizerHyperparameters
    beta_one::Float32
    beta_two::Float32
    learning_rate::Float32
    optimizer_epsilon::Float32
    decay_fraction::Float32
end

struct ComputeBinary32Moments{A1<:AbstractArray,A2<:AbstractArray}
    first::A1
    second::A2
end

struct ComputeQ8Moments{
    C1<:AbstractVector,
    S1<:AbstractVector,
    C2<:AbstractVector,
    S2<:AbstractVector,
}
    first_codes::C1
    first_scales::S1
    second_codes::C2
    second_scales::S2
end

struct _ComputeParameterCohortSpec
    kind::Symbol
    cohort_base::Int
    cohort_len::Int
    rows::Int
    cols::Int
    uses_weight_decay::Bool
end

struct _ComputeQ8Codebooks{V1<:AbstractVector,V2<:AbstractVector}
    signed::V1
    unsigned::V2
end

struct _ComputeCohortVectors{V1<:AbstractVector,V2<:AbstractVector,M<:AbstractVector}
    first_bp::V1
    second_bp::V2
    active::M
end

mutable struct ComputeResidentOptimizerState{
    Moments<:Tuple,
    V1<:AbstractVector,
    V2<:AbstractVector,
    CB<:_ComputeQ8Codebooks,
}
    optimizer_variant::Symbol
    moments::Moments
    first_beta_products::V1
    second_beta_products::V2
    codebooks::CB
    update_count::UInt64
    parameter_generation_id::ParameterGenerationId
    neuron_reset_generation_ledger::NeuronResetGenerationLedger
    last_reset_event::Union{Nothing,_NativeResetHistory}
end

function _compute_optimizer_hyperparameters(c::OptimizerConfiguration)
    lr = Float32(c.learning_rate)
    vals = (
        Float32(c.beta_one),
        Float32(c.beta_two),
        lr,
        Float32(c.optimizer_epsilon),
        Float32(lr * Float32(c.weight_decay)),
    )
    all(isfinite, vals) ||
        throw(OptimizerError(:nonfinite_update, "AdamW compute constants are nonfinite"))
    return _ComputeOptimizerHyperparameters(vals...)
end

function _compute_parameter_cohort_spec(
    model::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
)
    blocks_end, output_base, block_base =
        _cohort_layout_bases(model, descriptor.block_ordinal)
    role = descriptor.graph_role
    decay = _uses_weight_decay(descriptor)
    if role in
       (:block_normalization_scale, :final_normalization_scale, :output_projection_bias)
        base =
            role === :block_normalization_scale ? block_base :
            (role === :final_normalization_scale ? blocks_end : output_base)
        n = Int(descriptor.shape.checked_element_count)
        return _ComputeParameterCohortSpec(:vector, Int(base) + 1, n, n, 1, decay)
    end
    rows, cols = Int.(descriptor.shape.dimensions)
    if role === :block_down_projection_weight
        return _ComputeParameterCohortSpec(
            :down_weight,
            Int(block_base + model.model_width) + 1,
            cols,
            rows,
            cols,
            decay,
        )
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
        return _ComputeParameterCohortSpec(
            :row_weight,
            Int(base) + 1,
            rows,
            rows,
            cols,
            decay,
        )
    end
    throw(OptimizerError(:parameter_plan_mismatch, "unknown parameter graph role"))
end

_compute_parameter_cohort_specs(model::ModelConfiguration) = Tuple(
    _compute_parameter_cohort_spec(model, descriptor) for
    descriptor in plan_parameter_shapes(model)
)

function _compute_active_cohort_mask(
    model::ModelConfiguration,
    freeze_selection::OptimizerFreezeSelection,
)
    _require_freeze_layout(freeze_selection, model)
    active = trues(Int(_optimizer_cohort_count(model)))
    for ordinal in freeze_selection.frozen_cohort_ordinals
        active[Int(ordinal)+1] = false
    end
    return Vector{Bool}(active)
end

function _compute_place_moment_entry(
    backend::AbstractComputeBackend,
    current::OptimizerParameterMomentState,
)
    if current.first_moment isa Binary32MomentStorage &&
       current.second_moment isa Binary32MomentStorage
        return ComputeBinary32Moments(
            backend_array(
                backend,
                _compute_native_f32_array(
                    current.descriptor.shape.dimensions,
                    binary32_values(current.first_moment),
                ),
            ),
            backend_array(
                backend,
                _compute_native_f32_array(
                    current.descriptor.shape.dimensions,
                    binary32_values(current.second_moment),
                ),
            ),
        )
    elseif current.first_moment isa BlockwiseQ8MomentStorage &&
           current.second_moment isa BlockwiseQ8MomentStorage
        return ComputeQ8Moments(
            backend_array(backend, Vector{UInt8}(q8_codes(current.first_moment))),
            backend_array(backend, Vector{Float32}(q8_scales(current.first_moment))),
            backend_array(backend, Vector{UInt8}(q8_codes(current.second_moment))),
            backend_array(backend, Vector{Float32}(q8_scales(current.second_moment))),
        )
    end
    throw(
        OptimizerError(
            :state_representation_mismatch,
            "optimizer moment storage pair is inconsistent",
        ),
    )
end

function _compute_host_moment_entry(
    backend::AbstractComputeBackend,
    descriptor::ParameterShapeDescriptor,
    moment::ComputeBinary32Moments,
)
    m1 = _float32_storage(_compute_flat_f32_vector(backend_to_host(backend, moment.first)))
    m2 = _float32_storage(_compute_flat_f32_vector(backend_to_host(backend, moment.second)))
    return OptimizerParameterMomentState(
        descriptor,
        Binary32MomentStorage(m1, Val(:owned)),
        Binary32MomentStorage(m2, Val(:owned)),
    )
end

function _compute_host_moment_entry(
    backend::AbstractComputeBackend,
    descriptor::ParameterShapeDescriptor,
    moment::ComputeQ8Moments,
)
    c1 = Vector{UInt8}(backend_to_host(backend, moment.first_codes))
    s1 = Vector{Float32}(backend_to_host(backend, moment.first_scales))
    c2 = Vector{UInt8}(backend_to_host(backend, moment.second_codes))
    s2 = Vector{Float32}(backend_to_host(backend, moment.second_scales))
    return OptimizerParameterMomentState(
        descriptor,
        _q8_storage(:first, c1, s1),
        _q8_storage(:second, c2, s2),
    )
end

"""Place a validated `OptimizerState` and `NeuronResetGenerationLedger` onto `backend`."""
function compute_place_optimizer_state(
    backend::AbstractComputeBackend,
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    expected_parameter_generation_id::ParameterGenerationId,
    state::OptimizerState,
    ledger::NeuronResetGenerationLedger;
    last_reset_event::Union{Nothing,_NativeResetHistory} = nothing,
)
    _validate_optimizer_state(model, configuration, expected_parameter_generation_id, state)
    _validate_ledger(model, ledger)
    _uses_blockwise_q8(configuration.optimizer_variant, model) &&
        _require_blockwise_q8_supported(backend)
    moments =
        Tuple(_compute_place_moment_entry(backend, ps) for ps in state.parameter_states)
    first_bp_host, second_bp_host = _cohort_products(state.cohort_ages)
    signed_host, unsigned_host = _q8_codebooks()
    codebooks = _ComputeQ8Codebooks(
        backend_array(backend, Vector{Float32}(collect(signed_host))),
        backend_array(backend, Vector{Float32}(collect(unsigned_host))),
    )
    return ComputeResidentOptimizerState(
        configuration.optimizer_variant,
        moments,
        backend_array(backend, Vector{Float32}(first_bp_host)),
        backend_array(backend, Vector{Float32}(second_bp_host)),
        codebooks,
        state.cohort_ages.update_count,
        state.parameter_generation_id,
        ledger,
        last_reset_event,
    )
end

"""Download and validate a host `OptimizerStateAndLedger` from resident device state."""
function compute_optimizer_state_to_host(
    backend::AbstractComputeBackend,
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    resident::ComputeResidentOptimizerState,
)
    plan = plan_parameter_shapes(model)
    host_states = Tuple(
        _compute_host_moment_entry(backend, plan[idx], resident.moments[idx]) for
        idx in eachindex(plan)
    )
    first_bp = Vector{Float32}(backend_to_host(backend, resident.first_beta_products))
    second_bp = Vector{Float32}(backend_to_host(backend, resident.second_beta_products))
    ages = UpdateCohortAgeState(
        _float32_storage(first_bp),
        _float32_storage(second_bp),
        resident.update_count,
        Val(:owned),
    )
    gen = resident.parameter_generation_id
    opt_state =
        OptimizerState(resident.optimizer_variant, host_states, ages, gen, Val(:owned))
    _validate_optimizer_state(model, configuration, gen, opt_state)
    _validate_ledger(model, resident.neuron_reset_generation_ledger)
    return OptimizerStateAndLedger(opt_state, resident.neuron_reset_generation_ledger)
end

"""
Apply one complete AdamW32 / Hybrid Blockwise Q8 optimizer step as ONE whole-model
compiled array transition on `backend`, returning an `OptimizerStepCandidate`.
"""
function compute_apply_optimizer_step(
    backend::AbstractComputeBackend,
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    request::OptimizerStepRequest,
)
    _validate_parameter_registry(model, request.parameter_registry)
    gen = parameter_registry_generation(request.parameter_registry)
    grads =
        _snapshot_gradients(model, request.parameter_registry, request.gradient_registry)
    _validate_optimizer_state(model, configuration, gen, request.optimizer_state)
    request.optimizer_state.cohort_ages.update_count == typemax(UInt64) && throw(
        OptimizerError(:update_count_exhausted, "optimizer update count is exhausted"),
    )
    hyper = _compute_optimizer_hyperparameters(configuration)
    specs = _compute_parameter_cohort_specs(model)
    active_mask = _compute_active_cohort_mask(model, request.freeze_selection)
    next_gen = _optimizer_apply_generation(model, configuration, request, grads)
    _uses_blockwise_q8(configuration.optimizer_variant, model) &&
        _require_blockwise_q8_supported(backend)
    active_d = backend_array(backend, active_mask)
    empty_ledger = NeuronResetGenerationLedger(
        "0000000000000000000000000000000000000000000000000000000000000000",
        (),
    )
    resident = compute_place_optimizer_state(
        backend,
        model,
        configuration,
        gen,
        request.optimizer_state,
        empty_ledger,
    )
    plan = plan_parameter_shapes(model)
    params_d = Tuple(
        backend_array(
            backend,
            _compute_native_f32_array(plan[i].shape.dimensions, parameter_values(entry)),
        ) for (i, entry) in enumerate(request.parameter_registry)
    )
    grads_d = Tuple(
        backend_array(backend, _compute_native_f32_array(plan[i].shape.dimensions, g))
        for (i, g) in enumerate(grads)
    )
    step_fn = backend_compile_step(backend, _compute_whole_model_optimizer_step)
    next_p_d, next_m_d, next_bp1_d, next_bp2_d, ok_d = step_fn(
        params_d,
        grads_d,
        resident.moments,
        resident.first_beta_products,
        resident.second_beta_products,
        active_d,
        resident.codebooks,
        specs,
        hyper,
    )
    Bool(backend_to_host(backend, ok_d)) ||
        throw(OptimizerError(:nonfinite_update, "AdamW update produced nonfinite value"))
    next_resident = ComputeResidentOptimizerState(
        resident.optimizer_variant,
        next_m_d,
        next_bp1_d,
        next_bp2_d,
        resident.codebooks,
        resident.update_count + UInt64(1),
        next_gen,
        empty_ledger,
        nothing,
    )
    next_params =
        [_compute_flat_f32_vector(backend_to_host(backend, arr)) for arr in next_p_d]
    next_registry = _parameter_registry_from_values(model, next_params, next_gen)
    next_state =
        compute_optimizer_state_to_host(backend, model, configuration, next_resident).optimizer_state
    _validate_parameter_registry(model, next_registry)
    return OptimizerStepCandidate(next_registry, next_state)
end
