"""
Whole-model traced optimizer transition kernels, in-place conditional `select` commit
for `donated_args=:auto`, and resident `compute_reset_neurons` wired to
`NeuronResetGenerationLedger`, `ParameterRegistry`, and `OptimizerState`.
"""

@inline _compute_to_row_major_flat(values::AbstractVector) = values
@inline _compute_to_row_major_flat(values::AbstractMatrix) = vec(permutedims(values))

@inline _compute_from_row_major_flat(flat, ::AbstractVector, ::Int, ::Int) = flat
@inline _compute_from_row_major_flat(flat, ::AbstractMatrix, rows::Int, cols::Int) =
    permutedims(reshape(flat, (cols, rows)))

function _compute_slice_cohorts_native(
    cohorts::_ComputeCohortVectors,
    spec::_ComputeParameterCohortSpec,
)
    rng = spec.cohort_base:(spec.cohort_base+spec.cohort_len-1)
    b1, b2, act = cohorts.first_bp[rng], cohorts.second_bp[rng], cohorts.active[rng]
    spec.kind === :vector && return b1, b2, act
    dims = spec.kind === :row_weight ? (spec.rows, 1) : (1, spec.cols)
    return reshape(b1, dims), reshape(b2, dims), reshape(act, dims)
end

function _compute_slice_cohort_vectors(
    cohorts::_ComputeCohortVectors,
    spec::_ComputeParameterCohortSpec,
)
    rng = spec.cohort_base:(spec.cohort_base+spec.cohort_len-1)
    b1, b2, act = cohorts.first_bp[rng], cohorts.second_bp[rng], cohorts.active[rng]
    spec.kind === :vector && return b1, b2, act
    if spec.kind === :row_weight
        return repeat(b1; inner = spec.cols),
        repeat(b2; inner = spec.cols),
        repeat(act; inner = spec.cols)
    end
    return repeat(b1; outer = spec.rows),
    repeat(b2; outer = spec.rows),
    repeat(act; outer = spec.rows)
end

function _compute_step_param_entry(
    param::AbstractArray,
    grad::AbstractArray,
    moment::ComputeBinary32Moments,
    spec::_ComputeParameterCohortSpec,
    cohorts::_ComputeCohortVectors,
    ::_ComputeQ8Codebooks,
    hyper::_ComputeOptimizerHyperparameters,
)
    b1, b2, act = _compute_slice_cohorts_native(cohorts, spec)
    decay_multiplier =
        spec.uses_weight_decay ? Float32(1.0f0 - hyper.decay_fraction) : 1.0f0
    # _compute_whole_model_optimizer_step already checked _compute_bp_valid on cand_bp1/cand_bp2.
    step = compute_adamw_update(
        param,
        grad,
        moment.first,
        moment.second,
        b1,
        b2,
        act;
        beta_one = hyper.beta_one,
        beta_two = hyper.beta_two,
        learning_rate = hyper.learning_rate,
        optimizer_epsilon = hyper.optimizer_epsilon,
        decay_multiplier,
        check_cohorts = false,
    )
    return step.parameters,
    ComputeBinary32Moments(step.first_moments, step.second_moments),
    step.all_finite
end

function _compute_step_param_entry(
    param::AbstractArray,
    grad::AbstractArray,
    moment::ComputeQ8Moments,
    spec::_ComputeParameterCohortSpec,
    cohorts::_ComputeCohortVectors,
    codebooks::_ComputeQ8Codebooks,
    hyper::_ComputeOptimizerHyperparameters,
)
    b1, b2, act = _compute_slice_cohort_vectors(cohorts, spec)
    decay_mult = spec.uses_weight_decay ? Float32(1.0f0 - hyper.decay_fraction) : 1.0f0
    in_ok =
        compute_q8_storage_valid(moment.first_codes, moment.first_scales, true) &
        compute_q8_storage_valid(moment.second_codes, moment.second_scales, false)
    p_flat, cand_m, step_ok = _compute_q8_param_step(
        _compute_to_row_major_flat(param),
        _compute_to_row_major_flat(grad),
        moment,
        b1,
        b2,
        act,
        codebooks,
        hyper,
        decay_mult;
        check_cohorts = false,
    )
    out_ok =
        compute_q8_storage_valid(cand_m.first_codes, cand_m.first_scales, true) &
        compute_q8_storage_valid(cand_m.second_codes, cand_m.second_scales, false)
    return _compute_from_row_major_flat(p_flat, param, spec.rows, spec.cols),
    cand_m,
    in_ok & step_ok & out_ok
end

@inline _compute_bp_valid(bp) =
    isfinite.(bp) .& (bp .>= 0.0f0) .& (bp .< 1.0f0) .& .!signbit.(bp) .& ((1.0f0 .- bp) .> 0.0f0)

"""Whole-model traced optimizer transition over generic `Array` / `TracedRArray` tuples."""
function _compute_whole_model_optimizer_step(
    params::Tuple,
    grads::Tuple,
    moments::Tuple,
    first_bp::AbstractVector,
    second_bp::AbstractVector,
    active_cohorts::AbstractVector,
    codebooks::_ComputeQ8Codebooks,
    specs::Tuple,
    hyper::_ComputeOptimizerHyperparameters,
)
    cand_bp1 =
        ifelse.(active_cohorts, compute_cast(Float32, first_bp .* hyper.beta_one), first_bp)
    cand_bp2 = ifelse.(
        active_cohorts,
        compute_cast(Float32, second_bp .* hyper.beta_two),
        second_bp,
    )
    bp_ok =
        all(isfinite.(first_bp) .& isfinite.(second_bp)) & all(
            .!active_cohorts .| (_compute_bp_valid(cand_bp1) .& _compute_bp_valid(cand_bp2)),
        )
    cohorts = _ComputeCohortVectors(cand_bp1, cand_bp2, active_cohorts)
    stepped = ntuple(length(params)) do idx
        _compute_step_param_entry(
            params[idx],
            grads[idx],
            moments[idx],
            specs[idx],
            cohorts,
            codebooks,
            hyper,
        )
    end
    params_ok = foldl(&, map(entry -> entry[3], stepped); init = true)
    return map(entry -> entry[1], stepped),
    map(entry -> entry[2], stepped),
    cand_bp1,
    cand_bp2,
    bp_ok & params_ok
end

function _compute_commit_moment_entry!(
    c,
    d::ComputeBinary32Moments,
    n::ComputeBinary32Moments,
)
    d.first .= ifelse.(c, n.first, d.first)
    d.second .= ifelse.(c, n.second, d.second)
    return nothing
end

function _compute_commit_moment_entry!(c, d::ComputeQ8Moments, n::ComputeQ8Moments)
    d.first_codes .= ifelse.(c, n.first_codes, d.first_codes)
    d.first_scales .= ifelse.(c, n.first_scales, d.first_scales)
    d.second_codes .= ifelse.(c, n.second_codes, d.second_codes)
    d.second_scales .= ifelse.(c, n.second_scales, d.second_scales)
    return nothing
end

"""In-place conditional `select` commit for `donated_args=:auto` with zero A/B state slots."""
function _compute_commit_optimizer_state!(
    commit_ok,
    params::Tuple,
    cand_params::Tuple,
    moments::Tuple,
    cand_moments::Tuple,
    first_bp::AbstractVector,
    cand_bp1::AbstractVector,
    second_bp::AbstractVector,
    cand_bp2::AbstractVector,
)
    for idx in eachindex(params)
        params[idx] .= ifelse.(commit_ok, cand_params[idx], params[idx])
        _compute_commit_moment_entry!(commit_ok, moments[idx], cand_moments[idx])
    end
    first_bp .= ifelse.(commit_ok, cand_bp1, first_bp)
    second_bp .= ifelse.(commit_ok, cand_bp2, second_bp)
    return nothing
end

function _compute_reset_mask_and_values(descriptor::ParameterShapeDescriptor, slices)
    n = Int(descriptor.shape.checked_element_count)
    mask = falses(n)
    values = zeros(Float32, n)
    for idx = 1:n
        replacement = _reset_replacement(descriptor, UInt64(idx - 1), slices)
        if replacement !== nothing
            mask[idx] = true
            values[idx] = replacement
        end
    end
    return Vector{Bool}(mask), values
end

function _compute_reset_binary32_kernel(
    param::AbstractArray,
    moment::ComputeBinary32Moments,
    mask::AbstractVector,
    values::AbstractVector,
    rows::Int,
    cols::Int,
)
    mask_p = _compute_from_row_major_flat(mask, param, rows, cols)
    vals_p = _compute_from_row_major_flat(values, param, rows, cols)
    mask_m = _compute_from_row_major_flat(mask, moment.first, rows, cols)
    return (
        ifelse.(mask_p, vals_p, param),
        ComputeBinary32Moments(
            ifelse.(mask_m, 0.0f0, moment.first),
            ifelse.(mask_m, 0.0f0, moment.second),
        ),
    )
end

function _compute_reset_q8_moment(mask, codes, scales, codebook, is_signed::Bool)
    zeroed = ifelse.(mask, 0.0f0, compute_q8_decode(codes, scales, codebook))
    cand_codes, cand_scales = compute_q8_encode(zeroed, codebook, is_signed)
    return compute_q8_select_blocks(mask, codes, scales, cand_codes, cand_scales)
end

function _compute_reset_q8_kernel(
    param::AbstractArray,
    moment::ComputeQ8Moments,
    mask::AbstractVector,
    values::AbstractVector,
    codebooks::_ComputeQ8Codebooks,
    rows::Int,
    cols::Int,
)
    param_flat = ifelse.(mask, values, _compute_to_row_major_flat(param))
    c1, s1 = _compute_reset_q8_moment(
        mask,
        moment.first_codes,
        moment.first_scales,
        codebooks.signed,
        true,
    )
    c2, s2 = _compute_reset_q8_moment(
        mask,
        moment.second_codes,
        moment.second_scales,
        codebooks.unsigned,
        false,
    )
    return (
        _compute_from_row_major_flat(param_flat, param, rows, cols),
        ComputeQ8Moments(c1, s1, c2, s2),
    )
end

_compute_reset_beta_products_kernel(
    first_bp::AbstractVector,
    second_bp::AbstractVector,
    cohort_mask::AbstractVector,
) = (ifelse.(cohort_mask, 1.0f0, first_bp), ifelse.(cohort_mask, 1.0f0, second_bp))

function _compute_reset_param_and_moment(
    backend::AbstractComputeBackend,
    param::AbstractArray,
    moment,
    mask_host::Vector{Bool},
    vals_host::Vector{Float32},
    codebooks::_ComputeQ8Codebooks,
    spec::_ComputeParameterCohortSpec,
)
    any(mask_host) || return param, moment
    mask_d, vals_d = backend_array(backend, mask_host), backend_array(backend, vals_host)
    if moment isa ComputeBinary32Moments
        fn = backend_compile_step(backend, _compute_reset_binary32_kernel)
        return fn(param, moment, mask_d, vals_d, spec.rows, spec.cols)
    end
    fn = backend_compile_step(backend, _compute_reset_q8_kernel)
    return fn(param, moment, mask_d, vals_d, codebooks, spec.rows, spec.cols)
end

function _compute_host_flat_params(backend::AbstractComputeBackend, resident_params::Tuple)
    return Vector{Float32}[
        let arr = backend_to_host(backend, param)
            arr isa AbstractMatrix ? row_major_from_matrix(arr) : Vector{Float32}(arr)
        end for param in resident_params
    ]
end

function _compute_apply_device_reset(
    backend::AbstractComputeBackend,
    model::ModelConfiguration,
    plan,
    specs::Tuple,
    resident_params::Tuple,
    resident_state::ComputeResidentOptimizerState,
    slices,
)
    next_pairs = ntuple(length(plan)) do idx
        mask_h, vals_h = _compute_reset_mask_and_values(plan[idx], slices)
        _compute_reset_param_and_moment(
            backend,
            resident_params[idx],
            resident_state.moments[idx],
            mask_h,
            vals_h,
            resident_state.codebooks,
            specs[idx],
        )
    end
    cohort_mask_h = falses(Int(_optimizer_cohort_count(model)))
    for slice in slices
        cohort_mask_h[Int(slice.selection.update_cohort_ordinal)+1] = true
    end
    reset_bp_fn = backend_compile_step(backend, _compute_reset_beta_products_kernel)
    first_bp, second_bp = reset_bp_fn(
        resident_state.first_beta_products,
        resident_state.second_beta_products,
        backend_array(backend, Vector{Bool}(cohort_mask_h)),
    )
    return (;
        params = map(first, next_pairs),
        moments = map(last, next_pairs),
        first_bp,
        second_bp,
    )
end

"""
Execute a fail-closed resident `reset-neurons` transaction on `backend`, wired to
`NeuronResetGenerationLedger`, `ParameterRegistry`, and `OptimizerState`.

Leaves all prior resident buffers and metadata strictly untouched on any refusal.
"""
function compute_reset_neurons(
    backend::AbstractComputeBackend,
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    expected_configuration_sha256::AbstractString,
    resident_params::Tuple,
    resident_state::ComputeResidentOptimizerState,
    selected_coordinates,
    authorities::OptimizerResetAuthorityValues,
    material_provider::AbstractOptimizerResetMaterialProvider,
)
    plan = plan_parameter_shapes(model)
    host_registry = _parameter_registry_from_values(
        model,
        _compute_host_flat_params(backend, resident_params),
        resident_state.parameter_generation_id,
    )
    host_state =
        compute_optimizer_state_to_host(backend, model, configuration, resident_state)
    prior_ledger_payload =
        _encode_neuron_reset_ledger(model, resident_state.neuron_reset_generation_ledger)
    request = OptimizerResetRequest(
        host_registry,
        host_state,
        Tuple(selected_coordinates),
        prior_ledger_payload,
        authorities,
    )
    gen, prior_ledger = _authenticate_reset_current(
        model,
        configuration,
        expected_configuration_sha256,
        request,
    )
    next_ledger, slices = _prepare_reset_material(
        model,
        prior_ledger,
        gen,
        request.selected_coordinates,
        request.authorities,
        material_provider,
    )
    _uses_blockwise_q8(configuration.optimizer_variant, model) &&
        _require_blockwise_q8_supported(backend)
    updated = _compute_apply_device_reset(
        backend,
        model,
        plan,
        _compute_parameter_cohort_specs(model),
        resident_params,
        resident_state,
        slices,
    )
    return _compute_finalize_reset_candidate(
        backend,
        model,
        configuration,
        request,
        (; generation = gen, next_ledger, slices),
        resident_state,
        updated,
    )
end

function _compute_finalize_reset_candidate(
    backend::AbstractComputeBackend,
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    request::OptimizerResetRequest,
    plan_info,
    resident_state::ComputeResidentOptimizerState,
    updated,
)
    gen, next_ledger, slices = plan_info.generation, plan_info.next_ledger, plan_info.slices
    next_ledger_payload = _encode_neuron_reset_ledger(model, next_ledger)
    next_ledger_sha = bytes2hex(sha256(next_ledger_payload))
    next_gen = _optimizer_device_reset_next_generation(
        gen,
        resident_state.update_count,
        request.authorities.configuration_sha256,
        request.authorities,
        next_ledger_sha,
        slices,
    )
    next_gen.value != gen.value || throw(
        OptimizerError(
            :parameter_generation_unchanged,
            "reset did not advance the parameter generation",
        ),
    )
    event, event_payload = _build_reset_event(
        configuration,
        request.authorities,
        gen.value,
        next_gen.value,
        request.authorities.generation_ledger_sha256,
        next_ledger_sha,
        slices,
    )
    event_sha = bytes2hex(sha256(event_payload))
    next_resident = ComputeResidentOptimizerState(
        resident_state.optimizer_variant,
        updated.moments,
        updated.first_bp,
        updated.second_bp,
        resident_state.codebooks,
        resident_state.update_count,
        next_gen,
        next_ledger,
        _NativeResetHistory(event, String(copy(event_payload)), event_sha),
    )
    next_registry = _parameter_registry_from_values(
        model,
        _compute_host_flat_params(backend, updated.params),
        next_gen,
    )
    _validate_parameter_registry(model, next_registry)
    next_state =
        compute_optimizer_state_to_host(backend, model, configuration, next_resident)
    candidate = OptimizerResetCandidate(
        model,
        next_registry,
        next_state,
        next_ledger_payload,
        next_ledger_sha,
        event,
        event_payload,
        event_sha,
        Val(:owned),
    )
    return (; candidate, resident_params = updated.params, resident_state = next_resident)
end
