"""Primitive Enzyme reverse rules for compute casts, stored activations, linear, SwiGLU, and RMSNorm operations."""

const _COMPUTE_ACTIVE_DUP = Union{Duplicated,DuplicatedNoNeed}
const _COMPUTE_REV1 = EnzymeRules.RevConfigWidth{1}
const _COMPUTE_SCALAR_T = Union{Float32,Core.BFloat16}
const _COMPUTE_UNARY_BOUNDARY_FN = Union{
    typeof(Kamerton.compute_cast),
    typeof(Kamerton.compute_activation_store),
    typeof(Kamerton.compute_param_quantize_f32),
}

function EnzymeRules.augmented_primal(
    config::_COMPUTE_REV1,
    fn::Const{<:_COMPUTE_UNARY_BOUNDARY_FN},
    ::Type{RT},
    ::Const{Type{T}},
    values::Annotation{<:AbstractArray},
) where {RT,T<:_COMPUTE_SCALAR_T}
    primal = fn.val(T, values.val)
    shadow =
        EnzymeRules.needs_shadow(config) ? Kamerton.compute_zeros_like(primal) : nothing
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? primal : nothing,
        shadow,
        shadow,
    )
end

function EnzymeRules.reverse(
    ::_COMPUTE_REV1,
    fn::Const{F},
    ::Type{RT},
    tape,
    ::Const{Type{T}},
    values::Annotation{<:AbstractArray},
) where {RT,T<:_COMPUTE_SCALAR_T,F<:_COMPUTE_UNARY_BOUNDARY_FN}
    if tape !== nothing && values isa _COMPUTE_ACTIVE_DUP
        if fn.val === Kamerton.compute_cast
            _compute_accumulate_tangent!(values.dval, tape)
        elseif fn.val === Kamerton.compute_activation_store
            # GRAPH-001 activation gradient boundary: upstream gradient stored in T, widened to FP32.
            values.dval .+= Kamerton.compute_cast_scalar.(Float32, tape)
        else
            # Parameter gradient accumulates in full Float32 precision (never narrowed to BF16).
            values.dval .+= tape
        end
        zero_val =
            fn.val === Kamerton.compute_param_quantize_f32 ? 0.0f0 :
            Kamerton._compute_zero_scalar(T)
        fill!(tape, zero_val)
    end
    return (nothing, nothing)
end

function EnzymeRules.augmented_primal(
    config::_COMPUTE_REV1,
    ::Const{typeof(Kamerton.compute_linear_f32)},
    ::Type{RT},
    backend::Const{<:Kamerton.AbstractComputeBackend},
    input::Annotation{<:AbstractMatrix},
    weight::Annotation{<:AbstractMatrix},
) where {RT}
    T = Kamerton.compute_scalar_type(input.val)
    w_t = T === Float32 ? weight.val : Kamerton.compute_cast(T, weight.val)
    primal = Kamerton.backend_gemm_f32_nt(backend.val, input.val, w_t)
    shadow =
        EnzymeRules.needs_shadow(config) ? Kamerton.compute_zeros_like(primal) : nothing
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? primal : nothing,
        shadow,
        (shadow, input.val, w_t),
    )
end

function _compute_linear_reverse!(
    backend::Kamerton.AbstractComputeBackend,
    input::Annotation{<:AbstractMatrix},
    weight::Annotation{<:AbstractMatrix},
    x_val::AbstractMatrix,
    w_t::AbstractMatrix,
    dy_t::AbstractMatrix,
)
    if input isa _COMPUTE_ACTIVE_DUP
        dx_f32 = Kamerton.backend_gemm_f32_nn(backend, dy_t, w_t)
        _compute_accumulate_tangent!(input.dval, dx_f32)
    end
    if weight isa _COMPUTE_ACTIVE_DUP
        Kamerton.backend_gemm_f32_tn_add!(backend, weight.dval, dy_t, x_val)
    end
    return nothing
end

function EnzymeRules.reverse(
    ::_COMPUTE_REV1,
    ::Const{typeof(Kamerton.compute_linear_f32)},
    ::Type{RT},
    tape,
    backend::Const{<:Kamerton.AbstractComputeBackend},
    input::Annotation{<:AbstractMatrix},
    weight::Annotation{<:AbstractMatrix},
) where {RT}
    shadow, x_val, w_t = tape
    if shadow !== nothing
        T = Kamerton.compute_scalar_type(x_val)
        dy_t = T === Float32 ? shadow : Kamerton.compute_cast(T, shadow)
        _compute_linear_reverse!(backend.val, input, weight, x_val, w_t, dy_t)
        fill!(shadow, 0.0f0)
    end
    return (nothing, nothing, nothing)
end

function EnzymeRules.augmented_primal(
    config::_COMPUTE_REV1,
    ::Const{typeof(Kamerton.compute_stop_gradient)},
    ::Type{RT},
    values::Annotation{<:AbstractArray},
) where {RT}
    primal = EnzymeRules.needs_primal(config) ? values.val : nothing
    shadow =
        EnzymeRules.needs_shadow(config) ? Kamerton.compute_zeros_like(values.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end

EnzymeRules.reverse(
    ::_COMPUTE_REV1,
    ::Const{typeof(Kamerton.compute_stop_gradient)},
    ::Type{RT},
    tape,
    ::Annotation{<:AbstractArray},
) where {RT} = (nothing,)

@inline function _compute_scaled_cotangent(
    ::Type{T},
    cotangent::AbstractMatrix,
    dret::Float32,
) where {T}
    return dret === 1.0f0 ? cotangent :
           Kamerton.compute_cast(
        T,
        Kamerton.compute_cast_scalar.(Float32, cotangent) .* dret,
    )
end

function EnzymeRules.augmented_primal(
    config::_COMPUTE_REV1,
    ::Const{typeof(Kamerton.compute_linear_vjp_scalar)},
    ::Type{RT},
    backend::Const{<:Kamerton.AbstractComputeBackend},
    input::Annotation{<:AbstractMatrix},
    weight::Annotation{<:AbstractMatrix},
    cotangent::Const{<:AbstractMatrix},
) where {RT}
    primal =
        EnzymeRules.needs_primal(config) ?
        Kamerton.compute_linear_vjp_scalar(
            backend.val,
            input.val,
            weight.val,
            cotangent.val,
        ) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
    ::_COMPUTE_REV1,
    ::Const{typeof(Kamerton.compute_linear_vjp_scalar)},
    dret::Active{Float32},
    tape,
    backend::Const{<:Kamerton.AbstractComputeBackend},
    input::Annotation{<:AbstractMatrix},
    weight::Annotation{<:AbstractMatrix},
    cotangent::Const{<:AbstractMatrix},
)
    T = Kamerton.compute_scalar_type(input.val)
    w_t = T === Float32 ? weight.val : Kamerton.compute_cast(T, weight.val)
    dy_t = _compute_scaled_cotangent(T, cotangent.val, dret.val)
    _compute_linear_reverse!(backend.val, input, weight, input.val, w_t, dy_t)
    return (nothing, nothing, nothing, nothing)
end

Base.@noinline function _compute_bound_linear_vjp_scalar(
    backend::Kamerton.AbstractComputeBackend,
    input::AbstractMatrix{T},
    weight_f32::AbstractMatrix,
    cotangent_t::AbstractMatrix,
    prepared::_ComputeBoundLinearWeight{<:AbstractMatrix,<:AbstractMatrix{T}},
) where {T<:_COMPUTE_SCALAR_T}
    w_t = _require_bound_linear_weight(weight_f32, prepared, T)
    acc = Kamerton.backend_gemm_f32_nt(backend, input, w_t)
    return sum(acc .* Kamerton.compute_cast(Float32, cotangent_t))
end

function EnzymeRules.augmented_primal(
    config::_COMPUTE_REV1,
    ::Const{typeof(_compute_bound_linear_vjp_scalar)},
    ::Type{RT},
    backend::Const{<:Kamerton.AbstractComputeBackend},
    input::Annotation{<:AbstractMatrix{T}},
    weight::Annotation{<:AbstractMatrix},
    cotangent::Const{<:AbstractMatrix},
    prepared::Const{<:_ComputeBoundLinearWeight{<:AbstractMatrix,<:AbstractMatrix{T}}},
) where {RT,T<:_COMPUTE_SCALAR_T}
    w_t = _require_bound_linear_weight(weight.val, prepared.val, T)
    primal =
        EnzymeRules.needs_primal(config) ?
        sum(
            Kamerton.backend_gemm_f32_nt(backend.val, input.val, w_t) .*
            Kamerton.compute_cast(Float32, cotangent.val),
        ) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, w_t)
end

function EnzymeRules.reverse(
    ::_COMPUTE_REV1,
    ::Const{typeof(_compute_bound_linear_vjp_scalar)},
    dret::Active{Float32},
    tape,
    backend::Const{<:Kamerton.AbstractComputeBackend},
    input::Annotation{<:AbstractMatrix{T}},
    weight::Annotation{<:AbstractMatrix},
    cotangent::Const{<:AbstractMatrix},
    prepared::Const{<:_ComputeBoundLinearWeight{<:AbstractMatrix,<:AbstractMatrix{T}}},
) where {T<:_COMPUTE_SCALAR_T}
    dy_t = _compute_scaled_cotangent(T, cotangent.val, dret.val)
    _compute_linear_reverse!(backend.val, input, weight, input.val, tape, dy_t)
    return (nothing, nothing, nothing, nothing, nothing)
end

function EnzymeRules.augmented_primal(
    config::_COMPUTE_REV1,
    ::Const{typeof(Kamerton._compute_swiglu_vjp_scalar)},
    ::Type{RT},
    up::Annotation{<:AbstractMatrix},
    gate::Annotation{<:AbstractMatrix},
    cot::Const{<:AbstractMatrix},
) where {RT}
    primal =
        EnzymeRules.needs_primal(config) ?
        Kamerton._compute_swiglu_vjp_scalar(up.val, gate.val, cot.val) : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
    ::_COMPUTE_REV1,
    ::Const{typeof(Kamerton._compute_swiglu_vjp_scalar)},
    dret::Active{Float32},
    tape,
    up::Annotation{<:AbstractMatrix},
    gate::Annotation{<:AbstractMatrix},
    cot::Const{<:AbstractMatrix},
)
    up_active = up isa _COMPUTE_ACTIVE_DUP
    gate_active = gate isa _COMPUTE_ACTIVE_DUP
    if up_active && gate_active
        _compute_swiglu_reverse_both!(
            up.dval,
            gate.dval,
            up.val,
            gate.val,
            cot.val,
            dret.val,
        )
    elseif up_active
        up.dval .= _compute_swiglu_du_acc.(up.dval, gate.val, cot.val, dret.val)
    elseif gate_active
        gate.dval .= _compute_swiglu_dg_acc.(gate.dval, up.val, gate.val, cot.val, dret.val)
    end
    return (nothing, nothing, nothing)
end

function EnzymeRules.augmented_primal(
    config::_COMPUTE_REV1,
    ::Const{typeof(Kamerton._compute_rms_norm_vjp_scalar)},
    ::Type{RT},
    x::Annotation{<:AbstractMatrix},
    scale_f32::Annotation{<:AbstractVector},
    inv_rms::Const{<:AbstractVector},
    cot::Const{<:AbstractMatrix},
) where {RT}
    primal =
        EnzymeRules.needs_primal(config) ?
        Kamerton._compute_rms_norm_vjp_scalar(x.val, scale_f32.val, inv_rms.val, cot.val) :
        nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(
    ::_COMPUTE_REV1,
    ::Const{typeof(Kamerton._compute_rms_norm_vjp_scalar)},
    dret::Active{Float32},
    tape,
    x::Annotation{<:AbstractMatrix},
    scale_f32::Annotation{<:AbstractVector},
    inv_rms::Const{<:AbstractVector},
    cot::Const{<:AbstractMatrix},
)
    x_active = x isa _COMPUTE_ACTIVE_DUP
    scale_active = scale_f32 isa _COMPUTE_ACTIVE_DUP
    (x_active || scale_active) || return (nothing, nothing, nothing, nothing)
    rows, cols = _compute_rms_norm_check_axes(x.val, scale_f32.val, inv_rms.val, cot.val)
    if x_active
        axes(x.dval) == (rows, cols) ||
            throw(DimensionMismatch("dx axes differ from RMSNorm input"))
    end
    if scale_active
        axes(scale_f32.dval, 1) == cols ||
            throw(DimensionMismatch("dscale axes differ from RMSNorm scale"))
    end
    row_dot = x_active ? fill!(similar(inv_rms.val, Float32), 0.0f0) : nothing
    dscale = scale_active ? scale_f32.dval : nothing
    _compute_rms_norm_reverse_pass1!(
        row_dot,
        dscale,
        x.val,
        scale_f32.val,
        inv_rms.val,
        cot.val,
        dret.val,
        rows,
        cols,
    )
    if x_active
        _compute_rms_norm_reverse_dx!(
            x.dval,
            x.val,
            scale_f32.val,
            inv_rms.val,
            cot.val,
            row_dot,
            dret.val,
            rows,
            cols,
        )
    end
    return (nothing, nothing, nothing, nothing)
end
