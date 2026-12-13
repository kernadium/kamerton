"""
Reactant/XLA backend hooks for the generic `AbstractArray{T}` Julia compute engine.

Under `ReactantComputeBackend`, BF16 rounding boundaries are preserved in a single
Reactant compile pass via `Reactant.Ops.optimization_barrier` +
`Reactant.Ops.ignore_derivatives`, pre-inline `Reactant.Compiler.enzyme_pass`, and
`xla_allow_excess_precision = false`.
`ReactantComputeBackend` specializes `compute_graph_backward` for compiled execution.
Its backward barriers call the graph differentiation methods in `enzyme_graph_backward.jl`;
`KamertonEnzymeExt` loads those methods and the primitive rules in `enzyme_cpu_rules.jl`.
"""

"""Reactant/XLA backend implementing the 5-hook compute backend contract."""
struct ReactantComputeBackend <: Kamerton.AbstractComputeBackend
    backend_name::String

    function ReactantComputeBackend(backend_name::String)
        backend_name in ("cpu", "rocm") || throw(
            Kamerton.CapabilityRefused("unsupported_reactant_backend: " * backend_name),
        )
        return new(backend_name)
    end
end

function _reactant_backend_client_device(backend::ReactantComputeBackend)
    # Reactant.XLA.client(name) lazily initializes an uninitialized backend via
    # initialize_backends, which overwrites global_backend_state.default_client with
    # the newly initialized client. Snapshot and restore the pre-existing default
    # client so explicit placement on another backend never mutates default_backend().
    previous_default =
        Reactant.XLA.global_backend_state.initialized ? Reactant.XLA.default_backend() :
        nothing
    client = try
        Reactant.XLA.client(backend.backend_name)
    finally
        if previous_default !== nothing &&
           Reactant.XLA.default_backend() !== previous_default
            Reactant.XLA.set_default_backend(previous_default)
        end
    end
    return client, Reactant.XLA.default_device(client)
end

function Kamerton.backend_array(backend::ReactantComputeBackend, values::AbstractArray)
    client, device = _reactant_backend_client_device(backend)
    return Reactant.to_rarray(values; client, device)
end

Kamerton.compute_scalar_type(::Reactant.TracedRArray{T}) where {T} = T
Kamerton.compute_scalar_type(::Reactant.ConcreteRArray{T}) where {T} = T
Kamerton.compute_cast(::Type{T}, values::Reactant.TracedRArray{T}) where {T} = values
Kamerton.compute_cast(::Type{T}, values::Reactant.TracedRArray) where {T} =
    Reactant.TracedRNumber{T}.(values)
Kamerton.compute_cast_scalar(::Type{T}, value::Reactant.TracedRNumber) where {T} =
    Reactant.TracedRNumber{T}(value)
Kamerton._compute_array_all_finite(arr::Reactant.TracedRArray) = all(isfinite.(arr))

Kamerton.backend_to_host(::ReactantComputeBackend, values::AbstractArray) = Array(values)
Kamerton.backend_to_host(::ReactantComputeBackend, value::Reactant.ConcreteRNumber) =
    Reactant.to_number(value)

function _reactant_compute_compile_options(; donate::Bool = false, sync::Bool = true)
    base = _reactant_dot_compile_options()
    # Run Enzyme-MLIR before MLIR inlining/canonicalization so activation-gradient BF16
    # boundaries survive AD, disable XLA excess-precision folding so post-Enzyme
    # convert(f32 -> bf16) -> convert(bf16 -> f32) rounding boundaries stay intact, and
    # fold layout-only entry/exit transpose-reshape pairs so unmodified arguments stay in
    # preserved_args without enabling precision-altering HLO rewrite patterns.
    layout_fold_passes =
        "enzyme-hlo-generate-td{patterns=transpose_transpose;transpose_is_reshape;merge_consecutive_reshapes;reshape_op_canon}," *
        "transform-interpreter,enzyme-hlo-remove-transform,canonicalize"
    pass_pipeline =
        "mark-func-memory-effects,enzyme-batch," *
        Reactant.Compiler.enzyme_pass *
        ",inline{default-pipeline=canonicalize max-iterations=4},symbol-dce,canonicalize,cse,remove-unnecessary-enzyme-ops,enzyme-simplify-math," *
        layout_fold_passes
    debug_options = merge(base.xla_debug_options, (; xla_allow_excess_precision = false))
    return Reactant.CompileOptions(;
        optimization_passes = pass_pipeline,
        xla_debug_options = debug_options,
        sync = sync ? base.sync : false,
        donated_args = donate ? :auto : base.donated_args,
    )
end

const _REACTANT_COMPILED_STEP_LOCK = ReentrantLock()
const _REACTANT_COMPILED_STEP_CACHE = Dict{Any,Any}()

_reactant_compiled_step_cache_size() = lock(_REACTANT_COMPILED_STEP_LOCK) do
    length(_REACTANT_COMPILED_STEP_CACHE)
end

_reactant_compile_arg_key(arg::AbstractArray) = (typeof(arg), size(arg))
_reactant_compile_arg_key(arg::Reactant.ConcreteRNumber) = typeof(arg)
_reactant_compile_arg_key(arg::Tuple) = map(_reactant_compile_arg_key, arg)
_reactant_compile_arg_key(arg::NamedTuple) =
    (typeof(arg), map(_reactant_compile_arg_key, values(arg)))
_reactant_compile_arg_key(arg::Union{Number,Symbol,AbstractString,Type,Val,Nothing}) =
    (typeof(arg), arg)
function _reactant_compile_arg_key(arg)
    T = typeof(arg)
    if isstructtype(T) && !isprimitivetype(T) && fieldcount(T) > 0
        return (T, ntuple(i -> _reactant_compile_arg_key(getfield(arg, i)), fieldcount(T)))
    end
    return (T, arg)
end

function _reactant_synchronize_value(value)
    if value isa Union{Reactant.ConcreteRArray,Reactant.ConcreteRNumber}
        _reactant_sync_completion(value)
        return nothing
    elseif value isa Tuple
        foreach(_reactant_synchronize_value, value)
        return nothing
    elseif value isa NamedTuple
        foreach(_reactant_synchronize_value, values(value))
        return nothing
    end
    T = typeof(value)
    if isstructtype(T) && !isprimitivetype(T) && fieldcount(T) > 0
        for idx = 1:fieldcount(T)
            _reactant_synchronize_value(getfield(value, idx))
        end
    end
    return nothing
end

Kamerton.backend_synchronize(::ReactantComputeBackend, value) =
    _reactant_synchronize_value(value)

function Kamerton.backend_execution_scope(
    operation::Function,
    backend::ReactantComputeBackend,
)
    return Base.ScopedValues.with(
        operation,
        _REACTANT_SUBNORMAL_PROBE_REQUIRED => (backend.backend_name != "cpu"),
    )
end

Kamerton.backend_uses_prediction_workspace(::ReactantComputeBackend) = false

function _reactant_get_or_compile_step(
    backend::ReactantComputeBackend,
    step_fn,
    args;
    donate::Bool = false,
    sync::Bool = true,
)
    key = (
        backend.backend_name,
        _REACTANT_SUBNORMAL_PROBE_REQUIRED[],
        _reactant_autotune_debug_options(),
        donate,
        sync,
        step_fn,
        map(_reactant_compile_arg_key, args),
    )
    client, _ = _reactant_backend_client_device(backend)
    return lock(_REACTANT_COMPILED_STEP_LOCK) do
        get!(_REACTANT_COMPILED_STEP_CACHE, key) do
            Reactant.@compile compile_options =
                _reactant_compute_compile_options(; donate, sync) client = client step_fn(
                args...,
            )
        end
    end
end

function Kamerton.backend_prepare_step(
    backend::ReactantComputeBackend,
    step_fn,
    sample_args...;
    donate::Bool = false,
    sync::Bool = true,
)
    return _reactant_get_or_compile_step(backend, step_fn, sample_args; donate, sync)
end

function Kamerton.backend_compile_step(
    backend::ReactantComputeBackend,
    step_fn;
    donate::Bool = false,
    sync::Bool = true,
)
    return (args...) -> begin
        compiled = _reactant_get_or_compile_step(backend, step_fn, args; donate, sync)
        return compiled(args...)
    end
end

function _reactant_bf16_barrier_ste_f32(values::Reactant.TracedRArray{Float32,N}) where {N}
    # NUMERICS-001 requires an explicit BF16 rounding boundary that XLA GPU cannot fold
    # across convert(f32->bf16)->convert(bf16->f32). Placing optimization_barrier behind
    # ignore_derivatives keeps the barrier inactive for Enzyme-MLIR while preserving exact
    # BF16-rounded forward values and full-precision straight-through gradients.
    detached = Reactant.Ops.ignore_derivatives(values)
    rounded_bf16 = only(
        Reactant.Ops.optimization_barrier(Reactant.TracedRNumber{Core.BFloat16}.(detached)),
    )
    rounded_f32 = Reactant.TracedRNumber{Float32}.(rounded_bf16)
    return rounded_f32 .+ (values .- detached)
end

function Kamerton.compute_activation_store(
    ::Type{T},
    values::Reactant.TracedRArray{Float32,N},
) where {T<:Union{Float32,Core.BFloat16},N}
    T === Float32 && return values
    # Forward: optimization_barrier pins the BF16 store against XLA GPU conversion folding.
    # Enzyme-MLIR reverse: BF16(Float32(BF16(x))) rounds fan-out cotangent sums back to BF16
    # storage before widening to Float32 for the upstream layer (GRAPH-001).
    ste_f32 = _reactant_bf16_barrier_ste_f32(values)
    rounded = Reactant.TracedRNumber{Core.BFloat16}.(ste_f32)
    return Reactant.TracedRNumber{Core.BFloat16}.(Reactant.TracedRNumber{Float32}.(rounded))
end

function Kamerton.compute_param_quantize_f32(
    ::Type{T},
    values::Reactant.TracedRArray{Float32,N},
) where {T<:Union{Float32,Core.BFloat16},N}
    T === Float32 && return values
    return _reactant_bf16_barrier_ste_f32(values)
end

Kamerton.compute_param_quantize_f32(
    ::Type{Core.BFloat16},
    values::Reactant.TracedRArray{Core.BFloat16,N},
) where {N} = Reactant.TracedRNumber{Float32}.(values)

Kamerton.compute_stop_gradient(values::Reactant.TracedRArray) =
    Reactant.Ops.ignore_derivatives(values)

Kamerton.compute_cotangent_barrier(values::Reactant.TracedRArray{Core.BFloat16}) =
    only(Reactant.Ops.optimization_barrier(values))

Kamerton.compute_squeeze_col(values::Reactant.TracedRArray{T,2}) where {T} =
    Reactant.Ops.reshape(values, size(values, 1))

Kamerton._compute_all_broadcast(f, primary::Reactant.TracedRArray, args...) =
    all(f.(primary, args...))

function Kamerton.compute_linear_f32(
    ::ReactantComputeBackend,
    input::Reactant.TracedRArray{Storage,2},
    weight_f32::Reactant.TracedRArray{Float32,2},
) where {Storage<:Union{Float32,Core.BFloat16}}
    left_f32 = Storage === Float32 ? input : Reactant.TracedRNumber{Float32}.(input)
    right_f32 =
        Storage === Float32 ? weight_f32 :
        Kamerton.compute_param_quantize_f32(Storage, weight_f32)
    return Reactant.Ops.dot_general(
        left_f32,
        right_f32;
        contracting_dimensions = ([2], [2]),
        algorithm = Reactant.DotGeneralAlgorithmPreset.F32_F32_F32,
    )
end

function Kamerton.compute_linear_f32(
    ::ReactantComputeBackend,
    input::Reactant.TracedRArray{Core.BFloat16,2},
    weight_bf16::Reactant.TracedRArray{Core.BFloat16,2},
)
    return Reactant.Ops.dot_general(
        Reactant.TracedRNumber{Float32}.(input),
        Reactant.TracedRNumber{Float32}.(weight_bf16);
        contracting_dimensions = ([2], [2]),
        algorithm = Reactant.DotGeneralAlgorithmPreset.F32_F32_F32,
    )
end

const _REACTANT_CPU_BETA_PRODUCT_FTZ_DISCLOSURE = "in-graph AdamW beta products flush subnormal powers (for example after ~830 steps at beta_one=0.9) to +0.0f0 under XLA CPU FTZ; bias-correction denominator 1 - beta^t rounds to 1.0f0 in Float32 so training remains within TOL-001 while persisted beta-product bytes differ from IEEE-subnormal host arithmetic"

function Kamerton.backend_capabilities(backend::ReactantComputeBackend)
    is_cpu = backend.backend_name == "cpu"
    flush_policy =
        is_cpu ? :xla_cpu_ftz_daz_flushed_disclosed : :rocm_subnormal_probe_required
    return (;
        backend_kind = :reactant,
        reactant_backend = backend.backend_name,
        julia_threads = Threads.nthreads(:default),
        julia_threads_basis = Kamerton._julia_threads_basis(),
        blas_threads = nothing,
        matrix_mechanism = :xla_stablehlo_dot_general,
        subnormal_flush_policy = flush_policy,
        beta_product_ftz_disclosure = is_cpu ? _REACTANT_CPU_BETA_PRODUCT_FTZ_DISCLOSURE :
                                      nothing,
        subnormal_probe_operations = (:conversion, :elementwise_add_mul, :dot_general),
        blockwise_q8_supported = !is_cpu,
        blockwise_q8_refusal = is_cpu ? _REACTANT_CPU_Q8_REFUSAL : nothing,
        dtypes = (Core.BFloat16, Float32),
    )
end

function _reactant_compute_dot_general(
    left::_REACTANT_TRACED_MATRIX{Storage},
    right::_REACTANT_TRACED_MATRIX{Storage},
    lhs_contract::Int,
    rhs_contract::Int,
) where {Storage<:Union{Float32,Core.BFloat16}}
    left_f32 = Storage === Float32 ? left : Reactant.TracedRNumber{Float32}.(left)
    right_f32 = Storage === Float32 ? right : Reactant.TracedRNumber{Float32}.(right)
    return Reactant.Ops.dot_general(
        left_f32,
        right_f32;
        contracting_dimensions = ([lhs_contract], [rhs_contract]),
        algorithm = Reactant.DotGeneralAlgorithmPreset.F32_F32_F32,
    )
end

function Kamerton.backend_gemm_f32_nt(
    ::ReactantComputeBackend,
    left::_REACTANT_TRACED_MATRIX{Storage},
    right::_REACTANT_TRACED_MATRIX{Storage},
) where {Storage<:Union{Float32,Core.BFloat16}}
    return _reactant_compute_dot_general(left, right, 2, 2)
end

function Kamerton.backend_gemm_f32_nn(
    ::ReactantComputeBackend,
    left::_REACTANT_TRACED_MATRIX{Storage},
    right::_REACTANT_TRACED_MATRIX{Storage},
) where {Storage<:Union{Float32,Core.BFloat16}}
    return _reactant_compute_dot_general(left, right, 2, 1)
end

function Kamerton.backend_gemm_f32_tn(
    ::ReactantComputeBackend,
    left::_REACTANT_TRACED_MATRIX{Storage},
    right::_REACTANT_TRACED_MATRIX{Storage},
) where {Storage<:Union{Float32,Core.BFloat16}}
    return _reactant_compute_dot_general(left, right, 1, 1)
end

function Kamerton.compute_graph_backward(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    # XLA CPU runs under its declared FTZ/DAZ flush policy; ROCm enforces the live
    # conversion + elementwise + dot_general subnormal probe on every backward pass.
    return Base.ScopedValues.with(
        _REACTANT_SUBNORMAL_PROBE_REQUIRED => (backend.backend_name != "cpu"),
    ) do
        return _reactant_execute_backward(
            backend,
            params,
            input,
            target,
            loss_kind,
            rms_epsilon,
        )
    end
end

function Kamerton.compute_graph_backward_from_cache(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    cache::Kamerton.ComputeActivationCache,
    target,
    loss_kind::Val,
)
    length(params.blocks) == length(cache.blocks) || throw(
        Kamerton.EngineError(
            :stale_or_missing_cache,
            "activation cache block count disagrees with model parameters",
        ),
    )
    return Base.ScopedValues.with(
        _REACTANT_SUBNORMAL_PROBE_REQUIRED => (backend.backend_name != "cpu"),
    ) do
        return _reactant_execute_cached_backward(backend, params, cache, target, loss_kind)
    end
end
