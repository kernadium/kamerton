"""
Shared Reactant runtime primitives, traced-array type aliases, and XLA compile options.

Owned under `ext/runtime/` so the generic compute backend, shipping runners, and
capability checks share one definition with no dependency onto `ext/{checked,graph,optimizer,training}/`.
"""

const _REACTANT_COMPUTE_STORAGE = Union{Float32,Core.BFloat16}
const _REACTANT_TRACED_ARRAY{Storage,Rank} =
    AbstractArray{Reactant.TracedRNumber{Storage},Rank}
const _REACTANT_TRACED_MATRIX{Storage} = _REACTANT_TRACED_ARRAY{Storage,2}
const _REACTANT_XLA_GEMM_REWRITE_SIZE_THRESHOLD = 100
const _REACTANT_COMPLETION_SYNC =
    Base.ScopedValues.ScopedValue{Function}(Reactant.synchronize)
# Immutable task-scoped compile admission, not an input-dependent numerical route.
# Default calls retain the subnormal probe; the admitted CPU route runs under disclosed XLA FTZ/DAZ.
const _REACTANT_SUBNORMAL_PROBE_REQUIRED = Base.ScopedValues.ScopedValue(true)
const _REACTANT_OPTIMIZER_PRIVATE_LAYOUT_VERSION = v"0.2.312"

@inline _reactant_sync_completion(value) = _REACTANT_COMPLETION_SYNC[](value)

_reactant_wide_values(::Type{Float32}, values) = Float64.(values)
_reactant_wide_values(::Type{Core.BFloat16}, values) = Float64.(values)
_reactant_store_values(::Type{Float32}, values) = Float32.(values)
_reactant_store_values(::Type{Core.BFloat16}, values) = Core.BFloat16.(values)
_reactant_zero(::Type{Float32}) = 0.0f0
_reactant_zero(::Type{Core.BFloat16}) = reinterpret(Core.BFloat16, UInt16(0))

function _reactant_subnormal_route_status(::Type{Storage}, values) where {Storage}
    _REACTANT_SUBNORMAL_PROBE_REQUIRED[] || return Reactant.Ops.constant(true)
    isempty(values) && return Reactant.Ops.constant(true)
    sample = reshape(values, (length(values),))[1:1]
    wide_sample = _reactant_wide_values(Storage, sample)
    # Derived: 2^-126 is the minimum normal for both stores; halving tests a subnormal.
    normal_witness = wide_sample .- wide_sample .+ 1.1754943508222875e-38
    stored_witness = _reactant_store_values(Storage, normal_witness .* 0.5)
    return all(stored_witness .!= _reactant_zero(Storage))
end

function _require_finite_status(status)
    Bool(status) ||
        throw(Kamerton.DataTypeError("numeric input contains a non-finite value"))
    return nothing
end

"""Read the private `data`, nested `buffer`, and `donated` layout fields verified for Reactant 0.2.312."""
function _reactant_optimizer_private_layout(allocation::Reactant.ConcreteRArray)
    Base.pkgversion(Reactant) == _REACTANT_OPTIMIZER_PRIVATE_LAYOUT_VERSION || throw(
        Kamerton.CapabilityRefused("reactant_device_optimizer_private_layout_unverified"),
    )
    asynchronous_buffers = getfield(allocation, :data)
    return (
        donated = getfield(allocation, :donated),
        buffer_references = map(asynchronous_buffers) do asynchronous_buffer
            (
                asynchronous_buffer = asynchronous_buffer,
                inner_buffer = getfield(asynchronous_buffer, :buffer),
            )
        end,
    )
end

function _require_reactant_optimizer_backend(
    expected_backend_id::String;
    select_client = Reactant.XLA.default_backend,
)
    expected_backend_id in ("cpu", "rocm") ||
        throw(Kamerton.CapabilityRefused("reactant_device_optimizer_backend_unsupported"))
    expected_backend_id == "rocm" && _require_reactant_gpu_allocator_configuration(
        ENV,
        Reactant.XLA.XLA_REACTANT_GPU_PREALLOCATE[],
        Reactant.XLA.XLA_REACTANT_GPU_MEM_FRACTION[],
    )
    backend_client = select_client()
    observed_backend_id = String(Reactant.XLA.platform_name(backend_client))
    observed_backend_id == expected_backend_id ||
        throw(Kamerton.CapabilityRefused("reactant_backend_substituted"))
    return backend_client
end

function _reactant_graph_native_dimensions(dimensions::Tuple{Vararg{UInt64}})
    return ntuple(length(dimensions)) do axis
        dimensions[axis] <= UInt64(typemax(Int)) || throw(
            Kamerton.OperatorError(
                :extent_overflow,
                "Reactant graph dimension exceeds this Julia process",
            ),
        )
        Int(dimensions[axis])
    end
end

_reactant_graph_device_storage(values::Reactant.ConcreteRArray) = values
_reactant_graph_device_storage(values::Base.ReshapedArray) =
    _reactant_graph_device_storage(parent(values))

function _reactant_graph_device_storage(::AbstractArray)
    throw(
        Kamerton.EngineError(
            :gradient_inventory_mismatch,
            "Reactant graph output does not have device-owned backing storage",
        ),
    )
end

_reactant_bfloat16_graph_execution_fields_match(execution, fields_match) =
    fields_match(execution)

function _reactant_dot_compile_options()
    # Keep the GEMM rewrite threshold aligned with XLA's classical dot emitter boundary.
    return Reactant.CompileOptions(;
        sync = true,
        donated_args = :none,
        xla_debug_options = merge(
            _reactant_autotune_debug_options(),
            (;
                xla_gpu_gemm_rewrite_size_threshold = _REACTANT_XLA_GEMM_REWRITE_SIZE_THRESHOLD,
            ),
        ),
    )
end
