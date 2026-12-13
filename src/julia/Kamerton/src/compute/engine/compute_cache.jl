"""
Activation-cache placement, TensorPack wire codec, and integrity/generation authentication
for GRAPH-001 `dump-activations` and `backward-from-cache`.
"""

struct ComputeAuthenticatedActivationCache{Cache<:ComputeActivationCache}
    cache::Cache
    model_configuration::ModelConfiguration
    parameter_generation_id::ParameterGenerationId
    batch_identity::String
    storage_dtype::Symbol
    include_aliases::Bool
    integrity_digest::String
end

@inline _compute_move_or_alias(move, array, prev_source, prev_dest) =
    array === prev_source ? prev_dest : move(array)

_compute_move_blocks(move, ::Tuple{}, prev_source, prev_dest) = ((), prev_source, prev_dest)

function _compute_move_blocks(move, blocks::Tuple, prev_source, prev_dest)
    block = first(blocks)
    stream = _compute_move_or_alias(move, block.residual_stream, prev_source, prev_dest)
    next_stream = move(block.next_residual_stream)
    moved_block = ComputeBlockActivationCache(
        stream,
        move(block.mean_square),
        move(block.inverse_root_mean_square),
        move(block.normalized),
        move(block.up_projection),
        move(block.gate_projection),
        move(block.gated_activation),
        next_stream,
    )
    moved_rest, last_source, last_dest = _compute_move_blocks(
        move,
        Base.tail(blocks),
        block.next_residual_stream,
        next_stream,
    )
    return (moved_block, moved_rest...), last_source, last_dest
end

function _compute_move_activation_cache(move, cache::ComputeActivationCache)
    moved_input = move(cache.input)
    moved_input_projection = move(cache.input_projection)
    moved_blocks, last_source, last_dest = _compute_move_blocks(
        move,
        cache.blocks,
        cache.input_projection,
        moved_input_projection,
    )
    final_norm = cache.final_normalization
    moved_final_norm = ComputeFinalNormCache(
        _compute_move_or_alias(move, final_norm.residual_stream, last_source, last_dest),
        move(final_norm.mean_square),
        move(final_norm.inverse_root_mean_square),
        move(final_norm.normalized),
    )
    return ComputeActivationCache(
        moved_input,
        moved_input_projection,
        moved_blocks,
        moved_final_norm,
        move(cache.output),
    )
end

compute_place_activation_cache(
    backend::AbstractComputeBackend,
    cache::ComputeActivationCache,
) = _compute_move_activation_cache(array -> backend_array(backend, array), cache)

compute_activation_cache_to_host(
    backend::AbstractComputeBackend,
    cache::ComputeActivationCache,
) = _compute_move_activation_cache(array -> backend_to_host(backend, array), cache)

@inline _require_cache_match(ok::Bool, msg::String) =
    ok ? nothing : throw(EngineError(:stale_or_missing_cache, msg))

_compute_raw_bits(v::AbstractArray{Float32}) = reinterpret(UInt32, v)
_compute_raw_bits(v::AbstractArray{Core.BFloat16}) = reinterpret(UInt16, v)
_compute_arrays_bit_equal(
    a::AbstractArray{T},
    b::AbstractArray{T},
) where {T<:_COMPUTE_SCALAR} =
    size(a) == size(b) && _compute_raw_bits(a) == _compute_raw_bits(b)

function _require_alias_params(p::Union{Nothing,ComputeModelParameters}, n::Int)
    p === nothing && throw(
        EngineError(
            :invalid_cache_encoding,
            "host activation cache serialization requires matching model parameters",
        ),
    )
    _require_cache_match(
        length(p.blocks) == n,
        "activation cache block count disagrees with model parameters",
    )
    return p
end

function _require_residual_aliases(c::ComputeActivationCache)
    msg = "activation cache requires residual_stream fields to alias their canonical source"
    prev = c.input_projection
    for blk in c.blocks
        _require_cache_match(blk.residual_stream === prev, msg)
        prev = blk.next_residual_stream
    end
    _require_cache_match(c.final_normalization.residual_stream === prev, msg)
    return nothing
end

_compute_norm_cache_finite(n) = compute_all_finite(
    n.residual_stream,
    n.mean_square,
    n.inverse_root_mean_square,
    n.normalized,
)

function _compute_activation_cache_all_finite(c::ComputeActivationCache)
    ok =
        compute_all_finite(c.input, c.input_projection, c.output) &&
        _compute_norm_cache_finite(c.final_normalization)
    return ok && all(
        b ->
            _compute_norm_cache_finite(b) && compute_all_finite(
                b.up_projection,
                b.gate_projection,
                b.gated_activation,
                b.next_residual_stream,
            ),
        c.blocks,
    )
end

function _compute_cache_payload_bytes(v::Vector{Float32})
    b = sizehint!(UInt8[], 4 * length(v))
    foreach(x -> _append_u32!(b, reinterpret(UInt32, x)), v)
    return b
end

function _compute_cache_payload_bytes(v::Vector{Core.BFloat16})
    b = sizehint!(UInt8[], 2 * length(v))
    foreach(x -> _append_u16!(b, reinterpret(UInt16, x)), v)
    return b
end

function _compute_cache_encode(name::String, v::AbstractArray{T}) where {T<:_COMPUTE_SCALAR}
    flat = v isa AbstractMatrix ? row_major_from_matrix(v) : Vector{T}(v)
    return TensorRecord(;
        name,
        dtype = T === Float32 ? FP32 : BF16,
        shape = map(UInt64, size(v)),
        payload = _compute_cache_payload_bytes(flat),
    )
end

@inline _throw_nonfinite_cache(msg::String) =
    throw(DataTypeError(:nonfinite_activation_cache, msg))

function _compute_require_finite_cache_vector(v::Vector{T}, name::String) where {T}
    compute_all_finite(v) ||
        _throw_nonfinite_cache("activation cache contains a nonfinite value in $name")
    return v
end

_compute_cache_decode_vector(r::TensorRecord, ::Type{Float32}) =
    _compute_require_finite_cache_vector(_float32_values(r.payload_storage), r.name)

function _compute_cache_decode_vector(r::TensorRecord, ::Type{Core.BFloat16})
    b = _payload_bytes(r)
    vals = [reinterpret(Core.BFloat16, _read_u16(b, 2 * i - 1)) for i = 1:(length(b)÷2)]
    return _compute_require_finite_cache_vector(vals, r.name)
end

_dec_v(
    d::Dict{String,TensorRecord},
    k::String,
    ::Type{T} = Float32,
) where {T<:_COMPUTE_SCALAR} = _compute_cache_decode_vector(d[k], T)

function _dec_m(
    d::Dict{String,TensorRecord},
    k::String,
    ::Type{T},
) where {T<:_COMPUTE_SCALAR}
    r = d[k]
    return matrix_from_row_major(
        _compute_cache_decode_vector(r, T),
        Int(r.shape[1]),
        Int(r.shape[2]),
    )
end

function _push_norm_cache_records!(
    records::Vector{TensorRecord},
    prefix::String,
    norm,
    scale_f32,
    ::Type{T},
) where {T<:_COMPUTE_SCALAR}
    enc(suffix, arr) = push!(records, _compute_cache_encode(prefix * suffix, arr))
    if scale_f32 !== nothing
        enc("residual_stream", norm.residual_stream)
        enc("normalization_scale", compute_cast(T, scale_f32))
    end
    enc("mean_square", norm.mean_square)
    enc("inverse_root_mean_square", norm.inverse_root_mean_square)
    enc("normalized", norm.normalized)
    return nothing
end

"""Encode a host `ComputeActivationCache` into canonical GRAPH-001 `TensorRecord`s."""
function compute_activation_cache_records(
    cache::ComputeActivationCache;
    params::Union{Nothing,ComputeModelParameters} = nothing,
    include_aliases::Bool = false,
)
    T = compute_scalar_type(cache.input)
    _require_residual_aliases(cache)
    alias_params =
        include_aliases ? _require_alias_params(params, length(cache.blocks)) : nothing
    records = TensorRecord[
        _compute_cache_encode("input", cache.input),
        _compute_cache_encode("input_projection", cache.input_projection),
    ]
    for (idx, blk) in enumerate(cache.blocks)
        prefix = _block_prefix(idx - 1)
        scale =
            alias_params === nothing ? nothing :
            alias_params.blocks[idx].normalization_scale
        _push_norm_cache_records!(records, prefix, blk, scale, T)
        for (suffix, arr) in (
            ("up_projection", blk.up_projection),
            ("gate_projection", blk.gate_projection),
            ("gated_activation", blk.gated_activation),
            ("next_residual_stream", blk.next_residual_stream),
        )
            push!(records, _compute_cache_encode(prefix * suffix, arr))
        end
    end
    fn_scale = alias_params === nothing ? nothing : alias_params.final_scale
    _push_norm_cache_records!(
        records,
        "final_normalization.",
        cache.final_normalization,
        fn_scale,
        T,
    )
    push!(records, _compute_cache_encode("output", cache.output))
    return Tuple(records)
end

"""Canonical SHA-256 digest of a serialized GRAPH-001 activation cache TensorPack."""
compute_activation_cache_digest(records::Tuple{Vararg{TensorRecord}}) =
    bytes2hex(sha256(write_tensor_pack(records)))

@inline _require_activation_cache_finite(cache::ComputeActivationCache) =
    _compute_activation_cache_all_finite(cache) ? cache :
    _throw_nonfinite_cache("activation cache contains a nonfinite value")

function compute_authenticate_activation_cache(
    cache::ComputeActivationCache,
    model::ModelConfiguration,
    gen::ParameterGenerationId,
    batch::AbstractString;
    params::Union{Nothing,ComputeModelParameters} = nothing,
    include_aliases::Bool = false,
)
    checked_batch = _require_batch_identity(batch)
    _require_activation_cache_finite(cache)
    records = compute_activation_cache_records(cache; params, include_aliases)
    dtype = compute_scalar_type(cache.input) === Float32 ? :fp32 : :bf16
    return ComputeAuthenticatedActivationCache(
        cache,
        model,
        gen,
        checked_batch,
        dtype,
        include_aliases,
        compute_activation_cache_digest(records),
    )
end

function compute_validate_activation_cache(
    auth::ComputeAuthenticatedActivationCache,
    model::ModelConfiguration,
    gen::ParameterGenerationId,
    batch::AbstractString,
    dtype::Symbol;
    params::Union{Nothing,ComputeModelParameters} = nothing,
    include_aliases::Bool = auth.include_aliases,
)
    for (ok, msg) in (
        (auth.model_configuration == model, "model configuration does not match consumer"),
        (
            auth.parameter_generation_id.value == gen.value,
            "parameter generation does not match current parameters",
        ),
        (auth.batch_identity == String(batch), "batch identity does not match consumer"),
        (auth.storage_dtype === dtype, "storage dtype does not match consumer"),
        (
            auth.include_aliases === include_aliases,
            "alias mode does not match authenticated envelope",
        ),
    )
        _require_cache_match(ok, "activation cache " * msg)
    end
    _require_activation_cache_finite(auth.cache)
    observed = compute_activation_cache_digest(
        compute_activation_cache_records(auth.cache; params, include_aliases),
    )
    _require_cache_match(
        observed == auth.integrity_digest,
        "activation cache retained values do not match their authenticated integrity digest",
    )
    return auth.cache
end

@inline _throw_inv(msg::String) = throw(RunnerError(:invalid_cache_encoding, msg))

function _require_cache_inventory_matches_plan(
    plan,
    by_name::Dict{String,TensorRecord},
    n::Int,
)
    length(by_name) == n && Set(keys(by_name)) == Set(first(r) for r in plan) ||
        _throw_inv("activation cache inventory is incomplete or contains extra records")
    for (name, dt, sh) in plan
        row = by_name[name]
        row.dtype === dt && row.shape == sh ||
            _throw_inv("activation cache dtype or shape differs for $name")
    end
    return nothing
end

function _push_norm_plan_rows!(rows, p, dt, b, w, aliases::Bool)
    aliases && push!(
        rows,
        (p * "residual_stream", dt, (b, w)),
        (p * "normalization_scale", dt, (w,)),
    )
    push!(
        rows,
        (p * "mean_square", FP32, (b,)),
        (p * "inverse_root_mean_square", FP32, (b,)),
        (p * "normalized", dt, (b, w)),
    )
    return nothing
end

@inline _compute_cache_tensor_dtype(dtype::Symbol) =
    dtype === :bf16 ? BF16 :
    dtype === :fp32 ? FP32 :
    throw(
        DataTypeError(
            :unsupported_storage_dtype,
            "unsupported activation cache storage dtype: $(dtype)",
        ),
    )

"""Expected GRAPH-001 activation-cache `(name, dtype, shape)` inventory."""
function compute_activation_cache_plan(
    cfg::ConfigurationRecord;
    include_aliases::Bool = false,
)
    m, b = cfg.model_configuration, cfg.workload_configuration.batch_size
    dt = _compute_cache_tensor_dtype(cfg.execution_configuration.storage_dtype)
    w, inter = m.model_width, m.intermediate_width
    rows = Tuple{String,TensorDType,Tuple}[
        ("input", dt, (b, m.input_width)),
        ("input_projection", dt, (b, w)),
    ]
    for blk = 0:(Int(m.block_count)-1)
        p = _block_prefix(blk)
        _push_norm_plan_rows!(rows, p, dt, b, w, include_aliases)
        push!(
            rows,
            (p * "up_projection", dt, (b, inter)),
            (p * "gate_projection", dt, (b, inter)),
            (p * "gated_activation", dt, (b, inter)),
            (p * "next_residual_stream", dt, (b, w)),
        )
    end
    _push_norm_plan_rows!(rows, "final_normalization.", dt, b, w, include_aliases)
    push!(rows, ("output", dt, (b, m.output_width)))
    return Tuple(rows)
end

function _verify_norm_aliases(
    d::Dict{String,TensorRecord},
    p::String,
    canon::Matrix{T},
    scale_f32,
    ::Type{T},
) where {T<:_COMPUTE_SCALAR}
    _require_cache_match(
        _compute_arrays_bit_equal(_dec_m(d, p * "residual_stream", T), canon),
        "activation cache residual_stream alias disagrees with canonical source in $(p)residual_stream",
    )
    _require_cache_match(
        _compute_arrays_bit_equal(
            _dec_v(d, p * "normalization_scale", T),
            compute_cast(T, Vector{Float32}(scale_f32)),
        ),
        "activation cache normalization_scale alias disagrees with model parameters in $(p)normalization_scale",
    )
    return nothing
end

"""Restore and validate a host `ComputeActivationCache` from GRAPH-001 `TensorRecord`s."""
function compute_restore_activation_cache(
    cfg::ConfigurationRecord,
    records;
    expected_digest::Union{Nothing,String} = nothing,
    params::Union{Nothing,ComputeModelParameters} = nothing,
    include_aliases::Bool = false,
)
    recs = Tuple(records)
    if expected_digest !== nothing
        _require_cache_match(
            compute_activation_cache_digest(recs) == expected_digest,
            "activation cache integrity digest does not match retained records",
        )
    end
    n = Int(cfg.model_configuration.block_count)
    alias_params = include_aliases ? _require_alias_params(params, n) : nothing
    dt = _compute_cache_tensor_dtype(cfg.execution_configuration.storage_dtype)
    plan = compute_activation_cache_plan(cfg; include_aliases)
    by_name = Dict(row.name => row for row in recs)
    _require_cache_inventory_matches_plan(plan, by_name, length(recs))
    return dt === BF16 ? _build_cache(by_name, n, Core.BFloat16, alias_params) :
           _build_cache(by_name, n, Float32, alias_params)
end

function _build_cache(
    d::Dict{String,TensorRecord},
    n::Int,
    ::Type{T},
    alias_params::Union{Nothing,ComputeModelParameters},
) where {T<:_COMPUTE_SCALAR}
    in_m, proj_m = _dec_m(d, "input", T), _dec_m(d, "input_projection", T)
    blocks = Vector{ComputeBlockActivationCache{Matrix{T},Vector{Float32}}}(undef, n)
    prev = proj_m
    for idx = 1:n
        p = _block_prefix(idx - 1)
        if alias_params !== nothing
            _verify_norm_aliases(
                d,
                p,
                prev,
                alias_params.blocks[idx].normalization_scale,
                T,
            )
        end
        next_s = _dec_m(d, p * "next_residual_stream", T)
        blocks[idx] = ComputeBlockActivationCache{Matrix{T},Vector{Float32}}(
            prev,
            _dec_v(d, p * "mean_square"),
            _dec_v(d, p * "inverse_root_mean_square"),
            _dec_m(d, p * "normalized", T),
            _dec_m(d, p * "up_projection", T),
            _dec_m(d, p * "gate_projection", T),
            _dec_m(d, p * "gated_activation", T),
            next_s,
        )
        prev = next_s
    end
    if alias_params !== nothing
        _verify_norm_aliases(d, "final_normalization.", prev, alias_params.final_scale, T)
    end
    fn = ComputeFinalNormCache{Matrix{T},Vector{Float32}}(
        prev,
        _dec_v(d, "final_normalization.mean_square"),
        _dec_v(d, "final_normalization.inverse_root_mean_square"),
        _dec_m(d, "final_normalization.normalized", T),
    )
    blks = Tuple(blocks)
    return ComputeActivationCache{Matrix{T},Vector{Float32},typeof(blks)}(
        in_m,
        proj_m,
        blks,
        fn,
        _dec_m(d, "output", T),
    )
end
