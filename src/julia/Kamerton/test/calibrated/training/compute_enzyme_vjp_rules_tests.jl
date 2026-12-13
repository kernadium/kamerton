# Direct parity and generic AbstractArray (SubArray view) verification for hand-written
# SwiGLU and RMSNorm Enzyme reverse rules against Enzyme's own unruled forward derivative.

function _unruled_swiglu_vjp_scalar(
    up::AbstractMatrix,
    gate::AbstractMatrix,
    cot::AbstractMatrix,
)
    return sum(
        Kamerton._compute_swiglu_f32(up, gate) .* Kamerton.compute_cast(Float32, cot),
    )
end

function _unruled_rms_norm_vjp_scalar(
    x::AbstractMatrix,
    scale_f32::AbstractVector,
    inv_rms::AbstractVector,
    cot::AbstractMatrix,
)
    T = Kamerton.compute_scalar_type(x)
    xf = Kamerton.compute_cast(Float32, x)
    r = reshape(inv_rms, :, 1)
    q = sum(abs2, xf; dims = 2) ./ Float32(size(xf, 2))
    r_surr = r .- (0.5f0 .* (r .* r .* r)) .* (q .- Kamerton.compute_stop_gradient(q))
    sq = reshape(Kamerton.compute_param_quantize_f32(T, scale_f32), 1, :)
    return sum(((xf .* r_surr) .* sq) .* Kamerton.compute_cast(Float32, cot))
end

function _raw_words(arr::AbstractArray{Core.BFloat16})
    return reinterpret(UInt16, collect(arr))
end

function _raw_words(arr::AbstractArray{Float32})
    return reinterpret(UInt32, collect(arr))
end

function _max_f32_ulp(a::AbstractArray{Float32}, b::AbstractArray{Float32})
    best = UInt32(0)
    for (x, y) in zip(a, b)
        @assert isfinite(x) && isfinite(y)
        if x == 0.0f0 && y == 0.0f0
            continue
        end
        ux = reinterpret(UInt32, x)
        uy = reinterpret(UInt32, y)
        ox =
            (ux & 0x80000000) != 0 ? Int64(0x80000000) - Int64(ux & 0x7fffffff) :
            Int64(ux) + Int64(0x80000000)
        oy =
            (uy & 0x80000000) != 0 ? Int64(0x80000000) - Int64(uy & 0x7fffffff) :
            Int64(uy) + Int64(0x80000000)
        best = max(best, UInt32(abs(ox - oy)))
    end
    return best
end

function _swiglu_edge_fixture(::Type{T}) where {T}
    subn = floatmin(Float32) / 16.0f0
    up_f32 = Float32[
        0.5f0 -0.25f0 0.0f0 -0.0f0 subn 3.25f0
        -1.5f0 2.0f0 10.0f0 -10.0f0 -subn 0.125f0
        0.75f0 -0.75f0 1.25f0 -1.25f0 0.0625f0 -0.0625f0
    ]
    gate_f32 = Float32[
        0.0f0 -0.0f0 80.0f0 -80.0f0 subn -subn
        1.5f0 -1.5f0 0.25f0 -0.25f0 6.0f0 -6.0f0
        -0.5f0 0.5f0 2.25f0 -2.25f0 0.125f0 -0.125f0
    ]
    cot_f32 = Float32[
        1.0f0 -1.0f0 0.5f0 -0.5f0 0.25f0 -0.25f0
        -0.75f0 0.75f0 0.125f0 -0.125f0 1.5f0 -1.5f0
        0.375f0 -0.375f0 0.0f0 -0.0f0 2.0f0 -2.0f0
    ]
    return (
        Kamerton.compute_cast(T, up_f32),
        Kamerton.compute_cast(T, gate_f32),
        Kamerton.compute_cast(T, cot_f32),
    )
end

function _rms_norm_edge_fixture(::Type{T}) where {T}
    x_f32 = Float32[
        0.5f0 -0.25f0 0.75f0 -0.5f0 0.0f0 -0.0f0
        -1.25f0 0.5f0 -0.75f0 1.5f0 0.125f0 -0.125f0
        0.25f0 0.25f0 -0.25f0 -0.25f0 0.5f0 -0.5f0
        -0.5f0 1.0f0 -1.0f0 0.5f0 0.75f0 -0.75f0
    ]
    scale_f32 = Float32[1.0f0, 0.75f0, 1.25f0, 0.5f0, 1.5f0, 0.875f0]
    cot_f32 = Float32[
        0.5f0 -0.5f0 0.25f0 -0.25f0 0.125f0 -0.125f0
        -0.25f0 0.75f0 -0.5f0 0.5f0 -0.75f0 0.25f0
        1.0f0 -1.0f0 0.0f0 -0.0f0 0.5f0 -0.5f0
        -0.375f0 0.375f0 0.625f0 -0.625f0 0.25f0 -0.25f0
    ]
    x = Kamerton.compute_cast(T, x_f32)
    stats = Kamerton.compute_rms_norm_with_stats(x, scale_f32, 1.0f-5)
    return x, scale_f32, stats.inverse_root_mean_square, Kamerton.compute_cast(T, cot_f32)
end

@testset "Should match Enzyme's own unruled forward derivative bit-for-bit across normal, subnormal, extreme, signed-zero, and scaled dret inputs when SwiGLU VJP rule executes [$Storage]" for Storage in
                                                                                                                                                                                                (
    Float32,
    Core.BFloat16,
)
    # Given: SwiGLU inputs covering normal, extreme, subnormal, and signed-zero values plus a non-zero initial tangent.
    up, gate, cot = _swiglu_edge_fixture(Storage)
    seed_du = Kamerton.compute_cast(Storage, fill(0.125f0, size(up)))
    seed_dg = Kamerton.compute_cast(Storage, fill(-0.25f0, size(gate)))

    # When: both the hand-written rule and Enzyme's own reverse derivative of the exact same unruled forward code run.
    du_rule, dg_rule = copy(seed_du), copy(seed_dg)
    du_ref, dg_ref = copy(seed_du), copy(seed_dg)
    _, primal_rule = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        Kamerton._compute_swiglu_vjp_scalar,
        Active,
        Duplicated(up, du_rule),
        Duplicated(gate, dg_rule),
        Const(cot),
    )
    _, primal_ref = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        _unruled_swiglu_vjp_scalar,
        Active,
        Duplicated(up, du_ref),
        Duplicated(gate, dg_ref),
        Const(cot),
    )
    du_scaled_rule, dg_scaled_rule =
        Kamerton.compute_zeros_like(up), Kamerton.compute_zeros_like(gate)
    du_scaled_ref, dg_scaled_ref =
        Kamerton.compute_zeros_like(up), Kamerton.compute_zeros_like(gate)
    Enzyme.autodiff(
        Enzyme.Reverse,
        (u, g, c) -> 2.5f0 * Kamerton._compute_swiglu_vjp_scalar(u, g, c),
        Active,
        Duplicated(up, du_scaled_rule),
        Duplicated(gate, dg_scaled_rule),
        Const(cot),
    )
    Enzyme.autodiff(
        Enzyme.Reverse,
        (u, g, c) -> 2.5f0 * _unruled_swiglu_vjp_scalar(u, g, c),
        Active,
        Duplicated(up, du_scaled_ref),
        Duplicated(gate, dg_scaled_ref),
        Const(cot),
    )
    du_only_rule, du_only_ref =
        Kamerton.compute_zeros_like(up), Kamerton.compute_zeros_like(up)
    dg_only_rule, dg_only_ref =
        Kamerton.compute_zeros_like(gate), Kamerton.compute_zeros_like(gate)
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_swiglu_vjp_scalar,
        Active,
        Duplicated(up, du_only_rule),
        Const(gate),
        Const(cot),
    )
    Enzyme.autodiff(
        Enzyme.Reverse,
        _unruled_swiglu_vjp_scalar,
        Active,
        Duplicated(up, du_only_ref),
        Const(gate),
        Const(cot),
    )
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_swiglu_vjp_scalar,
        Active,
        Const(up),
        Duplicated(gate, dg_only_rule),
        Const(cot),
    )
    Enzyme.autodiff(
        Enzyme.Reverse,
        _unruled_swiglu_vjp_scalar,
        Active,
        Const(up),
        Duplicated(gate, dg_only_ref),
        Const(cot),
    )

    # Then: primal words and every gradient word match Enzyme's own unruled derivative bit-for-bit.
    @test reinterpret(UInt32, primal_rule) == reinterpret(UInt32, primal_ref)
    @test _raw_words(du_rule) == _raw_words(du_ref)
    @test _raw_words(dg_rule) == _raw_words(dg_ref)
    @test _raw_words(du_scaled_rule) == _raw_words(du_scaled_ref)
    @test _raw_words(dg_scaled_rule) == _raw_words(dg_scaled_ref)
    @test _raw_words(du_only_rule) == _raw_words(du_only_ref)
    @test _raw_words(dg_only_rule) == _raw_words(dg_only_ref)
end

@testset "Should match Enzyme's own unruled forward derivative when RMSNorm VJP rule executes across full, partial, and scaled dret calls [$Storage]" for Storage in
                                                                                                                                                          (
    Float32,
    Core.BFloat16,
)
    # Given: RMSNorm inputs with normal and signed-zero entries plus non-zero initial tangents.
    x, scale, inv_rms, cot = _rms_norm_edge_fixture(Storage)
    seed_dx = Kamerton.compute_cast(Storage, fill(0.0625f0, size(x)))
    seed_ds = fill(-0.125f0, size(scale))

    # When: both the hand-written rule and Enzyme's own unruled forward derivative run on identical inputs.
    dx_rule, ds_rule = copy(seed_dx), copy(seed_ds)
    dx_ref, ds_ref = copy(seed_dx), copy(seed_ds)
    _, primal_rule = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        Kamerton._compute_rms_norm_vjp_scalar,
        Active,
        Duplicated(x, dx_rule),
        Duplicated(scale, ds_rule),
        Const(inv_rms),
        Const(cot),
    )
    _, primal_ref = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        _unruled_rms_norm_vjp_scalar,
        Active,
        Duplicated(x, dx_ref),
        Duplicated(scale, ds_ref),
        Const(inv_rms),
        Const(cot),
    )
    dx_scaled_rule, ds_scaled_rule = Kamerton.compute_zeros_like(x), zero(scale)
    dx_scaled_ref, ds_scaled_ref = Kamerton.compute_zeros_like(x), zero(scale)
    Enzyme.autodiff(
        Enzyme.Reverse,
        (a, s, r, c) -> 1.75f0 * Kamerton._compute_rms_norm_vjp_scalar(a, s, r, c),
        Active,
        Duplicated(x, dx_scaled_rule),
        Duplicated(scale, ds_scaled_rule),
        Const(inv_rms),
        Const(cot),
    )
    Enzyme.autodiff(
        Enzyme.Reverse,
        (a, s, r, c) -> 1.75f0 * _unruled_rms_norm_vjp_scalar(a, s, r, c),
        Active,
        Duplicated(x, dx_scaled_ref),
        Duplicated(scale, ds_scaled_ref),
        Const(inv_rms),
        Const(cot),
    )
    dx_only_rule, dx_only_ref =
        Kamerton.compute_zeros_like(x), Kamerton.compute_zeros_like(x)
    ds_only_rule, ds_only_ref = zero(scale), zero(scale)
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_rms_norm_vjp_scalar,
        Active,
        Duplicated(x, dx_only_rule),
        Const(scale),
        Const(inv_rms),
        Const(cot),
    )
    Enzyme.autodiff(
        Enzyme.Reverse,
        _unruled_rms_norm_vjp_scalar,
        Active,
        Duplicated(x, dx_only_ref),
        Const(scale),
        Const(inv_rms),
        Const(cot),
    )
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_rms_norm_vjp_scalar,
        Active,
        Const(x),
        Duplicated(scale, ds_only_rule),
        Const(inv_rms),
        Const(cot),
    )
    Enzyme.autodiff(
        Enzyme.Reverse,
        _unruled_rms_norm_vjp_scalar,
        Active,
        Const(x),
        Duplicated(scale, ds_only_ref),
        Const(inv_rms),
        Const(cot),
    )

    # Then: primal words match exactly and gradients match within <= 2 Float32 ULP (summation order only; BF16 raw words match).
    @test reinterpret(UInt32, primal_rule) == reinterpret(UInt32, primal_ref)
    if Storage === Core.BFloat16
        @test _raw_words(dx_rule) == _raw_words(dx_ref)
        @test _raw_words(dx_scaled_rule) == _raw_words(dx_scaled_ref)
        @test _raw_words(dx_only_rule) == _raw_words(dx_only_ref)
    else
        # Tolerance: forward vs reverse broadcast reduction order over 6 columns permits <= 2 binary32 ULPs.
        @test _max_f32_ulp(dx_rule, dx_ref) <= UInt32(2)
        @test _max_f32_ulp(dx_scaled_rule, dx_scaled_ref) <= UInt32(2)
        @test _max_f32_ulp(dx_only_rule, dx_only_ref) <= UInt32(2)
    end
    # Tolerance: column reduction order over 4 rows permits <= 2 binary32 ULPs on scale gradient.
    @test _max_f32_ulp(ds_rule, ds_ref) <= UInt32(2)
    @test _max_f32_ulp(ds_scaled_rule, ds_scaled_ref) <= UInt32(2)
    @test _max_f32_ulp(ds_only_rule, ds_only_ref) <= UInt32(2)
end

@testset "Should execute generically on non-contiguous strided SubArray views without mutating unviewed elements when SwiGLU and RMSNorm VJP rules run [$Storage]" for Storage in
                                                                                                                                                                       (
    Float32,
    Core.BFloat16,
)
    # Given: strided non-contiguous SubArray (@view) slices embedded inside sentinel-filled parent arrays.
    up_d, gate_d, cot_d = _swiglu_edge_fixture(Storage)
    up_parent =
        Kamerton.compute_cast(Storage, fill(7.0f0, 2 * size(up_d, 1), 2 * size(up_d, 2)))
    gate_parent = Kamerton.compute_cast(Storage, fill(-7.0f0, size(up_parent)))
    cot_parent = Kamerton.compute_cast(Storage, fill(3.0f0, size(up_parent)))
    up_v = @view up_parent[1:2:end, 1:2:end]
    gate_v = @view gate_parent[1:2:end, 1:2:end]
    cot_v = @view cot_parent[1:2:end, 1:2:end]
    up_v .= up_d
    gate_v .= gate_d
    cot_v .= cot_d
    sentinel = Kamerton.compute_cast_scalar(Storage, -9.0f0)
    du_parent = fill(sentinel, size(up_parent))
    dg_parent = fill(sentinel, size(up_parent))
    du_v = @view du_parent[1:2:end, 1:2:end]
    dg_v = @view dg_parent[1:2:end, 1:2:end]
    fill!(du_v, Kamerton._compute_zero_scalar(Storage))
    fill!(dg_v, Kamerton._compute_zero_scalar(Storage))

    # When: SwiGLU and RMSNorm VJP rules execute directly on non-Array SubArray views.
    @test up_v isa SubArray
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_swiglu_vjp_scalar,
        Active,
        Duplicated(up_v, du_v),
        Duplicated(gate_v, dg_v),
        Const(cot_v),
    )
    du_dense, dg_dense =
        Kamerton.compute_zeros_like(up_d), Kamerton.compute_zeros_like(gate_d)
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_swiglu_vjp_scalar,
        Active,
        Duplicated(up_d, du_dense),
        Duplicated(gate_d, dg_dense),
        Const(cot_d),
    )

    x_d, s_d, r_d, rc_d = _rms_norm_edge_fixture(Storage)
    x_parent =
        Kamerton.compute_cast(Storage, fill(5.0f0, 2 * size(x_d, 1), 2 * size(x_d, 2)))
    rc_parent = Kamerton.compute_cast(Storage, fill(-5.0f0, size(x_parent)))
    s_parent = fill(4.0f0, 2 * length(s_d))
    r_parent = fill(2.0f0, 2 * length(r_d))
    x_v = @view x_parent[1:2:end, 1:2:end]
    rc_v = @view rc_parent[1:2:end, 1:2:end]
    s_v = @view s_parent[1:2:end]
    r_v = @view r_parent[1:2:end]
    x_v .= x_d
    rc_v .= rc_d
    s_v .= s_d
    r_v .= r_d
    dx_parent = fill(sentinel, size(x_parent))
    ds_parent = fill(-11.0f0, size(s_parent))
    dx_v = @view dx_parent[1:2:end, 1:2:end]
    ds_v = @view ds_parent[1:2:end]
    fill!(dx_v, Kamerton._compute_zero_scalar(Storage))
    fill!(ds_v, 0.0f0)
    @test x_v isa SubArray && s_v isa SubArray && r_v isa SubArray
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_rms_norm_vjp_scalar,
        Active,
        Duplicated(x_v, dx_v),
        Duplicated(s_v, ds_v),
        Const(r_v),
        Const(rc_v),
    )
    dx_dense, ds_dense = Kamerton.compute_zeros_like(x_d), zero(s_d)
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_rms_norm_vjp_scalar,
        Active,
        Duplicated(x_d, dx_dense),
        Duplicated(s_d, ds_dense),
        Const(r_d),
        Const(rc_d),
    )

    # Then: SubArray view gradients match dense gradients bit-for-bit and unviewed sentinel elements stay untouched.
    @test _raw_words(du_v) == _raw_words(du_dense)
    @test _raw_words(dg_v) == _raw_words(dg_dense)
    @test all(==(sentinel), du_parent[2:2:end, :])
    @test all(==(sentinel), dg_parent[:, 2:2:end])
    @test _raw_words(dx_v) == _raw_words(dx_dense)
    @test _raw_words(ds_v) == _raw_words(ds_dense)
    @test all(==(sentinel), dx_parent[2:2:end, :])
    @test all(==(-11.0f0), ds_parent[2:2:end])
end
