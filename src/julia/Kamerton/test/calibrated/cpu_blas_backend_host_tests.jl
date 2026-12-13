# Registered host verification of Kamerton.CpuBlasBackend without vendor device runtimes.
isdefined(@__MODULE__, :run_calibrated_bf16_suite) ||
    include("calibrated_suite_comparison_support.jl")

@testset "Should match OpenBLAS matrix products and host capabilities when CpuBlasBackend runs" begin
    # Given: the CPU BLAS backend and dyadic operands exact in both BF16 representations
    backend = Kamerton.cpu_blas_backend()
    left_src = Float32[1.0f0 -2.0f0 3.0f0; 0.5f0 4.0f0 -1.5f0]
    right_nt_src = Float32[2.0f0 1.0f0 -0.5f0; -1.0f0 0.25f0 2.0f0]
    right_nn_src = Float32[2.0f0 -1.0f0; 1.0f0 0.25f0; -0.5f0 2.0f0]
    right_tn_src = Float32[2.0f0 -1.0f0; 0.5f0 3.0f0]
    expected_nt = Float32[-1.5f0 4.5f0; 5.75f0 -2.5f0]
    expected_nn = Float32[-1.5f0 4.5f0; 5.75f0 -2.5f0]
    expected_tn = Float32[2.25f0 0.5f0; -2.0f0 14.0f0; 5.25f0 -7.5f0]

    # When: capabilities and all three GEMM orientations execute in Core.BFloat16 and Kamerton.BFloat16
    caps = Kamerton.backend_capabilities(backend)
    @test caps.backend_kind === :cpu_blas
    @test caps.physical_cores >= 1
    @test caps.physical_cores_basis in
          ("sysfs_physical_cores", "procfs_allowed_logical_cpus")
    @test caps.blas_threads_basis in (
        "runtime_pin",
        "sysfs_physical_cores",
        "procfs_allowed_logical_cpus",
        "floor_2_sysfs_physical_cores",
        "floor_2_procfs_allowed_logical_cpus",
    )
    @test caps.dtypes == (Core.BFloat16, Float32)
    for storage_type in (Core.BFloat16, Kamerton.BFloat16, Float32)
        left = Kamerton.compute_cast(storage_type, left_src)
        right_nt = Kamerton.compute_cast(storage_type, right_nt_src)
        right_nn = Kamerton.compute_cast(storage_type, right_nn_src)
        right_tn = Kamerton.compute_cast(storage_type, right_tn_src)
        @test which(
            Kamerton.backend_gemm_f32_nt,
            (typeof(backend), typeof(left), typeof(right_nt)),
        ).module === Kamerton
        @test which(
            Kamerton.backend_gemm_f32_nn,
            (typeof(backend), typeof(left), typeof(right_nn)),
        ).module === Kamerton
        @test which(
            Kamerton.backend_gemm_f32_tn,
            (typeof(backend), typeof(left), typeof(right_tn)),
        ).module === Kamerton

        # Then: OpenBLAS products match exact hand-derived literal matrices without vendor runtimes
        @test Kamerton.backend_gemm_f32_nt(backend, left, right_nt) == expected_nt
        @test Kamerton.backend_gemm_f32_nn(backend, left, right_nn) == expected_nn
        @test Kamerton.backend_gemm_f32_tn(backend, left, right_tn) == expected_tn
    end
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should pass all BF16 forward and optimizer calibrated phases when CpuBlasBackend runs without vendor runtimes" begin
    # Given: the CPU BLAS backend and authenticated stored BF16 answers
    backend = Kamerton.cpu_blas_backend()

    # When: all 15 BF16 forward phases, all 13 optimizer applies, and 2 negative controls run
    suite = run_calibrated_bf16_suite(backend; include_backward = false)

    # Then: every forward and optimizer scenario matches calibration.json closure without vendor runtimes
    totals = assert_calibration_closure(suite; include_backward = false)
    @test totals.refused_q8_count == 0
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

struct _MissingFlushPolicyQ8Backend <: Kamerton.AbstractComputeBackend end
Kamerton.backend_capabilities(::_MissingFlushPolicyQ8Backend) = (; backend_kind = :test)

struct _MissingSupportedQ8Backend <: Kamerton.AbstractComputeBackend end
Kamerton.backend_capabilities(::_MissingSupportedQ8Backend) =
    (; backend_kind = :test, subnormal_flush_policy = :ieee_subnormal_preserved)

@testset "Should match declared mechanism on widened BF16 path and fail closed on dimension mismatches or incomplete q8 capabilities when CpuBlasBackend runs" begin
    # Given: widened CpuBlasBackend, valid dyadic BF16 operands, mismatched shapes, and incomplete capability backends
    widened = Kamerton.CpuBlasBackend(false)
    left = Kamerton.compute_cast(Core.BFloat16, Float32[1.0f0 -2.0f0; 0.5f0 4.0f0])
    right = Kamerton.compute_cast(Core.BFloat16, Float32[2.0f0 1.0f0; -1.0f0 0.25f0])
    bad_cols =
        Kamerton.compute_cast(Core.BFloat16, Float32[1.0f0 2.0f0 3.0f0; 4.0f0 5.0f0 6.0f0])
    expected_nt = Float32[0.0f0 -1.5f0; 5.0f0 0.5f0]

    # When: widened GEMM, dimension mismatches, and missing q8 capability declarations are checked
    caps = Kamerton.backend_capabilities(widened)
    product = Kamerton.backend_gemm_f32_nt(widened, left, right)
    nt_dim_err =
        captured_test_failure(() -> Kamerton.backend_gemm_f32_nt(widened, left, bad_cols))
    nn_dim_err =
        captured_test_failure(() -> Kamerton.backend_gemm_f32_nn(widened, bad_cols, right))
    tn_dim_err = captured_test_failure(
        () -> Kamerton.backend_gemm_f32_tn(widened, permutedims(bad_cols), right),
    )
    missing_policy_err = captured_test_failure(
        () -> Kamerton.compute_blockwise_q8_refusal(_MissingFlushPolicyQ8Backend()),
    )
    missing_supported_err = captured_test_failure(
        () -> Kamerton.compute_blockwise_q8_refusal(_MissingSupportedQ8Backend()),
    )

    # Then: widened path matches declared mechanism, dimension mismatches throw OperatorError, and missing q8 capability fields fail closed
    @test caps.matrix_mechanism === :pinned_sgemm_widened_bf16
    @test caps.subnormal_flush_policy === :ieee_subnormal_preserved
    @test Kamerton.backend_capabilities(Kamerton.CpuBlasBackend(true)).subnormal_flush_policy ===
          :bf16_sbgemm_ftz_daz_permitted
    @test Kamerton.compute_blockwise_q8_refusal(Kamerton.CpuBlasBackend(true)) === nothing
    @test product == expected_nt
    @test nt_dim_err isa OperatorError && nt_dim_err.code === :shared_dimension_mismatch
    @test nn_dim_err isa OperatorError && nn_dim_err.code === :shared_dimension_mismatch
    @test tn_dim_err isa OperatorError && tn_dim_err.code === :shared_dimension_mismatch
    @test missing_policy_err isa FieldError &&
          missing_policy_err.field === :subnormal_flush_policy
    @test missing_supported_err isa FieldError &&
          missing_supported_err.field === :blockwise_q8_supported
    @test caps.beta_product_ftz_disclosure === nothing
    @test Kamerton.compute_blockwise_q8_refusal(widened) === nothing
end

isdefined(@__MODULE__, :assert_compute_prediction_owner_contract) ||
    include("compute_prediction_owner_tests.jl")

@testset "Should reuse preallocated workspace with bit-exact parity when CpuBlasBackend runs ComputePredictionOwner" begin
    # Given: both native and widened CpuBlasBackend instances without vendor runtimes
    native_backend = Kamerton.cpu_blas_backend()
    widened_backend = Kamerton.CpuBlasBackend(false)

    # When: unified resident prediction owner runs BF16 and FP32 parity, refusals, and allocation-reuse proofs
    assert_compute_prediction_owner_contract(native_backend; check_workspace_allocs = true)
    assert_compute_prediction_owner_contract(widened_backend; check_workspace_allocs = true)

    # Then: both paths keep vendor runtimes absent and report no beta-product FTZ flush
    @test Kamerton.backend_capabilities(native_backend).beta_product_ftz_disclosure ===
          nothing
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should reject a transposed block projection when the OpenBLAS predictor uses its fixed oracle" begin
    # Given: two inputs with independently known outputs and nonsymmetric 2×2 weights.
    fixture = Kamerton._runner_prediction_support_fixture(_prediction_test_execution(:fp32))
    backend = Kamerton.cpu_blas_backend()
    valid_owner =
        Kamerton.compute_load_prediction(backend, fixture.configuration, fixture.parameters)
    @test Kamerton._runner_resident_prediction_probe(valid_owner, fixture) === nothing

    for projection in
        ("gate_projection.weight", "up_projection.weight", "down_projection.weight")
        # When: only this projection is transposed in a separately loaded model.
        values = [parameter_values(entry) for entry in fixture.parameters]
        position = only(
            index for (index, entry) in enumerate(fixture.parameters) if
            endswith(entry.descriptor.name.canonical_name, projection)
        )
        weights = values[position]
        @test weights[2] != weights[3]
        values[position] = weights[[1, 3, 2, 4]]
        changed = Kamerton._parameter_registry_from_values(
            fixture.configuration.model_configuration,
            values,
        )
        owner = Kamerton.compute_load_prediction(backend, fixture.configuration, changed)
        failure = captured_test_failure(
            () -> Kamerton._runner_resident_prediction_probe(owner, fixture),
        )
        # Then: the actual predictions fail the numerical oracle, not admission or execution setup.
        @test failure isa EngineError
        @test failure.code === :prediction_execution_failed
        @test occursin("differs from fixed support oracle", sprint(showerror, failure))
    end
end

function _subnormal_probe_words(
    backend::Kamerton.CpuBlasBackend,
    ::Type{T},
    a_val::T,
    b_val::T,
    shape::Tuple{Int,Int,Int};
    active_k::Int = 1,
    beta::Float32 = 0.0f0,
    c_init::Float32 = 0.0f0,
    trans_a::UInt8 = UInt8('N'),
    trans_b::UInt8 = UInt8('T'),
) where {T}
    m, n, k = shape
    zero_t = Kamerton._compute_zero_scalar(T)
    left = trans_a == UInt8('T') ? fill(zero_t, k, m) : fill(zero_t, m, k)
    right = trans_b == UInt8('T') ? fill(zero_t, n, k) : fill(zero_t, k, n)
    for kk = 1:active_k
        if trans_a == UInt8('T')
            left[kk, :] .= a_val
        else
            left[:, kk] .= a_val
        end
        if trans_b == UInt8('T')
            right[:, kk] .= b_val
        else
            right[kk, :] .= b_val
        end
    end
    dest = fill(c_init, m, n)
    Kamerton._cpu_blas_gemm_into!(
        backend,
        dest,
        trans_a,
        trans_b,
        m,
        n,
        k,
        left,
        right,
        beta,
    )
    return unique(reinterpret(UInt32, vec(dest)))
end

@testset "Should match live OpenBLAS sbgemm and sgemm subnormal semantics when CpuBlasBackend multiplies" begin
    # Given: native and widened CpuBlasBackend instances, subnormal-input (DAZ) and subnormal-product (FTZ) fixtures, and beta=1 subnormal accumulators.
    native = Kamerton.cpu_blas_backend()
    widened = Kamerton.CpuBlasBackend(false)
    caps = Kamerton.backend_capabilities(native)
    bf16_cases = (
        (0x0040, 0x3f80, 1, UInt32(0x00400000)),
        (0x0040, 0x4980, 1, UInt32(0x0a000000)),
        (0x8040, 0x3f80, 1, UInt32(0x80400000)),
        (0x0080, 0x3f00, 1, UInt32(0x00400000)),
        (0x0080, 0x3f00, 2, UInt32(0x00800000)),
    )
    f32_cases = (
        (UInt32(0x00400000), UInt32(0x3f800000), 1, UInt32(0x00400000)),
        (UInt32(0x00400000), UInt32(0x49800000), 1, UInt32(0x0a000000)),
        (UInt32(0x80400000), UInt32(0x3f800000), 1, UInt32(0x80400000)),
        (UInt32(0x00800000), UInt32(0x3f000000), 1, UInt32(0x00400000)),
        (UInt32(0x00800000), UInt32(0x3f000000), 2, UInt32(0x00800000)),
    )
    shapes = ((1, 1, 2), (64, 64, 64))
    orientations =
        ((UInt8('N'), UInt8('T')), (UInt8('N'), UInt8('N')), (UInt8('T'), UInt8('N')))
    c_subnormal = reinterpret(Float32, UInt32(0x00400000))
    bf16_zero = Kamerton._compute_zero_scalar(Core.BFloat16)
    expect_native_flush = native.sbgemm_available && caps.blas_kernel_set == "Cooperlake"
    expect_native_preserve =
        !native.sbgemm_available || caps.blas_kernel_set in ("Haswell", "SkylakeX", "Zen")

    # When: direct BF16 sbgemm_, direct FP32 sgemm_, widened BF16 sgemm_, and beta=1 subnormal C additions execute across shapes and orientations.
    for shape in shapes, (ta, tb) in orientations
        for (a_bits, b_bits, active_k, ieee_word) in bf16_cases
            a_bf = reinterpret(Core.BFloat16, UInt16(a_bits))
            b_bf = reinterpret(Core.BFloat16, UInt16(b_bits))
            native_words = _subnormal_probe_words(
                native,
                Core.BFloat16,
                a_bf,
                b_bf,
                shape;
                active_k,
                trans_a = ta,
                trans_b = tb,
            )
            widened_words = _subnormal_probe_words(
                widened,
                Core.BFloat16,
                a_bf,
                b_bf,
                shape;
                active_k,
                trans_a = ta,
                trans_b = tb,
            )

            # Then: Cooperlake sbgemm_ flushes every BF16 DAZ/FTZ case to +0.0f0, non-vdpbf16ps kernels and widened BF16 preserve exact IEEE words.
            if expect_native_flush
                @test native_words == UInt32[0x00000000]
            elseif expect_native_preserve
                @test native_words == UInt32[ieee_word]
            else
                @test native_words == UInt32[ieee_word] ||
                      native_words == UInt32[0x00000000]
            end
            @test widened_words == UInt32[ieee_word]
        end

        for (a_bits, b_bits, active_k, ieee_word) in f32_cases
            f32_words = _subnormal_probe_words(
                native,
                Float32,
                reinterpret(Float32, a_bits),
                reinterpret(Float32, b_bits),
                shape;
                active_k,
                trans_a = ta,
                trans_b = tb,
            )
            @test f32_words == UInt32[ieee_word]
        end

        @test _subnormal_probe_words(
            native,
            Core.BFloat16,
            bf16_zero,
            bf16_zero,
            shape;
            beta = 1.0f0,
            c_init = c_subnormal,
            trans_a = ta,
            trans_b = tb,
        ) == UInt32[0x00400000]
        @test _subnormal_probe_words(
            widened,
            Core.BFloat16,
            bf16_zero,
            bf16_zero,
            shape;
            beta = 1.0f0,
            c_init = c_subnormal,
            trans_a = ta,
            trans_b = tb,
        ) == UInt32[0x00400000]
        @test _subnormal_probe_words(
            native,
            Float32,
            0.0f0,
            0.0f0,
            shape;
            beta = 1.0f0,
            c_init = c_subnormal,
            trans_a = ta,
            trans_b = tb,
        ) == UInt32[0x00400000]
    end
end
