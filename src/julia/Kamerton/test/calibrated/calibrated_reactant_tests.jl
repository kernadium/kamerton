# Registered 6-scenario BF16 calibrated proof for the Reactant + Enzyme-MLIR compute path.
isdefined(@__MODULE__, :run_calibrated_bf16_suite) ||
    include("calibrated_suite_comparison_support.jl")
isdefined(@__MODULE__, :assert_compute_cached_backward_parity) ||
    include("compute_cache_enzyme_tests.jl")
include("single_store_tests.jl")
include("normalization_store_tests.jl")
include("activation_loss_tests.jl")
include("optimizer_storage_edge_tests.jl")
isdefined(@__MODULE__, :assert_compute_train_multistep_parity) ||
    include("training/compute_train_step_tests.jl")
isdefined(@__MODULE__, :assert_compute_train_delayed_completion_session) ||
    include("training/compute_train_session_control_tests.jl")
isdefined(@__MODULE__, :assert_reactant_whole_step_compile_and_donation) ||
    include("training/compute_train_reactant_tests.jl")
isdefined(@__MODULE__, :assert_compute_prediction_owner_contract) ||
    include("compute_prediction_owner_tests.jl")
isdefined(@__MODULE__, :assert_shipping_runner_all_verbs) ||
    include("../runner/session/shipping_runner_verbs_tests.jl")
isdefined(@__MODULE__, :reactant_loaded_native_port) || include("../../bin/reactant.jl")
isdefined(@__MODULE__, :KamertonReactantHost) ||
    include("../../src/runner/reactant/reactant_host.jl")
isdefined(@__MODULE__, :REACTANT_EXTENSION) ||
    const REACTANT_EXTENSION = Base.get_extension(Kamerton, :KamertonReactantExt)

function _require_reactant_route(env)
    haskey(env, "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND") || error(
        "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND must be explicitly set (\"cpu\" or \"rocm\")",
    )
    route = env["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"]
    route in ("cpu", "rocm") ||
        error("unsupported KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND: $route")
    return route
end

let backend = _require_reactant_route(ENV)
    @testset "Should serialize the effective route policy when Reactant builds XLA options [$backend]" begin
        # Given: the installed vendor API, not the host-only stand-in or an environment flag.
        default_level = Reactant.XLA.get_default_debug_options().xla_gpu_autotune_level
        default_deterministic =
            Reactant.XLA.get_default_debug_options().xla_gpu_deterministic_ops
        selected =
            REACTANT_EXTENSION._reactant_autotune_compile_options(; synchronous = true)
        options = Reactant.XLA.make_compile_options(;
            device_id = Int64(0),
            xla_debug_options = selected.xla_debug_options,
        )
        # When: the actual compile-options protobuf crosses the same serialization boundary.
        bytes = Reactant.ProtoUtils.proto_to_bytes(options)
        decoded = Reactant.ProtoUtils.proto_from_bytes(typeof(options), bytes)
        effective = decoded.executable_build_options.debug_options
        # Then: ROCm uses its resolved level, CPU keeps vendor defaults, and no default changes.
        if backend == "rocm"
            route = REACTANT_EXTENSION._reactant_rocm_autotune_route()
            # The installed library's own offload bundles were read, not a chip-name guess.
            @test route.inventory isa NamedTuple
            @test route.inventory.bundle_count > 0
            @test route.level == (
                route.reason == KamertonReactantHost._REACTANT_UNTUNED_CHIP_REASON ? 0 : 3
            )
            @test effective.xla_gpu_autotune_level == route.level
        else
            @test effective.xla_gpu_autotune_level == default_level
        end
        @test effective.xla_gpu_deterministic_ops == default_deterministic
        @test effective.xla_gpu_experimental_autotune_cache_mode ==
              selected.xla_debug_options.xla_gpu_experimental_autotune_cache_mode
        @test Reactant.XLA.get_default_debug_options().xla_gpu_autotune_level ==
              default_level
    end
end

let backend = REACTANT_EXTENSION.ReactantComputeBackend(_require_reactant_route(ENV))
    assert_single_store_rounding(backend)
    assert_residual_normalization_storage(backend)
    assert_activation_loss_storage(backend)
    assert_corrected_moment_overflow(backend)
    if _require_reactant_route(ENV) == "rocm"
        assert_blockwise_codec_edges(backend, (257,))
    end
end

@testset "Should refuse missing or invalid Reactant compute backend names when constructed" begin
    # Given: zero-arg construction, an unsupported backend name, and missing/invalid env routes
    zero_arg_err = captured_test_failure(() -> REACTANT_EXTENSION.ReactantComputeBackend())
    bad_name_err =
        captured_test_failure(() -> REACTANT_EXTENSION.ReactantComputeBackend("invalid"))
    missing_env_err =
        captured_test_failure(() -> _require_reactant_route(Dict{String,String}()))
    bad_env_err = captured_test_failure(
        () -> _require_reactant_route(
            Dict("KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND" => "cuda"),
        ),
    )

    # When: construction and route resolution are checked
    # Then: no silent default exists and missing/invalid backend routes fail closed
    @test zero_arg_err isa MethodError
    @test bad_name_err isa CapabilityRefused
    @test bad_name_err.message == "unsupported_reactant_backend: invalid"
    @test missing_env_err isa ErrorException
    @test occursin("must be explicitly set", missing_env_err.msg)
    @test bad_env_err isa ErrorException
    @test_throws ArgumentError _reactant_provider_id("cuda")
    @test occursin(
        "unsupported KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND: cuda",
        bad_env_err.msg,
    )
end

@testset "Should place arrays by explicit client/device without resetting default backend and refuse nonfinite or subnormal failures when Reactant backward runs" begin
    # Given: an explicit ReactantComputeBackend and a minimal 1-layer BF16 model fixture
    reactant_route = _require_reactant_route(ENV)
    backend = REACTANT_EXTENSION.ReactantComputeBackend(reactant_route)
    caps = Kamerton.backend_capabilities(backend)
    default_before = Reactant.XLA.default_backend()
    # When: arrays are placed via explicit client/device and status gates run on planted failures
    placed = Kamerton.backend_array(backend, Float32[1.0f0, 2.0f0])
    default_after = Reactant.XLA.default_backend()

    # Then: default backend is untouched, blas_threads is honest, beta-product FTZ disclosure is accurate, and both non-finite and subnormal failures fail closed
    @test caps.blas_threads === nothing
    if reactant_route == "cpu"
        @test caps.beta_product_ftz_disclosure isa String
        @test occursin("830", caps.beta_product_ftz_disclosure)
        @test occursin("FTZ", caps.beta_product_ftz_disclosure)
        @test occursin("TOL-001", caps.beta_product_ftz_disclosure)
        @test Kamerton.backend_capabilities(
            REACTANT_EXTENSION.ReactantComputeBackend("rocm"),
        ).beta_product_ftz_disclosure === nothing
    else
        @test caps.beta_product_ftz_disclosure === nothing
    end
    @test String(Reactant.XLA.platform_name(Reactant.XLA.client(placed))) == reactant_route
    @test default_after === default_before
    if reactant_route == "rocm"
        cpu_backend = REACTANT_EXTENSION.ReactantComputeBackend("cpu")
        cpu_placed = Kamerton.backend_array(cpu_backend, Float32[1.0f0])
        @test String(Reactant.XLA.platform_name(Reactant.XLA.client(cpu_placed))) == "cpu"
        @test Reactant.XLA.default_backend() === default_before
        cpu_step = Kamerton.backend_compile_step(cpu_backend, x -> x .+ 1.0f0)
        @test Kamerton.backend_to_host(cpu_backend, cpu_step(cpu_placed)) == Float32[2.0f0]
        @test Reactant.XLA.default_backend() === default_before
    end
    # Direct planted status-gate checks for both finite_ok and subnormal_ok flags
    check_status(finite_ok, subnormal_ok) = Kamerton._require_compute_status(
        backend,
        finite_ok,
        subnormal_ok;
        finite_code = :nonfinite_backward_output,
        finite_message = "Reactant backward produced a non-finite loss or gradient",
    )
    finite_gate_err = captured_test_failure(() -> check_status(false, true))
    subnormal_gate_err = captured_test_failure(() -> check_status(true, false))
    @test finite_gate_err isa DataTypeError
    @test finite_gate_err.code === :nonfinite_backward_output
    @test occursin("non-finite", finite_gate_err.message)
    @test subnormal_gate_err isa CapabilityRefused
    @test subnormal_gate_err.message == "reactant_subnormal_semantics_unavailable"

    # End-to-end live compiled backward refusal on planted NaN input
    params_host = Kamerton.ComputeModelParameters(
        Float32[0.5f0 -0.25f0; 0.25f0 0.5f0],
        (),
        Float32[1.0f0, 1.0f0],
        Float32[0.5f0 -0.5f0; -0.25f0 0.75f0],
        nothing,
    )
    params_dev = Kamerton.compute_place_parameters(backend, params_host)
    nan_input = Kamerton.backend_array(
        backend,
        Kamerton.compute_cast(Core.BFloat16, Float32[NaN32 1.0f0]),
    )
    valid_input = Kamerton.backend_array(
        backend,
        Kamerton.compute_cast(Core.BFloat16, Float32[0.5f0 -0.5f0]),
    )
    target_dev = Kamerton.backend_array(
        backend,
        Kamerton.compute_cast(Core.BFloat16, Float32[0.25f0 -0.25f0]),
    )
    nan_err = captured_test_failure(
        () -> Kamerton.compute_graph_backward(
            backend,
            params_dev,
            nan_input,
            target_dev,
            Val(:mse),
            1.0f-5,
        ),
    )
    @test nan_err isa DataTypeError
    @test nan_err.code === :nonfinite_backward_output
    @test occursin("non-finite", nan_err.message)

    # On XLA CPU (which flushes subnormals), forcing the live subnormal probe must fail closed
    if reactant_route == "cpu"
        sub_err = captured_test_failure() do
            Base.ScopedValues.with(
                REACTANT_EXTENSION._REACTANT_SUBNORMAL_PROBE_REQUIRED => true,
            ) do
                REACTANT_EXTENSION._reactant_execute_backward(
                    backend,
                    params_dev,
                    valid_input,
                    target_dev,
                    Val(:mse),
                    1.0f-5,
                )
            end
        end
        @test sub_err isa CapabilityRefused
        @test sub_err.message == "reactant_subnormal_semantics_unavailable"
    end
end

@testset "Should probe conversion, elementwise, and dot_general subnormals and match pure-Float32 log1p CE when Reactant runs" begin
    # Given: the explicitly configured Reactant backend route (no silent CPU default)
    reactant_route = _require_reactant_route(ENV)
    backend = REACTANT_EXTENSION.ReactantComputeBackend(reactant_route)
    caps = Kamerton.backend_capabilities(backend)

    # When: the non-constant-foldable subnormal probe and binary32 log1p softmax CE AD run
    probe = REACTANT_EXTENSION._reactant_subnormal_probe(backend)
    tied_logits = Float32[2.0f0 2.0f0]
    tied_onehot = Float32[1.0f0 0.0f0]
    near_zero_logits = Float32[10.0f0 -10.0f0]
    near_zero_onehot = Float32[1.0f0 0.0f0]
    subnormal_logits = Float32[-50.0f0 50.0f0]
    subnormal_onehot = Float32[0.0f0 1.0f0]
    underflow_logits = Float32[-60.0f0 60.0f0]
    underflow_onehot = Float32[0.0f0 1.0f0]
    grad_fn = Kamerton.backend_compile_step(
        backend,
        (z_in, oh_in) -> begin
            dz = zero(z_in)
            _, loss = Reactant.Enzyme.autodiff(
                Reactant.Enzyme.ReverseWithPrimal,
                Kamerton.compute_softmax_ce_loss,
                Reactant.Enzyme.Active,
                Reactant.Enzyme.Duplicated(z_in, dz),
                Reactant.Enzyme.Const(oh_in),
            )
            return loss, dz
        end,
    )
    tied_loss, tied_grad = grad_fn(
        Kamerton.backend_array(backend, tied_logits),
        Kamerton.backend_array(backend, tied_onehot),
    )
    nz_loss, nz_grad = grad_fn(
        Kamerton.backend_array(backend, near_zero_logits),
        Kamerton.backend_array(backend, near_zero_onehot),
    )
    sub_loss, sub_grad = grad_fn(
        Kamerton.backend_array(backend, subnormal_logits),
        Kamerton.backend_array(backend, subnormal_onehot),
    )
    uf_loss, uf_grad = grad_fn(
        Kamerton.backend_array(backend, underflow_logits),
        Kamerton.backend_array(backend, underflow_onehot),
    )

    # Then: flush policy matches observed hardware behavior and softmax CE AD matches exact dyadic & non-cancelling log1p expectations
    @test caps.subnormal_probe_operations ==
          (:conversion, :elementwise_add_mul, :dot_general)
    if reactant_route == "cpu"
        @test caps.subnormal_flush_policy === :xla_cpu_ftz_daz_flushed_disclosed
        @test !caps.blockwise_q8_supported
        @test !probe.fp32_dot_general_preserved
    else
        @test caps.subnormal_flush_policy === :rocm_subnormal_probe_required
        @test caps.blockwise_q8_supported
        @test probe.fp32_conversion_preserved
        @test probe.fp32_elementwise_add_preserved
        @test probe.fp32_elementwise_mul_preserved
        @test probe.fp32_dot_general_preserved
        @test probe.bf16_conversion_preserved
        @test probe.bf16_elementwise_add_preserved
        @test probe.bf16_elementwise_mul_preserved
        @test probe.bf16_dot_general_preserved
    end
    tied_loss_f32 = Float32(Kamerton.backend_to_host(backend, tied_loss))
    nz_loss_f32 = Float32(Kamerton.backend_to_host(backend, nz_loss))
    nz_grad_host = Kamerton.backend_to_host(backend, nz_grad)
    sub_loss_f32 = Float32(Kamerton.backend_to_host(backend, sub_loss))
    sub_grad_host = Kamerton.backend_to_host(backend, sub_grad)
    # Derived binary32 ULP bounds against independent Float64 references (1 ULP for log(2),
    # 2 ULP for exp(-20)/exp(-100) + log1p composition, 2^-24 for binary32 p1 - 1.0 cancellation).
    ref_tied_loss = log(2.0)
    ref_nz_p2 = exp(-20.0) / (1.0 + exp(-20.0))
    ref_nz_p1 = 1.0 - ref_nz_p2
    ref_nz_loss = log1p(exp(-20.0))
    ref_sub_p1 = exp(-100.0) / (1.0 + exp(-100.0))
    ref_sub_loss = log1p(exp(-100.0))
    @test abs(Float64(tied_loss_f32) - ref_tied_loss) <= eps(Float32(ref_tied_loss))
    @test Kamerton.backend_to_host(backend, tied_grad) == Float32[-0.5f0 0.5f0]
    @test nz_loss_f32 > 0.0f0
    @test abs(Float64(nz_loss_f32) - ref_nz_loss) <= 2 * eps(Float32(ref_nz_loss))
    @test abs(Float64(nz_grad_host[1, 1]) - (ref_nz_p1 - 1.0)) <= Float64(2.0^-24)
    @test abs(Float64(nz_grad_host[1, 2]) - ref_nz_p2) <= 2 * eps(Float32(ref_nz_p2))
    # Delta = -100 produces binary32 subnormal exp(-100) = 27 * 2^-149; accept a flushed
    # zero only on routes whose declared policy flushes subnormals.
    if caps.subnormal_flush_policy === :xla_cpu_ftz_daz_flushed_disclosed
        @test sub_loss_f32 == 0.0f0
        @test sub_grad_host == Float32[0.0f0 0.0f0]
    else
        @test sub_loss_f32 > 0.0f0
        @test abs(Float64(sub_loss_f32) - ref_sub_loss) <= 2 * eps(Float32(ref_sub_loss))
        @test abs(Float64(sub_grad_host[1, 1]) - ref_sub_p1) <= 2 * eps(Float32(ref_sub_p1))
        @test sub_grad_host[1, 2] == 0.0f0
    end
    # Delta = -120 underflows below 2^-150 to exact IEEE-754 binary32 zero on all routes.
    @test Float32(Kamerton.backend_to_host(backend, uf_loss)) == 0.0f0
    @test Kamerton.backend_to_host(backend, uf_grad) == Float32[0.0f0 0.0f0]
    println(
        "REACTANT_SUBNORMAL_PROBE platform=",
        reactant_route,
        " policy=",
        caps.subnormal_flush_policy,
        " probe=",
        probe,
    )
end

@testset "Should pass calibrated BF16 scenarios and enforce CPU FTZ/DAZ q8 refusal through the canonical judge when Reactant runs" begin
    # Given: the single-source AbstractArray{T} core on ReactantComputeBackend (Enzyme-MLIR AD)
    reactant_route = _require_reactant_route(ENV)
    backend = REACTANT_EXTENSION.ReactantComputeBackend(reactant_route)
    probe_arr = Kamerton.backend_array(backend, Float32[1.0f0])
    observed_platform = String(Reactant.XLA.platform_name(Reactant.XLA.client(probe_arr)))
    @test observed_platform == reactant_route
    target_identity = if reactant_route == "rocm"
        hw_id = Reactant.XLA.get_local_hardware_id(Reactant.XLA.device(probe_arr))
        hip_info = REACTANT_EXTENSION._reactant_hip_target_query(Cint(hw_id))
        @test hip_info.target_value == calibrated_gpu_execution().device_id
        hip_info.target_value
    else
        "cpu"
    end

    # When: all 15 BF16 graph phases, admitted optimizer applies (refusing q8 on XLA CPU), and 2 negative controls execute
    suite = run_calibrated_bf16_suite(backend; include_backward = true)

    # Then: every executed role matches exact per-scenario TOL-001 counts and observed summary prints after assertions
    totals = assert_six_scenario_totals(suite)
    if reactant_route == "rocm"
        @test totals.refused_q8_count == 0
        @test totals.total_roles == 801
    else
        @test totals.refused_q8_count == 4
    end
    println(
        "REACTANT_CALIBRATED_EXECUTION platform=",
        observed_platform,
        " requested=",
        reactant_route,
        " target=",
        target_identity,
        " scenarios=",
        totals.scenario_count,
        " roles=",
        totals.total_roles,
        " refused_q8=",
        totals.refused_q8_count,
    )
end

@testset "Should pass cached six-scenario parity, DCE forward projections in HLO, and enforce cached refusals when Reactant runs" begin
    # Given: the explicitly configured ReactantComputeBackend route
    reactant_route = _require_reactant_route(ENV)
    backend = REACTANT_EXTENSION.ReactantComputeBackend(reactant_route)

    # When: all 15 BF16 graph phases run through forward_with_cache -> TensorPack round-trip -> backward_from_cache,
    #       plus parity, behavioral consumption controls, and HLO dead-code-elimination inspection
    cached_suite =
        run_calibrated_bf16_suite(backend; include_backward = true, use_cache = true)
    cached_totals = assert_six_scenario_totals(cached_suite)
    assert_compute_cached_backward_parity(backend)
    assert_compute_cached_backward_controls(backend)

    # Verify MLIR DCE eliminates all forward dot_generals and sqrt/rsqrt from compiled cached backward HLO
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(4),
        intermediate_width = UInt64(6),
        output_width = UInt64(3),
        block_count = UInt64(2),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    reg = Kamerton.initialize_parameters(model, test_initialization_input(43))
    params_d = Kamerton.compute_place_parameters(
        backend,
        Kamerton.compute_parameters_from_registry(model, reg),
    )
    input_d = Kamerton.backend_array(
        backend,
        Kamerton.compute_cast(
            Core.BFloat16,
            Float32[0.5 -0.25 0.75 -0.5; -0.5 0.25 -0.125 0.5],
        ),
    )
    target_d = Kamerton.backend_array(
        backend,
        Kamerton.compute_cast(Core.BFloat16, Float32[0.25 -0.5 0.125; -0.125 0.75 -0.25]),
    )
    fwd_step = Kamerton.backend_compile_step(
        backend,
        (p, x) -> Kamerton.compute_graph_forward_with_cache(
            backend,
            p,
            x,
            Float32(model.rms_epsilon),
        ),
    )
    fwd = fwd_step(params_d, input_d)
    hlo = Base.ScopedValues.with(
        REACTANT_EXTENSION._REACTANT_SUBNORMAL_PROBE_REQUIRED => false,
    ) do
        string(
            Reactant.@code_hlo compile_options =
                REACTANT_EXTENSION._reactant_compute_compile_options() REACTANT_EXTENSION._reactant_traced_cached_backward_with_status(
                backend,
                params_d,
                fwd.cache,
                target_d,
                Val(:mse),
            )
        )
    end

    # Then: all cached roles match TOL-001 counts, HLO contains only the 16 backward GEMMs and 0 sqrt/rsqrt, and CPU subnormal gate fails closed
    if reactant_route == "rocm"
        @test cached_totals.refused_q8_count == 0
        @test cached_totals.total_roles == 801
    else
        @test cached_totals.refused_q8_count == 4
        sub_err = captured_test_failure() do
            Base.ScopedValues.with(
                REACTANT_EXTENSION._REACTANT_SUBNORMAL_PROBE_REQUIRED => true,
            ) do
                REACTANT_EXTENSION._reactant_execute_cached_backward(
                    backend,
                    params_d,
                    fwd.cache,
                    target_d,
                    Val(:mse),
                )
            end
        end
        @test sub_err isa CapabilityRefused
        @test sub_err.message == "reactant_subnormal_semantics_unavailable"
    end
    @test length(collect(eachmatch(r"stablehlo\.dot_general", hlo))) == 16
    @test isempty(collect(eachmatch(r"stablehlo\.(sqrt|rsqrt)", hlo)))
end

@testset "Should match single-executable whole-step training, sticky rollback, reset, and delayed-completion controls when Reactant runs" begin
    # Given: the explicitly configured ReactantComputeBackend route
    reactant_route = _require_reactant_route(ENV)
    backend = REACTANT_EXTENSION.ReactantComputeBackend(reactant_route)
    provider_id = _reactant_provider_id(reactant_route)

    # When: whole-step compiled training, sticky bad-step rollback, resident reset, donation HLO, and delayed-completion controls run
    assert_compute_train_multistep_parity(backend; optimizer_variant = :adamw32)
    assert_compute_train_sticky_bad_step_between_good_steps(
        backend;
        optimizer_variant = :adamw32,
    )
    assert_compute_train_reset_neurons(backend; optimizer_variant = :adamw32)
    assert_compute_train_admission_controls(backend)
    assert_pre_device_reset_lineage_and_staging_controls(backend)
    assert_compute_train_recorded_steps_and_prepare(backend)
    assert_compute_prediction_owner_contract(backend)
    if reactant_route == "rocm"
        assert_compute_train_multistep_parity(
            backend;
            optimizer_variant = :hybrid_blockwise_adamw8bit,
        )
        assert_compute_train_sticky_bad_step_between_good_steps(
            backend;
            optimizer_variant = :hybrid_blockwise_adamw8bit,
        )
        assert_compute_train_reset_neurons(
            backend;
            optimizer_variant = :hybrid_blockwise_adamw8bit,
        )
    end
    assert_reactant_whole_step_compile_and_donation(backend, REACTANT_EXTENSION)
    assert_compute_train_calibrated_tol001(
        backend,
        reactant_route == "rocm" ? ("2a", "2b", "3") : ("2a", "2b"),
    )
    assert_compute_train_delayed_completion_session(backend)
    assert_shipping_reactant_delayed_completion_session(
        KamertonReactantHost._RunnerReactantExecutor,
        REACTANT_EXTENSION,
        provider_id,
    )

    # Then: single-executable training, atomic rollback, reset, and delayed-completion controls all succeed
    @test backend.backend_name == reactant_route
end

include("../runner/session/reactant_shipping_verbs_tests.jl")
