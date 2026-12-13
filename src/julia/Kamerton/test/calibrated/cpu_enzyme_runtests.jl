# Registered plain-CPU Enzyme entrypoint running all six BF16 calibrated scenarios
# (forward, backward, and optimizer) through the canonical judge with Reactant absent.
import Logging, StyledStrings
using Kamerton
using Enzyme
using Test

const ENZYME_EXTENSION = Base.get_extension(Kamerton, :KamertonEnzymeExt)
const _CPU_ENZYME_TEST_SHARD_COUNT = 4
const _CPU_ENZYME_SUITE_NAME = "Should pass plain-CPU Enzyme and OpenBLAS suites when Reactant is absent"

include("../shard_runner_support.jl")

module UnifiedJuliaLauncher
include("../../bin/julia.jl")
end

selected_shard = _requested_test_shard(ARGS, _CPU_ENZYME_TEST_SHARD_COUNT)
if selected_shard === nothing
    _run_test_shards(@__FILE__, _CPU_ENZYME_SUITE_NAME, _CPU_ENZYME_TEST_SHARD_COUNT)
else
    @testset "Should pass plain-CPU Enzyme and OpenBLAS suites when Reactant is absent" begin
        # Given: Kamerton and Enzyme loaded in a plain-CPU Julia process without Reactant
        include("../test_support.jl")

        # When: the selected shard executes its CPU Enzyme, OpenBLAS, and runner contracts
        @testset "Should load CPU Enzyme gradient rules without Reactant when only Enzyme is imported" begin
            # Given: Kamerton and Enzyme loaded in a plain-CPU Julia process without Reactant
            loaded_names = Set(key.name for key in keys(Base.loaded_modules))

            # When: extension handles and compute_graph_backward dispatch are inspected
            backward_method = which(
                Kamerton.compute_graph_backward,
                (
                    Kamerton.CpuBlasBackend,
                    Kamerton.ComputeModelParameters,
                    Matrix{Core.BFloat16},
                    Matrix{Core.BFloat16},
                    Val{:mse},
                    Float32,
                ),
            )

            # Then: the CPU extension owns backward without loading a GPU runtime.
            @test ENZYME_EXTENSION !== nothing
            @test Base.get_extension(Kamerton, :KamertonReactantExt) === nothing
            @test !("Reactant" in loaded_names)
            @test backward_method.module === ENZYME_EXTENSION
        end

        if selected_shard == 0 || selected_shard == 1
            include("../runner/training/cpu_state_runtests.jl")
        end

        if selected_shard == 0 || selected_shard == 2
            include("cpu_blas_backend_host_tests.jl")
            include("cpu_blas_edge_tests.jl")
            include("../runner/execution/cpu_protocol_runtests.jl")
        end

        if selected_shard == 0 || selected_shard == 3
            include("../runner/session/shipping_runner_verbs_tests.jl")
            assert_loaded_model_independence(
                Kamerton.cpu_blas_backend(),
                cpu_blas_test_execution("default"; compute_dtype = :bf16),
            )

            @testset "Should run the ordinary commands and cyclic training sessions when OpenBLAS is the only backend loaded" begin
                # Given: the ordinary CPU executor and the two declared CPU BLAS number types.
                routes = [
                    row["resolved_execution"] for
                    row in Kamerton._runner_training_state_residency("julia") if
                    row["resolved_execution"]["backend_id"] == "cpu_blas" &&
                        row["resolved_execution"]["configuration_id"] == "capability_query"
                ]
                @test length(routes) == 2
                executor = Kamerton._RunnerForwardExecutor()

                # When: all 11 implemented verbs and cyclic --session train run on both bf16 and fp32 routes
                for route in routes
                    execution = Kamerton._execution_from_json(
                        Kamerton._parse_json(Kamerton._canonical_json(route)),
                    )
                    Base.invokelatest(
                        assert_shipping_runner_all_verbs,
                        executor,
                        execution;
                        is_reactant = false,
                        expect_selftest_roster = true,
                    )
                end

                # Then: Reactant remains unloaded
                @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
            end

            @testset "Should refuse inspect, FP16 and undeclared providers when the OpenBLAS runner receives them" begin
                # Given: the same ordinary CPU executor on the declared BF16 route.
                route = only(
                    row["resolved_execution"] for
                    row in Kamerton._runner_training_state_residency("julia") if
                    row["resolved_execution"]["backend_id"] == "cpu_blas" &&
                        row["resolved_execution"]["configuration_id"] ==
                        "capability_query" &&
                        row["resolved_execution"]["compute_dtype"] == "bf16"
                )
                execution = Kamerton._execution_from_json(
                    Kamerton._parse_json(Kamerton._canonical_json(route)),
                )
                executor = Kamerton._RunnerForwardExecutor()

                # When: inspect, FP16 capabilities, and undeclared-provider capabilities are dispatched
                Base.invokelatest(assert_shipping_runner_refusals, executor, execution)

                # Then: every refused invocation leaves vendor GPU runtimes unloaded
                @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
            end

            @testset "Should reject malformed arguments before loading a device runtime when the public Julia command starts" begin
                # Given: no request and no output destination.
                mktemp() do path, diagnostics
                    # When: the real public entry receives an incomplete backward invocation.
                    code = redirect_stderr(diagnostics) do
                        UnifiedJuliaLauncher.julia_ordinary_main(["backward"])
                    end
                    # Then: it reports a protocol usage error, not a capability refusal.
                    seekstart(diagnostics)
                    @test code == 2
                    @test occursin("expected VERB --request", read(diagnostics, String))
                    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
                end
            end

            @testset "Should select CPU or ROCm before loading Reactant when a request names its device" begin
                # Given: the public launcher's backend selector and the two declared Reactant devices.
                # When: the helper submits a capability request for each device.
                assert_unified_reactant_route_selection(
                    UnifiedJuliaLauncher.reactant_request_backend,
                )
                # Then: the helper compares both selections with the device named by each request.
            end

            @testset "Should run CPU capabilities with Enzyme and without Reactant when the Julia launcher selects CPU BLAS" begin
                # Given: a subprocess in the locked environment with no extra packages on LOAD_PATH.
                # When: the launcher performs a real CPU capability query.
                Base.invokelatest(assert_unified_cpu_launcher_live)

                # Then: the current process also keeps vendor GPU runtimes unloaded
                @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
            end

            include("../port_operation_ambiguity_tests.jl")
            include("../runner/training/cpu_golden_runtests.jl")
            include("cpu_blas_threads_tests.jl")
        end

        if selected_shard == 0 || selected_shard == 4
            include("calibrated_cpu_enzyme_tests.jl")
            include("training/compute_train_step_tests.jl")
            include("training/compute_train_session_control_tests.jl")

            @testset "Should match whole-step training parity, sticky bad-step rollback, resident reset, and delayed-completion controls when CpuBlasBackend runs" begin
                # Given: plain-CPU CpuBlasBackend with KamertonEnzymeExt and no vendor runtime
                backend = Kamerton.cpu_blas_backend()

                # When: AdamW32 and Hybrid Blockwise Q8 whole-step training, sticky rollback, resident reset, and delayed-completion session controls execute
                for variant in (:adamw32, :hybrid_blockwise_adamw8bit)
                    assert_compute_train_multistep_parity(
                        backend;
                        optimizer_variant = variant,
                    )
                    assert_compute_train_sticky_bad_step_between_good_steps(
                        backend;
                        optimizer_variant = variant,
                    )
                    assert_compute_train_reset_neurons(backend; optimizer_variant = variant)
                end
                assert_compute_train_admission_controls(backend)
                assert_pre_device_reset_lineage_and_staging_controls(backend)
                assert_compute_train_recorded_steps_and_prepare(backend)
                assert_compute_train_calibrated_tol001(backend, ("2a", "2b", "3"))
                assert_compute_train_delayed_completion_session(backend)

                # Then: both variants and delayed-completion controls match exact expectations without loading Reactant
                @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
            end

            @testset "Should pass all six BF16 scenarios including backward when CpuBlasBackend runs with Enzyme and without Reactant" begin
                # Given: the CPU backend with Enzyme; it does not need a GPU runtime.
                backend = Kamerton.cpu_blas_backend()
                caps = Base.invokelatest(Kamerton.backend_capabilities, backend)

                # When: all 15 BF16 graph phases (forward + backward), 13 optimizer applies, and 2 negative controls run
                suite = Base.invokelatest(
                    run_calibrated_bf16_suite,
                    backend;
                    include_backward = true,
                )
                cached_suite = Base.invokelatest(
                    run_calibrated_bf16_suite,
                    backend;
                    include_backward = true,
                    use_cache = true,
                )

                # Then: all 801 roles match exact TOL-001 counts for both uncached and cached routes without vendor runtimes
                totals = assert_six_scenario_totals(suite)
                cached_totals = assert_six_scenario_totals(cached_suite)
                @test caps.backend_kind === :cpu_blas
                @test caps.blas_threads_basis in (
                    "runtime_pin",
                    "sysfs_physical_cores",
                    "procfs_allowed_logical_cpus",
                    "floor_2_sysfs_physical_cores",
                    "floor_2_procfs_allowed_logical_cpus",
                )
                @test totals.refused_q8_count == 0
                @test totals.total_roles == 801
                @test cached_totals.refused_q8_count == 0
                @test cached_totals.total_roles == 801
                Base.invokelatest(assert_compute_cached_backward_parity, backend)
                Base.invokelatest(assert_compute_cached_backward_controls, backend)
                @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
            end

            @testset "Should match the stored backward answers when OpenBLAS loads a host-produced cache [$roster/$phase]" for (
                roster,
                phase,
            ) in (
                ("1a", "phase01"),
                ("1b", "phase01"),
            )
                # Given: authentic calibrated BF16 fixtures (MSE with bias and Softmax CE without bias)
                backend = Kamerton.cpu_blas_backend()
                fwd_fixture = calibrated_graph_fixture(
                    roster,
                    phase,
                    "forward";
                    numeric_mode = "bf16",
                )
                bwd_fixture = calibrated_graph_fixture(
                    roster,
                    phase,
                    "backward";
                    numeric_mode = "bf16",
                )
                cfg, sources = _suite_load_graph_sources(fwd_fixture, backend)
                model = cfg.model_configuration
                params =
                    Kamerton.compute_parameters_from_registry(model, sources.parameters)
                input_bf16 = _suite_matrix_from_view(sources.input, Core.BFloat16)
                # When: the host test backend produces a cache; the OpenBLAS route consumes that cache.
                host_forward = Kamerton.compute_graph_forward_with_cache(
                    Kamerton.cpu_blas_backend(),
                    params,
                    input_bf16,
                    Float32(model.rms_epsilon),
                )
                host_records = Kamerton.compute_activation_cache_records(
                    host_forward.cache;
                    params,
                    include_aliases = true,
                )
                compute_fwd = Base.invokelatest(
                    Kamerton.compute_graph_forward_with_cache,
                    backend,
                    params,
                    input_bf16,
                    Float32(model.rms_epsilon),
                )
                compute_host_records = Kamerton.compute_activation_cache_records(
                    compute_fwd.cache;
                    params,
                    include_aliases = true,
                )
                restored_from_host = Kamerton.compute_restore_activation_cache(
                    cfg,
                    host_records;
                    params,
                    include_aliases = true,
                )
                target_dev, loss_kind =
                    _suite_prepare_target(backend, model, sources.target)
                compute_bwd = Base.invokelatest(
                    Kamerton.compute_graph_backward_from_cache,
                    backend,
                    params,
                    restored_from_host,
                    target_dev,
                    loss_kind,
                )
                fwd_records = _suite_collect_forward_records(backend, compute_fwd)
                bwd_records, grad_records =
                    _suite_collect_backward_records(backend, model, compute_bwd)
                obs_bwd = calibrated_graph_observation(
                    bwd_fixture,
                    (;
                        records = fwd_records,
                        backward_records = bwd_records,
                        gradient_records = grad_records,
                    ),
                )
                judged = only(
                    calibrated_graph_judge((
                        calibrated_graph_phase_input(bwd_fixture, obs_bwd),
                    )),
                )
                exp_bwd_names = Set(
                    record.name for record in calibrated_graph_fixture_records(bwd_fixture)
                )

                # Then: the wire inventory matches its own contract, and the independent canonical judge checks the gradients.
                @test Tuple((r.name, r.dtype, r.shape) for r in compute_host_records) ==
                      Kamerton._runner_graph_cache_plan(cfg)
                @test Tuple((r.name, r.dtype, r.shape) for r in host_records) ==
                      Kamerton._runner_graph_cache_plan(cfg)
                pass_n, gap_n, fail_n, total_n = tally_calibrated_phase_verdicts(
                    judged,
                    exp_bwd_names,
                    "stored_name",
                    :graph,
                )
                @test pass_n > 0 && fail_n == 0 && total_n == length(exp_bwd_names)
                @test pass_n + gap_n == total_n
            end

            @testset "Should capture exact output, gated, layer gradients, and per-sample losses when CPU Enzyme cached backward runs [$loss_kind]" for loss_kind in
                                                                                                                                                        (
                Val(:mse),
                Val(:softmax_cross_entropy),
            )
                # Given: an exact dyadic 2-block model with batch size 2 on CpuBlasBackend across both BF16 and FP32
                backend = Kamerton.cpu_blas_backend()
                is_mse = loss_kind isa Val{:mse}

                # When: cached forward runs followed by cached backward with capture=Val(false) and capture=Val(true)
                for Storage in (Core.BFloat16, Float32)
                    model, params, input, target =
                        _exact_dyadic_parity_fixture(Storage, is_mse, loss_kind)
                    fwd = Kamerton.compute_graph_forward_with_cache(
                        backend,
                        params,
                        input,
                        Float32(model.rms_epsilon),
                    )
                    plain = Kamerton._compute_enzyme_cached_backward(
                        backend,
                        params,
                        fwd.cache,
                        target,
                        loss_kind,
                    )
                    captured = Kamerton._compute_enzyme_cached_backward(
                        backend,
                        params,
                        fwd.cache,
                        target,
                        loss_kind;
                        capture = Val(true),
                    )
                    d_fn_ref, _ = ENZYME_EXTENSION._compute_enzyme_stage_linear_vjp(
                        backend,
                        fwd.cache.final_normalization.normalized,
                        params.output_weight,
                        captured.output_gradient,
                    )

                    # Then: capture preserves plain outputs bit-for-bit and emits exact shapes, dtypes, and stage gradients
                    @test propertynames(plain) == (:loss, :input_gradient, :param_gradients)
                    @test captured.loss === plain.loss
                    @test captured.input_gradient == plain.input_gradient
                    @test captured.param_gradients.input_weight ==
                          plain.param_gradients.input_weight
                    @test captured.param_gradients.output_weight ==
                          plain.param_gradients.output_weight
                    @test captured.per_sample_losses isa Vector{Float32}
                    @test length(captured.per_sample_losses) == 2
                    @test all(isfinite, captured.per_sample_losses)
                    @test sum(captured.per_sample_losses) / 2.0f0 === captured.loss
                    @test captured.output_gradient isa Matrix{Storage}
                    @test size(captured.output_gradient) == (2, 2)
                    @test Kamerton.compute_all_finite(captured.output_gradient)
                    @test length(captured.gated_activation_gradients) == 2
                    @test all(
                        g ->
                            g isa Matrix{Storage} &&
                            size(g) == (2, 2) &&
                            Kamerton.compute_all_finite(g),
                        captured.gated_activation_gradients,
                    )
                    @test length(captured.layer_activation_gradients) == 3
                    @test all(
                        g ->
                            g isa Matrix{Storage} &&
                            size(g) == (2, 4) &&
                            Kamerton.compute_all_finite(g),
                        captured.layer_activation_gradients,
                    )
                    @test captured.layer_activation_gradients[3] == d_fn_ref
                end
            end

            include("training/compute_enzyme_vjp_rules_tests.jl")
            include("training/compute_cached_ops_and_reuse_tests.jl")
            include("training/compute_native_adamw_tests.jl")
        end

        # Then: the Reactant extension and package remain absent
        @testset "Should keep Reactant absent when six-scenario CPU Enzyme runs complete" begin
            # Given: the completed six-scenario plain-CPU forward, backward, and optimizer suites
            enzyme_extension = Base.get_extension(Kamerton, :KamertonEnzymeExt)

            # When: loaded modules and Kamerton symbols are audited at exit
            loaded_names = Set(key.name for key in keys(Base.loaded_modules))

            # Then: the Reactant extension and package remain absent
            @test enzyme_extension !== nothing
            @test Base.get_extension(Kamerton, :KamertonReactantExt) === nothing
            @test !("Reactant" in loaded_names)
            @test parentmodule(Kamerton._RunnerForwardExecutor) === Kamerton
        end
    end
end
