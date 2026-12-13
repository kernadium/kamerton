"""An independently recreated ordinary CPU cache for each cache behavior."""
function openblas_cache_fixture()
    cache_output = backward_declaration("activation_cache", "out/cache.tensorpack")
    _, configuration, _, inputs = runner_forward_fixture(;
        loss = :mean_squared_error,
        bf16 = true,
        extra_outputs = (cache_output,),
    )
    request = cache_request(
        "forward",
        configuration,
        inputs,
        (
            backward_declaration("output", "out/output.tensorpack"),
            backward_declaration("loss", "out/loss.tensorpack"),
            cache_output,
        ),
    )
    forward = runner_backward_execute(request, inputs)
    forward.exit_code == 0 || error("ordinary CPU cache fixture failed")
    cache = only(
        output for output in forward.outputs if output.reference.name == "activation_cache"
    )
    decoded = Kamerton._runner_cache_decode(cache)
    parameters = Kamerton._runner_forward_parameters(configuration, inputs[1])
    return (; configuration, inputs, forward, cache, decoded, parameters)
end

@testset "Should restore the declared CPU stores when an authenticated cache is decoded" begin
    # Given: an independently recreated ordinary pinned-BLAS cache.
    fixture = openblas_cache_fixture()
    # When: the ordinary host cache consumer restores authenticated retained stores.
    restored = Kamerton._runner_host_cache_state(
        Kamerton._RunnerForwardExecutor(),
        fixture.configuration,
        fixture.parameters,
        fixture.decoded.records,
        fixture.decoded.metadata,
    )
    # Then: the public graph result retains the exact declared output shape.
    @test restored.views["output"].shape_dimensions == (UInt64(1), UInt64(2))
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should refuse an unregistered provider when authenticated CPU cache stores are reused" begin
    # Given: an ordinary cache and a declaration naming an unregistered provider.
    fixture = openblas_cache_fixture()
    original = fixture.configuration.execution_configuration
    changed_execution = ExecutionConfiguration(
        engine_id = original.engine_id,
        backend_id = "unregistered_cpu",
        provider_id = "unregistered_provider",
        configuration_id = original.configuration_id,
        target_id = original.target_id,
        device_id = original.device_id,
        master_dtype = original.master_dtype,
        compute_dtype = original.compute_dtype,
        accumulation_dtype = original.accumulation_dtype,
        storage_dtype = original.storage_dtype,
        materialization_permission = original.materialization_permission,
    )
    changed =
        configuration_identity_replace(fixture.configuration; execution = changed_execution)
    # When: the ordinary cache consumer admits that altered execution declaration.
    failure = captured_test_failure(
        () -> Kamerton._runner_host_cache_state(
            Kamerton._RunnerForwardExecutor(),
            changed,
            fixture.parameters,
            fixture.decoded.records,
            fixture.decoded.metadata,
        ),
    )
    # Then: retained bytes cannot select another implementation.
    @test failure isa CapabilityRefused
    @test failure.message == "native_host_phase_requires_declared_cpu_execution"
end

@testset "Should repeat retained CPU reverse stores when two independent cache consumers run" begin
    # Given: the same authenticated immutable cache artifacts and ordinary reverse declaration.
    fixture = openblas_cache_fixture()
    consumed = (
        fixture.cache,
        cache_report_artifact(fixture.forward),
        fixture.inputs[1],
        fixture.inputs[3],
    )
    outputs = (
        backward_declaration("backward_output", "out/backward.tensorpack"),
        backward_declaration("gradient_snapshot", "out/gradient.tensorpack"),
    )
    request = cache_request("backward-from-cache", fixture.configuration, consumed, outputs)
    # When: two independent consumers execute the actual reverse route.
    first_result = runner_backward_execute(request, consumed)
    second_result = runner_backward_execute(request, consumed)
    # Then: both succeed with identical published stores and no device substitution.
    @test first_result.exit_code == 0 && second_result.exit_code == 0
    @test first_result.outputs == second_result.outputs
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should reject route substitution when CPU execution fields disagree [$case_id]" for (
    case_id,
    backend,
    provider,
) in (
    ("unknown-backend-and-provider", "unregistered_cpu", "unregistered_provider"),
    ("blas-with-unknown-provider", "cpu_blas", "unregistered_provider"),
    ("unknown-backend-with-blas-provider", "unregistered_cpu", "julia_project_owned_blas"),
)
    # Given: an otherwise valid CPU declaration with one incompatible route field.
    execution = ExecutionConfiguration(
        engine_id = "julia",
        backend_id = backend,
        provider_id = provider,
        configuration_id = "port_fixture",
        target_id = "native",
        device_id = "cpu",
        master_dtype = :fp32,
        compute_dtype = :bf16,
        accumulation_dtype = :fp32,
        storage_dtype = :bf16,
        materialization_permission = "none",
    )
    # When: the finite execution table authenticates the only implementation.
    error = captured_test_failure(() -> Kamerton._runner_require_host_execution(execution))
    # Then: no provider correction or fallback makes the request executable.
    @test error isa CapabilityRefused
    @test error.message == "native_host_phase_requires_declared_cpu_execution"
end

# Persisted-store replay is an ordinary pinned-BLAS cache concern.
@testset "Should restore and republish native cache without rerunning forward [$bf16,$loss,$with_loss] when the ordinary cache consumer authenticates persisted stores" for bf16 in
                                                                                                                                                                            (
        false,
        true,
    ),
    loss in (:mean_squared_error, :softmax_cross_entropy),
    with_loss in (false, true)

    # Given: the current forward generation and retained-cache declarations.
    cache_output = backward_declaration("activation_cache", "out/cache.tensorpack")
    forward_request, configuration, _, original_inputs = runner_forward_fixture(;
        loss,
        bf16,
        batch_size = 2,
        block_count = 2,
        extra_outputs = (cache_output,),
    )
    inputs =
        with_loss ? original_inputs :
        Tuple(input for input in original_inputs if input.reference.name != "target")
    outputs =
        with_loss ? forward_request.expected_outputs :
        Tuple(
            output for output in forward_request.expected_outputs if output.name != "loss"
        )
    forward_request = cache_request("forward", configuration, inputs, outputs)
    forward = runner_backward_execute(forward_request, inputs)
    if !with_loss
        # Cache retention does not waive configured-loss pairing.
        # When: the ordinary reverse consumer authenticates the persisted cache
        # Then: restore and republish native cache without rerunning forward [$bf16,$loss,$with_loss]
        @test forward.exit_code == 2 && isempty(forward.outputs)
        continue
    end
    @test forward.exit_code == 0
    if forward.exit_code == 0
        cache = only(
            output for
            output in forward.outputs if output.reference.name == "activation_cache"
        )
        before = cache.bytes
        report = cache_report_artifact(forward)
        snapshot =
            only(backward_members(backward_report(forward)["provenance"])["snapshots"])
        @test backward_members(snapshot)["target_artifact_identity"] === nothing
        byte_count = cache.reference.byte_count
        records = read_tensor_pack(
            Kamerton._runner_bytes(cache.bytes);
            expected_sha256 = cache.reference.sha256,
            resource_budget = TensorPackResourceBudget(
                maximum_file_byte_count = byte_count,
                maximum_tensor_count = byte_count,
                maximum_total_payload_byte_count = byte_count,
            ),
        )
        @test only(row for row in records if row.name == "input").dtype ===
              (bf16 ? Kamerton.BF16 : Kamerton.FP32)
        sources = Dict(input.reference.name => input for input in original_inputs)
        consumed = (cache, report, sources["parameters"], sources["target"])
        declarations = (
            backward_declaration("backward_output", "out/backward.tensorpack"),
            backward_declaration("gradient_snapshot", "out/gradient.tensorpack"),
        )
        request =
            cache_request("backward-from-cache", configuration, consumed, declarations)
        result = runner_backward_execute(request, consumed)
        @testset "Should repeat reverse stores when an authenticated CPU cache is replayed" begin
            # Given: persisted stores and the unchanged parameters and target.
            # When: reverse executes from cache and from the original inputs.
            # Then: outputs and repeat reports agree while retained cache bytes stay unchanged.
            @test result.exit_code == 0
            plain_request =
                cache_request("backward", configuration, original_inputs, declarations)
            plain = runner_backward_execute(plain_request, original_inputs)
            @test Tuple(output.bytes for output in result.outputs) ==
                  Tuple(output.bytes for output in plain.outputs)
            @test runner_backward_execute(request, consumed).report_bytes ==
                  result.report_bytes
            @test cache.bytes == before
        end
        dump_configuration =
            configuration_identity_replace(configuration; workload = nothing)
        dump_request = cache_request(
            "dump-activations",
            dump_configuration,
            (cache, report),
            (cache_output,),
        )
        dumped = runner_backward_execute(dump_request, (cache, report))
        @test dumped.exit_code == 0
        @test only(dumped.outputs).bytes == before
        @test Kamerton._canonical_json(
            only(backward_members(backward_report(dumped)["provenance"])["snapshots"]),
        ) == Kamerton._canonical_json(snapshot)
        # The dump report cannot become a new producer, even for identical bytes.
        recursive = (cache, cache_report_artifact(dumped))
        rejected = runner_backward_execute(
            cache_request(
                "dump-activations",
                dump_configuration,
                recursive,
                (cache_output,),
            ),
            recursive,
        )
        @test rejected.exit_code == 2 && isempty(rejected.outputs)
    else
        @info "cache forward failure" forward.report_bytes
    end
end
