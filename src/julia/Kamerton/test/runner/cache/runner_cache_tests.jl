@testset "Should admit only supported cache schemas when metadata is decoded [$case_id]" for (
    case_id,
    schema,
    admitted,
) in (
    ("openblas", "kamerton.julia_host_cache/v1", true),
    ("reactant", "kamerton.julia_reactant_cache/v1", true),
    ("unknown", "kamerton.unrecognized_cache/v1", false),
    ("unsupported-version", "kamerton.julia_host_cache/v2", false),
)
    # Given: a canonical closed metadata row with exact digest fields and a selected schema.
    core = Kamerton
    payload = core._canonical_json(
        Dict(
            "schema" => schema,
            "configuration" => nothing,
            "parameter_generation_id" => repeat("0", 64),
            "parameter_fingerprint_sha256" => repeat("0", 64),
            "batch_identity" => "cache_contract",
            "integrity_digest" => repeat("0", 64),
        ),
    )
    row = TensorRecord(
        name = "metadata",
        dtype = core.UINT8,
        shape = (UInt64(length(payload)),),
        payload = payload,
    )
    # When: the actual shared cache decoder reads the native format identity.
    observed = captured_test_failure(() -> core._runner_decode_cache_metadata(row))
    # Then: the current schema passes and the unknown spelling is rejected.
    if admitted
        @test observed === nothing
        @test core._runner_decode_cache_metadata(row)["schema"] == schema
    else
        @test observed isa RunnerError
        @test observed.code === :invalid_cache_encoding
        @test observed.message == "cache native format version is unsupported"
    end
end

@testset "Should refuse when an OpenBLAS or Reactant loss lacks its target [$native, $cache]" for native in
                                                                                                  (
        false,
        true,
    ),
    cache in (false, true)

    core = Kamerton
    # Given: a configured-loss request with prediction only, optionally retaining cache.
    _, base, _, inputs = runner_forward_fixture(bf16 = true)
    configuration = configuration_identity_replace(
        base;
        execution = native ? train_step_execution("2a", "bf16"; backend = :reactant) :
                    base.execution_configuration,
        workload = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :mean_squared_error,
        ),
    )
    outputs = (
        backward_declaration("output", "out/output.tensorpack"),
        (
            cache ?
            (backward_declaration("activation_cache", "out/cache.tensorpack"),) : ()
        )...,
    )
    request = cache_request("forward", configuration, inputs, outputs)
    calls = Ref(0)
    executor =
        native ?
        KamertonReactantHost._RunnerReactantExecutor(
            (args...) -> (calls[] += 1; error("must not execute")),
        ) : Kamerton._RunnerForwardExecutor()
    # When: the shared admission path runs with a guarded native port.
    result = core._execute_runner_request(executor, request, inputs)
    # Then: the configuration reason is stable and no native work occurs.
    @test result.exit_code == 2 && isempty(result.outputs)
    @test calls[] == 0
    @test backward_members(backward_report(result)["error"])["reason_code"] ==
          "invalid_configuration"
end

"""Rebind transport and inventory consistently so corrupt native stores reach their decoder."""
function cache_rebind(forward, cache, configuration, records, metadata; producer = nothing)
    core = Kamerton
    replacement = RunnerArtifactPayload(
        backward_declaration("activation_cache", "relocated/cache.tensorpack"),
        core._runner_cache_pack(records, metadata),
    )
    report = backward_report(forward)
    provenance = backward_members(report["provenance"])
    original = backward_members(only(provenance["snapshots"]))
    snapshot = core._runner_cache_snapshot(
        configuration,
        metadata,
        replacement,
        only(original["input_artifact_identities"]),
        something(producer, original["producer_identity"]),
        core._runner_consumed_versions(),
    )
    provenance["snapshots"] = Any[snapshot]
    report["provenance"] = provenance
    report["outputs"] = Any[
        backward_members(row)["name"] == "activation_cache" ?
        core._runner_forward_artifact_document(replacement.reference) : row for
        row in report["outputs"]
    ]
    producer = RunnerArtifactPayload(
        backward_declaration(
            "activation_cache_report",
            "relocated/forward.json",
            BACKWARD_PROTOCOL_JSON,
        ),
        core._canonical_json(report),
    )
    return replacement, producer
end

@testset "Should reject corrupt persisted cache stores before numerical consumption [$bf16] when the ordinary cache consumer authenticates persisted stores" for bf16 in
                                                                                                                                                                 (
    false,
    true,
)
    # Given: the current forward generation and retained-cache declarations.
    core = Kamerton
    cache_output = backward_declaration("activation_cache", "out/cache.tensorpack")
    request, configuration, _, inputs = runner_forward_fixture(;
        loss = :mean_squared_error,
        bf16,
        batch_size = 2,
        block_count = 2,
        extra_outputs = (cache_output,),
    )
    forward = runner_backward_execute(request, inputs)
    # When: the ordinary reverse consumer authenticates the persisted cache
    # Then: reject corrupt persisted cache stores before numerical consumption [$bf16]
    @test forward.exit_code == 0
    if forward.exit_code == 0
        cache = only(
            output for
            output in forward.outputs if output.reference.name == "activation_cache"
        )
        decoded = core._runner_cache_decode(cache)
        artifacts = Dict(input.reference.name => input for input in inputs)
        declarations = (
            backward_declaration("backward_output", "out/backward.tensorpack"),
            backward_declaration("gradient_snapshot", "out/gradient.tensorpack"),
        )
        @testset "Should refuse the altered cache [$label] when retained inventory authentication runs" for (
            label,
            records,
            metadata,
            expected_exit,
        ) in (
            ("missing", decoded.records[2:end], decoded.metadata, 4),
            (
                "extra",
                (
                    decoded.records...,
                    TensorRecord(
                        name = "extra",
                        dtype = core.FP32,
                        shape = (),
                        payload = zeros(UInt8, 4),
                    ),
                ),
                decoded.metadata,
                4,
            ),
            (
                "dtype",
                Tuple(
                    row.name == "input" ?
                    TensorRecord(
                        name = "input",
                        dtype = core.UINT8,
                        shape = row.shape,
                        payload = zeros(UInt8, prod(row.shape)),
                    ) : row for row in decoded.records
                ),
                decoded.metadata,
                4,
            ),
            (
                "shape",
                Tuple(
                    row.name == "input" ?
                    TensorRecord(
                        name = row.name,
                        dtype = row.dtype,
                        shape = (UInt64(prod(row.shape)),),
                        payload = core._payload_bytes(row),
                    ) : row for row in decoded.records
                ),
                decoded.metadata,
                4,
            ),
            (
                "integrity",
                decoded.records,
                merge(decoded.metadata, Dict("integrity_digest" => "f"^64)),
                2,
            ),
            (
                "fingerprint",
                decoded.records,
                merge(decoded.metadata, Dict("parameter_fingerprint_sha256" => "f"^64)),
                2,
            ),
        )
            # Given: this independently altered cache inventory or identity field.
            changed, report = cache_rebind(forward, cache, configuration, records, metadata)
            consumed = (changed, report, artifacts["parameters"], artifacts["target"])
            # When: ordinary backward authenticates the retained cache artifacts.
            result = runner_backward_execute(
                cache_request("backward-from-cache", configuration, consumed, declarations),
                consumed,
            )
            # Then: the typed refusal publishes no numerical output.
            @test result.exit_code == expected_exit
            @test isempty(result.outputs)
            @test !occursin("consumed its restored", result.report_bytes)
        end
        relocated = RunnerArtifactPayload(
            backward_declaration("activation_cache", "elsewhere/cache.tensorpack"),
            core._runner_bytes(cache.bytes),
        )
        consumed = (
            relocated,
            cache_report_artifact(forward),
            artifacts["parameters"],
            artifacts["target"],
        )
        restored = runner_backward_execute(
            cache_request("backward-from-cache", configuration, consumed, declarations),
            consumed,
        )
        @test restored.exit_code == 0
        # A different source/build may not execute another producer's private cache codec.
        stale = runner_backward_execute(
            cache_request("backward-from-cache", configuration, consumed, declarations),
            consumed;
            environment = backward_source_environment("a"^40, "b"^40),
        )
        @test stale.exit_code == 2 && isempty(stale.outputs)
        malformed, malformed_report = cache_rebind(
            forward,
            cache,
            configuration,
            decoded.records,
            decoded.metadata;
            producer = Dict("implementation" => "not a complete producer"),
        )
        dump_configuration =
            configuration_identity_replace(configuration; workload = nothing)
        dump_sources = (malformed, malformed_report)
        rejected_dump = runner_backward_execute(
            cache_request(
                "dump-activations",
                dump_configuration,
                dump_sources,
                (cache_output,),
            ),
            dump_sources,
        )
        @test rejected_dump.exit_code == 4 && isempty(rejected_dump.outputs)
        @testset "Should refuse malformed cache metadata [$case_id] when the authenticated payload is decoded" for (
            case_id,
            bad,
        ) in (
            ("batch-identity-type", merge(decoded.metadata, Dict("batch_identity" => 1))),
            (
                "schema-version",
                merge(decoded.metadata, Dict("schema" => "kamerton.julia_host_cache/v2")),
            ),
            (
                "configuration-shape",
                merge(
                    decoded.metadata,
                    Dict("configuration" => Dict("not_configuration" => true)),
                ),
            ),
        )
            # Given: one authenticated cache with an independently malformed metadata field.
            artifact = RunnerArtifactPayload(
                cache_output,
                core._runner_cache_pack(decoded.records, bad),
            )
            # When: the same ordinary decoder authenticates the malformed cache.
            error = captured_test_failure() do
                core._runner_cache_decode(artifact)
            end
            # Then: a stable typed refusal identifies the invalid encoding.
            @test error isa RunnerError && error.code === :invalid_cache_encoding
        end
        # Finite input passes admission, but its squared error overflows during
        # actual backward. Only this invocation's freshly restored authority dies.
        overflowing =
            native_phase_artifact(fill(1.0f30, 4), (UInt64(2), UInt64(2)); role = "target")
        failed_sources =
            (cache, cache_report_artifact(forward), artifacts["parameters"], overflowing)
        failed = runner_backward_execute(
            cache_request(
                "backward-from-cache",
                configuration,
                failed_sources,
                declarations,
            ),
            failed_sources,
        )
        @test failed.exit_code == 3 && isempty(failed.outputs)
        @test backward_members(backward_report(failed)["error"])["reason_code"] ==
              "non_finite"
        @test occursin("consumed its restored cache authority", failed.report_bytes)
        @test runner_backward_execute(
            cache_request("backward-from-cache", configuration, consumed, declarations),
            consumed,
        ).exit_code == 0
        @test cache.bytes == only(
            output for
            output in forward.outputs if output.reference.name == "activation_cache"
        ).bytes
    end
end

@testset "Should share cache label checks and retained inventory when caches restore" begin
    # Given: a device cache plan, synthetic allocations, and authenticated parameters.
    core = Kamerton
    _, base, parameters, _ = runner_forward_fixture(bf16 = true)
    configuration = configuration_identity_replace(
        base;
        workload = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :mean_squared_error,
        ),
    )
    plan = core._runner_device_cache_plan(configuration)
    allocations = Dict{String,Any}(
        "input" => :input,
        "input_projection" => :input_projection,
        "final_normalization.mean_square" => :final_mean_square,
        "final_normalization.inverse_root_mean_square" =>
            :final_inverse_root_mean_square,
        "final_normalization.normalized" => :final_normalized,
        "output" => :output,
    )
    records = core._runner_retained_device_cache_records(
        plan,
        allocations,
        (
            (
                (name, Symbol(name, "_", block)) for
                name in core._RUNNER_CACHE_BLOCK_INTERMEDIATES
            ) for block = 1:Int(configuration.model_configuration.block_count)
        ),
        (name, _, shape) -> TensorRecord(
            name = name,
            dtype = endswith(name, "mean_square") ? core.FP32 : core.BF16,
            shape = UInt64.(shape),
            payload = zeros(
                UInt8,
                Int(prod(shape)) * (endswith(name, "mean_square") ? 4 : 2),
            ),
        ),
    )
    owned_runtime = (
        cache_plan = () -> plan,
        cache_metadata = (supplied, batch, digest, schema) ->
            core._runner_cache_metadata(configuration, supplied, batch, digest, schema),
        cache_views = (rows, expected) ->
            core._runner_cache_tensor_views(configuration, rows; expected),
        failure = core._runner_native_error,
        producer_mismatch = core._runner_producer_mismatch,
    )
    # When: the shared retained-cache packager and restore label checks execute.
    packaged = core._runner_retained_device_cache_products(
        parameters,
        records,
        owned_runtime;
        schema = "kamerton.julia_reactant_cache/v1",
    )
    producer = withenv(
        core._RUNNER_SOURCE_TREE_VARIABLE => "a"^40,
        core._RUNNER_SOURCE_COMMIT_VARIABLE => nothing,
    ) do
        core._runner_cache_producer_for_route(:host, ())
    end
    authority = (; packaged.records, packaged.metadata, producer)
    views = core._runner_restore_device_cache_views(
        authority,
        owned_runtime;
        schema = "kamerton.julia_reactant_cache/v1",
        digest_message = "retained digest differs",
    )
    uploaded = core._runner_upload_device_cache_views(views, identity, _ -> nothing)
    # Then: valid labels restore every store, and foreign schema, digest, or producer fails.
    @test length(uploaded) == length(plan)
    @test core._runner_require_cache_producer_match(
        authority,
        producer,
        "producer mismatch",
    ) === nothing
    wrong_schema = captured_test_failure() do
        core._runner_restore_device_cache_views(
            authority,
            owned_runtime;
            schema = "kamerton.julia_host_cache/v1",
            digest_message = "retained digest differs",
        )
    end
    @test wrong_schema isa RunnerError && wrong_schema.code === :invalid_cache_encoding
    wrong_digest = captured_test_failure() do
        core._runner_restore_device_cache_views(
            merge(
                authority,
                (; metadata = merge(packaged.metadata, Dict("integrity_digest" => "0"^64))),
            ),
            owned_runtime;
            schema = "kamerton.julia_reactant_cache/v1",
            digest_message = "retained digest differs",
        )
    end
    @test wrong_digest isa RunnerError &&
          occursin("retained digest differs", wrong_digest.message)
    wrong_producer = captured_test_failure() do
        core._runner_require_cache_producer_match(
            authority,
            Dict("route" => "another-producer"),
            "producer mismatch",
        )
    end
    @test wrong_producer isa RunnerError &&
          occursin("producer mismatch", wrong_producer.message)
end
