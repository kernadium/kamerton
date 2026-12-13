const REACTANT_CAPABILITY_SOURCE = (
    "KAMERTON_SOURCE_COMMIT" => "0123456789abcdef0123456789abcdef01234567",
    "KAMERTON_SOURCE_TREE" => "89abcdef0123456789abcdef0123456789abcdef",
)

reactant_capability_json(bytes) = Kamerton._parse_json(Vector{UInt8}(bytes))
reactant_capability_members(object) = Dict(object.members)

function capability_reactant_held_rows(authority, words)
    core = Kamerton
    return (;
        dtype_words = words,
        dtype_predicates = [
            Dict{String,Any}(
                "dtype" => dtype,
                "type_present" => words[index] == core._RUNNER_DTYPE_PROBE_EXPECTED[index],
                "library_accelerated" => "not_claimed",
                "native_matrix_core_on_this_device" => "not_claimed",
            ) for (index, dtype) in enumerate(core._RUNNER_CAPABILITY_DTYPES)
        ],
        provider_predicates = [
            Dict(
                "predicate_id" => row.predicate_id,
                "predicate_value" =>
                    row.predicate_kind == core._RUNNER_TARGET_IDENTITY_KIND,
            ) for row in core._runner_provider_registrations(authority)
        ],
        topology_queries = [
            Dict(
                "fact_id" => fact,
                "query_result" => "not_exposed",
                "runtime_property" => "synthetic_host_control",
                "reason_code" => "runtime_query_not_exposed",
            ) for fact in core._RUNNER_TOPOLOGY_SLOT_IDS
        ],
        matmul_probes = [
            Dict{String,Any}(
                "dtype" => dtype,
                "executed" => true,
                "hlo_modules" => ["SYNTHETIC unrecognized matmul lowering"],
                "vendor_custom_call_targets" => String[],
                "library_accelerated" => "not_claimed",
            ) for dtype in core._RUNNER_CAPABILITY_DTYPES
        ],
    )
end

function capability_reactant_held_observation(authority, words)
    core = Kamerton
    host = KamertonReactantHost
    target_join = if authority.target_scheme == core._RUNNER_HOST_TARGET_SCHEME
        cpu_runtime_path = synthetic_reactant_cpu_runtime_path()
        host._runner_reactant_cpu_target_record(
            host._runner_reactant_cpu_target_join(0, "cpu", cpu_runtime_path),
            repeat("c", 64),
        )
    else
        Dict{String,Any}(
            "pjrt_local_hardware_id" => "0",
            "hip_device_ordinal" => "0",
            "target_value" => "gfx1151",
            "runtime_version" => "70000",
            "runtime_path" => host._reactant_rocm_deployment().hip_runtime,
            "runtime_sha256" => repeat("a", 64),
            "shim_path" => "build/reactant-hip-target/libkamerton_reactant_hip_target.so",
            "shim_sha256" => repeat("b", 64),
        )
    end
    return merge(
        (;
            target_value = authority.target_identity.value,
            runtime_identity = "synthetic Reactant held-observation control",
            target_join,
            witnesses = Tuple(
                core._StrictMathWitness(row.id, row.word, row.word, true) for
                row in host._runner_reactant_witness_expectations()
            ),
        ),
        capability_reactant_held_rows(authority, words),
    )
end

@testset "Should join ordinary refusal to the witnessed capability row when Reactant holds a conversion result [$device-$failed]" for device in
                                                                                                                                      (
        "cpu",
        "gfx1151",
    ),
    failed in (false, true)
    # Given: synthetic held evidence for the real declared route, not a physical measurement.
    core = Kamerton
    host = KamertonReactantHost
    execution = runner_declared_execution("julia", device; backend = "reactant_xla")
    query = capability_request(execution)
    scheme = core._runner_capability_route_scheme(execution)
    authority = RunnerCapabilityAuthority(
        execution;
        target_identity_scheme = scheme,
        target_identity_value = device == "cpu" ? core._runner_host_target_value() : device,
        producer_identity_sha256 = repeat("a", 64),
        producer_argv = ("synthetic-held-control",),
    )
    words = (failed ? UInt64(0x3fc1) : UInt64(0x3fc0), UInt64(0x3fc00000))
    withenv("ROCM_PATH" => synthetic_reactant_rocm_environment()["ROCM_PATH"]) do
        observation = capability_reactant_held_observation(authority, words)
        evidence =
            host._runner_reactant_capability_evidence(execution, authority, observation)
        advertised = core._runner_capability_success(query, authority, evidence)
        report = reactant_capability_members(
            reactant_capability_json(codeunits(advertised.result.report_bytes)),
        )
        rows = reactant_capability_members.(
            reactant_capability_members(report["capabilities"])["predicate_rows"],
        )
        predicate =
            only(filter(row -> endswith(row["predicate_id"], ".bf16.type_present"), rows))
        # When: the actual ordinary held-observation admission consumes those same facts.
        request = capability_request(execution; verb = "forward")
        lightweight = (;
            observed = true,
            target_value = observation.target_value,
            target_join = observation.target_join,
            dtype_words = words,
            runtime_identity = observation.runtime_identity,
            dtype_predicates = observation.dtype_predicates,
        )
        outcome = captured_test_failure(
            () -> host._runner_require_reactant_observation(
                request,
                lightweight,
                authority,
            ),
        )
        # Then: only the evidenced false refuses, exactly joined to the successful advertisement.
        @test advertised.result.exit_code == 0 && predicate["predicate_value"] === !failed
        @test predicate["evidence_reference"] !== nothing
        if failed
            @test outcome isa core._RunnerObservedCapabilityRefusal
            refusal_report = reactant_capability_members(
                reactant_capability_json(codeunits(outcome.result.report_bytes)),
            )
            refusal = reactant_capability_members(refusal_report["refusal"])
            @test outcome.result.exit_code == refusal_report["exit_code"] == 5
            @test refusal["capability_predicate_id"] == predicate["predicate_id"] &&
                  refusal["predicate_value"] === false
            @test refusal["reason_code"] == "dtype_not_present" &&
                  refusal_report["capabilities"] === nothing
        else
            @test outcome === nothing
        end
    end
end

@testset "Should reject JSON-escaped trailing newline observed_bits when Reactant capability evidence is validated" begin
    # Given: a failed Reactant dtype probe whose JSON-encoded observed_bits carries a trailing newline
    core = Kamerton
    host = KamertonReactantHost
    execution = reactant_cpu_test_execution()
    query = capability_request(execution)
    scheme = core._runner_capability_route_scheme(execution)
    authority = RunnerCapabilityAuthority(
        execution;
        target_identity_scheme = scheme,
        target_identity_value = core._runner_host_target_value(),
        producer_identity_sha256 = repeat("a", 64),
        producer_argv = ("synthetic-newline-control",),
    )
    words = (UInt64(0x3fc1), UInt64(0x3fc00000))
    withenv("ROCM_PATH" => synthetic_reactant_rocm_environment()["ROCM_PATH"]) do
        observation = capability_reactant_held_observation(authority, words)
        evidence =
            host._runner_reactant_capability_evidence(execution, authority, observation)
        evidence["dtype_probes"][1]["observed_bits"] = "0123456789abcdef\n"
        evidence["assessment_identity"] = bytes2hex(
            core.sha256(
                core._canonical_json(
                    Dict(
                        name => value for
                        (name, value) in evidence if name != "assessment_identity"
                    ),
                ),
            ),
        )
        encoded_json = String(core._canonical_json(evidence))

        # When: the Reactant capability publisher validates the JSON-decoded evidence bytes
        error = captured_test_failure(
            () -> core._runner_capability_success(query, authority, evidence),
        )

        # Then: malformed observed_bits is rejected as invalid evidence, never a failed probe
        @test occursin("\"0123456789abcdef\\n\"", encoded_json)
        @test error isa RunnerError
        @test error.code === :invalid_result
        @test occursin(
            "probe observed_bits is not canonical 64-bit lowercase hex",
            error.message,
        )
    end
end

@testset "Should continue ordinary admission when held dtype presence is not claimed" begin
    # Given: a missing-proof policy row, not a fabricated executed conversion witness.
    core = Kamerton
    request =
        capability_request(runner_declared_execution("julia", "gfx1151"); verb = "forward")
    root = Dict(
        "dtype_predicates" => [
            reactant_capability_json(
                codeunits("{\"dtype\":\"bf16\",\"type_present\":\"not_claimed\"}"),
            ),
        ],
    )
    # When: the held-row refusal policy sees unknown rather than a boolean false.
    outcome =
        KamertonReactantHost._runner_require_observed_dtype_presence(request, nothing, root)
    # Then: no exit5 is invented; this policy control claims no successful evidence parsing.
    @test outcome === nothing
end

@testset "Should retain only proved library answers when synthetic Reactant compile artifacts are checked [$claimed-$fault]" for claimed in
                                                                                                                                 (
        false,
        true,
    ),
    fault in (
        "none",
        "native-false",
        "native-true",
        "library-forged",
        "execution-missing",
        "fp16-row",
    )
    # Given: synthetic retained compile artifacts, never an executed device qualification.
    library = claimed ? true : "not_claimed"
    modules =
        claimed ? ["SYNTHETIC custom_call_target=\"__cublas\$gemm\""] :
        ["SYNTHETIC unrecognized matmul lowering"]
    targets = claimed ? ["__cublas\$gemm"] : String[]
    rows = [
        Dict{String,Any}(
            "dtype" => dtype,
            "executed" => true,
            "hlo_modules" => modules,
            "vendor_custom_call_targets" => targets,
            "library_accelerated" => library,
        ) for dtype in ("bf16", "fp32")
    ]
    predicates = [
        Dict{String,Any}(
            "dtype" => dtype,
            "type_present" => true,
            "library_accelerated" => library,
            "native_matrix_core_on_this_device" => "not_claimed",
        ) for dtype in ("bf16", "fp32")
    ]
    fault == "native-false" && (predicates[1]["native_matrix_core_on_this_device"] = false)
    fault == "native-true" && (predicates[1]["native_matrix_core_on_this_device"] = true)
    fault == "library-forged" &&
        (rows[1]["library_accelerated"] = claimed ? "not_claimed" : false)
    fault == "execution-missing" && (rows[1]["executed"] = false)
    fault == "fp16-row" && push!(rows, merge(rows[1], Dict("dtype" => "fp16")))
    document = Dict(
        Kamerton._parse_json(
            Kamerton._canonical_json(
                Dict("matmul_probes" => rows, "dtype_predicates" => predicates),
            ),
        ).members,
    )
    # When: the normal retained-artifact validator checks its exact producer answers.
    # Then: only the exact library proof authenticates; no HLO observation claims ISA.
    if fault == "none"
        @test KamertonReactantHost._runner_validate_reactant_matmul_probes(document) ===
              nothing
    else
        @test_throws RunnerError KamertonReactantHost._runner_validate_reactant_matmul_probes(
            document,
        )
    end
end

@testset "Should admit the Reactant CPU route up to its declared environment when residency declares it implemented" begin
    # Given: the same build-owned residency declaration used by capabilities
    core = Kamerton
    cpu = only(
        row for row in core._runner_training_state_residency("julia") if
        row["resolved_execution"]["provider_id"] == "reactant_project_owned_cpu_optimizer"
    )
    # When: its full execution identity reaches ordinary route admission
    execution = core._runner_execution(
        core._parse_json(core._canonical_json(cpu["resolved_execution"])),
    )
    # Then: the CPU route is declared yet needs the Reactant environment.
    @test execution.device_id == "cpu"
    @test execution.provider_id == "reactant_project_owned_cpu_optimizer"
    @test cpu["status"] == "implemented"
    @test core._runner_declared_route(execution, :reactant_cpu)
    @test !core._runner_declared_route(execution, :reactant)
    @test_throws RunnerError "requires its declared environment environments/reactant" KamertonReactantHost._runner_admit_reactant_execution(
        execution,
    )
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should retain Reactant strict-math witness expectations when subnormals are flushed" begin
    # Given: Reactant strict-math witness expectations under normal and flushed-subnormal modes
    baseline_expectations = KamertonReactantHost._runner_reactant_witness_expectations()
    # When: expectations are rebuilt while zero-subnormals is active
    flushed_expectations = if set_zero_subnormals(true)
        try
            KamertonReactantHost._runner_reactant_witness_expectations()
        finally
            set_zero_subnormals(false)
        end
    else
        baseline_expectations
    end
    # Then: subnormal log32 and negative-subnormal sqrt32 rows retain exact expected words
    expected_by_id = Dict(row.id => row for row in flushed_expectations)
    @test flushed_expectations == baseline_expectations
    @test expected_by_id["log32.2"] ==
          (id = "log32.2", word = UInt64(0x00000000c2ce8ed0), expected_class = :finite)
    @test expected_by_id["log32.3"] ==
          (id = "log32.3", word = UInt64(0x00000000c2aeac50), expected_class = :finite)
    @test expected_by_id["sqrt32.13"] == (
        id = "sqrt32.13",
        word = Kamerton._STRICT_WITNESS_REFUSAL,
        expected_class = :refused,
    )
end

@testset "Should refuse FP16 requests before native code or parent launch when Reactant validates dtypes" begin
    # Given: FP16 requests across ordinary verbs, complete configuration fields, and the parent launcher.
    core = Kamerton
    execution = runner_declared_execution("julia", "gfx1151")
    executor = KamertonReactantHost._RunnerReactantExecutor(
        (args...) -> error("FP16 reached backend"),
    )
    parent = Core.eval(@__MODULE__, :(module $(gensym(:JuliaFP16ParentFixture)) end))
    Base.include(parent, joinpath(@__DIR__, "../../bin/julia.jl"))

    capability_output = RunnerOutputDeclaration(
        "capability_evidence",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "out/capability.json",
    )
    for field in ("compute_dtype", "storage_dtype"),
        verb in ("capabilities", "forward", "train-step", "selftest")

        document = if verb == "capabilities"
            RunnerTestSupport.request_document(
                verb = verb,
                request_id = "reactant-fp16-$field-$verb",
                configuration = Dict{String,Any}(),
                expected_outputs = (capability_output,),
            )
        else
            RunnerTestSupport.request_document(
                verb = verb,
                request_id = "reactant-fp16-$field-$verb",
            )
        end
        document["requested_execution"] = execution_document(execution)
        document["requested_execution"][field] = "fp16"
        mktempdir() do directory
            request_path = joinpath(directory, "request.json")
            write(request_path, core._canonical_json(document))
            mkpath(joinpath(directory, "out"))
            argv = [verb, "--request", request_path, "--report", "out/report.json"]
            # When: ordinary Reactant admission processes an FP16 request.
            exit_code = withenv(REACTANT_CAPABILITY_SOURCE...) do
                core._runner_ordinary_main(argv; executor)
            end
            report = reactant_capability_members(
                reactant_capability_json(read(joinpath(directory, "out", "report.json"))),
            )
            # Then: ordinary Reactant executor fails with exit code 2 before native work.
            @test exit_code == 2 && report["exit_code"] == 2
            @test isempty(report["outputs"]) && report["refusal"] === nothing
        end
    end

    # Complete configuration scope fields must also refuse FP16 before native work.
    original = optimizer_test_record()
    for field in ("master_dtype", "compute_dtype", "accumulation_dtype", "storage_dtype")
        document = RunnerTestSupport.request_document(
            verb = "forward",
            request_id = "reactant-config-fp16-$field",
            configuration = reactant_capability_json(serialize_configuration(original)),
        )
        document["requested_execution"] = execution_document(execution)
        configuration = reactant_capability_members(document["configuration"])
        config_execution =
            reactant_capability_members(configuration["execution_configuration"])
        config_execution[field] = "fp16"
        configuration["execution_configuration"] = config_execution
        document["configuration"] = configuration
        mktempdir() do directory
            request_path = joinpath(directory, "request.json")
            write(request_path, core._canonical_json(document))
            mkpath(joinpath(directory, "out"))
            exit_code = withenv(REACTANT_CAPABILITY_SOURCE...) do
                core._runner_ordinary_main(
                    ["forward", "--request", request_path, "--report", "out/report.json"];
                    executor,
                )
            end
            @test exit_code == 2
        end
    end

    # Parent bin/julia.jl entrypoint must refuse FP16 before launching a native child.
    parent_doc = RunnerTestSupport.request_document(
        verb = "capabilities",
        request_id = "reactant-parent-fp16",
        configuration = Dict{String,Any}(),
        expected_outputs = (capability_output,),
    )
    parent_doc["requested_execution"] = execution_document(execution)
    parent_doc["requested_execution"]["compute_dtype"] = "fp16"
    mktempdir() do directory
        request_path = joinpath(directory, "request.json")
        write(request_path, core._canonical_json(parent_doc))
        mkpath(joinpath(directory, "out"))
        argv = ["capabilities", "--request", request_path, "--report", "out/report.json"]
        exit_code = withenv(REACTANT_CAPABILITY_SOURCE...) do
            Base.invokelatest(getfield(parent, :julia_ordinary_main), argv)
        end
        @test exit_code == 2
    end
end
