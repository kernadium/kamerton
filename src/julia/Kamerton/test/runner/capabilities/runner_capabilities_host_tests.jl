struct CapabilityFailureProbeExecutor <: AbstractRunnerExecutor
    failure::Exception
end
Kamerton._runner_execute_capabilities(
    executor::CapabilityFailureProbeExecutor,
    request,
    invocation,
) = throw(executor.failure)
Kamerton._runner_capability_failure(::CapabilityFailureProbeExecutor, request, failure) =
    Kamerton._runner_capability_failure(Kamerton._RunnerForwardExecutor(), request, failure)

@testset "Should publish execution failure when an admitted capability probe raises $case_id" for (
    case_id,
    failure,
) in (
    ("configuration", ConfigurationError("internal fixed fixture")),
    ("shape", OperatorError(:shape_mismatch, "internal fixed fixture")),
    ("inventory", EngineError(:parameter_inventory_mismatch, "internal mirror")),
    ("forward", EngineError(:invalid_forward_request, "internal fixed fixture")),
    ("recipe-after-admission", RunnerError(:fp16_not_in_training_recipe, "internal fault")),
    ("system", SystemError("planted", 2)),
    ("io", Base.IOError("planted", 2)),
    ("untyped", ErrorException("planted")),
)
    # Given: a post-admission internal failure, not malformed caller input or missing artifacts.
    request = capability_request(CAPABILITY_HOST_EXECUTION)
    mktempdir() do directory
        request_path = joinpath(directory, "request.json")
        write(request_path, request.canonical_json)
        # When: the real capabilities process catches the planted fault and uses CPU failure policy.
        code = Kamerton._runner_capabilities_process(
            CapabilityFailureProbeExecutor(failure),
            request,
            directory,
            "out/report.json",
            request_path,
        )
        report = capability_members(
            capability_json(read(joinpath(directory, "out/report.json"))),
        )
        # Then: even untyped failures publish execution1 records rather than crashing or exit2/4.
        @test code == 1
        @test capability_members(report["error"])["reason_code"] ==
              "capabilities_execution_failed"
        @test report["capabilities"] === nothing
        @test !isfile(joinpath(directory, "out/capability.json"))
    end
end

function assert_harness_reported_blas(
    runtime_identity::AbstractString,
    mechanism::Symbol,
    threads::Integer,
    threads_basis,
    kernel_set,
)
    if threads_basis !== nothing
        @test occursin(
            " blas_threads_basis=$threads_basis mechanism=$mechanism",
            runtime_identity,
        )
    end
    @test endswith(
        runtime_identity,
        " mechanism=$mechanism threads=$threads" *
        (kernel_set === nothing ? "" : " blas_kernel_set=$kernel_set"),
    )
    repo_root = normpath(joinpath(@__DIR__, "../../../../../.."))
    python_exe = joinpath(repo_root, ".venv", "bin", "python")
    probe_script = """
import json, sys
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.runtime.routes import reported_blas_setting
execution = {
    "engine_id": "julia",
    "backend_id": "cpu_blas",
    "provider_id": "julia_project_owned_blas",
    "device_id": "cpu",
}
runtime, planted = sys.argv[1], sys.argv[2]
parsed = reported_blas_setting(execution, runtime)
refusal_code = None
try:
    reported_blas_setting(execution, planted)
except BenchmarkError as exc:
    refusal_code = exc.code
print(json.dumps({"parsed": parsed, "refusal_code": refusal_code}))
"""
    planted_bad =
        "julia $(VERSION) host mechanism=$mechanism threads=$threads " *
        "threads_basis=sysfs_physical_cores blas_kernel_set=ZEN"
    harness_cmd = addenv(
        Cmd([python_exe, "-c", probe_script, runtime_identity, planted_bad]),
        "PYTHONPATH" => joinpath(repo_root, "tools", "test-harness", "src"),
        "PYTHONDONTWRITEBYTECODE" => "1",
        "PYTHONNOUSERSITE" => "1",
    )
    harness_reply = Dict(Kamerton._parse_json(codeunits(read(harness_cmd, String))).members)
    parsed_blas = harness_reply["parsed"]
    @test parsed_blas isa Kamerton._JsonObject
    if parsed_blas isa Kamerton._JsonObject
        settings = Dict(parsed_blas.members)
        @test settings["mechanism"] == string(mechanism)
        @test settings["threads"] == threads
    end
    @test harness_reply["refusal_code"] == "BENCH_RUNTIME_IDENTITY"
    return nothing
end

@testset "Should publish an authenticated host assessment when the BLAS route is queried" begin
    # Given: an exact capabilities request for the host BLAS route in an isolated directory
    request = capability_request(CAPABILITY_HOST_EXECUTION)
    mktempdir() do directory
        # When: the ordinary argv path executes the assessment and publishes create-once
        run = capability_run(request, directory)

        # Then: one success report and one evidence artifact authenticate against an
        # independently reconstructed authority for this process's observed target
        @test run.exit_code == 0
        @test run.evidence !== nothing
        Kamerton._authenticate_runner_result(
            request,
            capability_published_result(request, run),
            capability_host_authority(request),
        )
        report = capability_members(capability_json(run.report))
        @test Set(keys(capability_members(report["provenance"]))) == Set((
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        ))
        capabilities = capability_members(report["capabilities"])
        @test Set(keys(capabilities)) == Set((
            "dtype_denominator_id",
            "device_rows",
            "predicate_rows",
            "selftest_fixture_roster_sha256",
            "training_state_residency",
            "repeatability",
            "resident_forward_sequence",
        ))
        device = capability_members(only(capabilities["device_rows"]))
        target = capability_members(device["target_identity"])
        @test target["scheme"] == "julia_machine_cpu_tuple"
        @test target["value"] == "[\"$(Sys.MACHINE)\",\"$(Sys.CPU_NAME)\"]"
        rows = Dict(
            capability_members(row)["predicate_id"] =>
                capability_members(row)["predicate_value"] for
            row in capabilities["predicate_rows"]
        )
        @test length(rows) == 9
        route = "julia.cpu_blas.julia_project_owned_blas"
        @test rows["$route.execution_environment_strict_scalar_semantics"] ==
              strict_normal_math_supported()
        @test !rows["$route.vector_instruction_route_present"]
        @test all(rows["$route.$dtype.type_present"] for dtype in ("bf16", "fp32"))
        topology = capability_members(device["topology"])
        @test capability_members(topology["wave_width"])["slot_state"] == "not_applicable"
        @test capability_members(topology["compute_unit_count"])["slot_state"] ==
              "not_exposed"
        @test isempty(device["instruction_routes"])
        evidence = capability_members(capability_json(run.evidence))
        @test evidence["schema"] == "kamerton.julia_capability_evidence/v1"
        @test length(evidence["witness_results"]) == 47
        @test request.requested_execution.compute_dtype === :bf16
        @test all(capabilities["resident_forward_sequence"]) do value
            row = capability_members(value)
            execution = capability_members(row["resolved_execution"])
            row["status"] == (
                execution["provider_id"] == "julia_project_owned_blas" ? "implemented" :
                "not_started"
            )
        end
        capabilities = Kamerton.backend_capabilities(Kamerton.cpu_blas_backend())
        assert_harness_reported_blas(
            evidence["executed_runtime_identity"],
            capabilities.matrix_mechanism,
            capabilities.blas_threads,
            capabilities.blas_threads_basis,
            capabilities.blas_kernel_set,
        )
        @test all(
            row["library_accelerated"] == "not_claimed" for
            row in capability_members.(evidence["dtype_predicates"])
        )
    end
end

@testset "Should distinguish missing proof from scoped negatives when capability rows are authenticated" begin
    # Given: an independently constructed fixture with no native instruction proof.
    fixture = capability_fixture()
    # When: the normal result reader authenticates its exact evidence and predicate joins.
    Kamerton._authenticate_runner_result(fixture.request, fixture.result, fixture.authority)
    capability = fixture.report["capabilities"]
    rows = capability["predicate_rows"]
    missing = filter(row -> row["predicate_value"] == "not_claimed", rows)
    negative = filter(row -> row["predicate_value"] === false, rows)
    # Then: unclaimed answers carry no proof; genuinely scoped false still resolves evidence.
    @test length(missing) == 4
    @test all(
        row ->
            row["evidence_reference"] === nothing && !isempty(strip(row["missing_proof"])),
        missing,
    )
    @test all(
        row -> row["evidence_reference"] !== nothing && !haskey(row, "missing_proof"),
        negative,
    )
    @test getfield.(query_capabilities(FP32_DIAGNOSTIC).dtype_capabilities, :dtype) ==
          (Kamerton.BF16, Kamerton.FP32)
end

@testset "Should reject invented proof when an unclaimed answer changes [$case_id]" for (
    case_id,
    mutation,
) in (
    ("missing-proof", row -> delete!(row, "missing_proof")),
    ("blank-proof", row -> (row["missing_proof"] = "  ")),
    ("claimed-evidence", row -> (row["evidence_reference"] = Dict{String,Any}())),
    ("unproved-false", row -> (row["predicate_value"] = false)),
    ("unproved-true", row -> (row["predicate_value"] = true)),
    ("string-false", row -> (row["predicate_value"] = "false")),
)
    # Given: one valid synthetic dtype answer and an adjacent mutation.
    fixture = capability_fixture(request_id = "missing-proof-$case_id")
    # When: only its unclaimed predicate row is altered before normal authentication.
    invalid = result_with_report_mutation(
        fixture,
        report -> begin
            row = first(
                filter(
                    row -> row["predicate_value"] == "not_claimed",
                    report["capabilities"]["predicate_rows"],
                ),
            )
            mutation(row)
        end,
    )
    # Then: no omitted proof, truthiness or false-as-unknown substitution can authenticate.
    @test_throws RunnerError Kamerton._authenticate_runner_result(
        fixture.request,
        invalid,
        fixture.authority,
    )
end

@testset "Should refuse FP16 with the fixed recipe reason when an ordinary entry is selected [$(case.case_id)]" for case in
                                                                                                                    capability_fp16_refusal_cases()
    # Given: the same adapter cases and real shipping-parent GPU request with FP16 tokens.
    execution = RunnerTestSupport.execution_document(case.execution)
    execution[case.field] = "fp16"
    request = capability_request(
        Kamerton._runner_execution(
            Kamerton._parse_json(Kamerton._canonical_json(execution)),
        );
        verb = case.verb,
    )
    # When: the selected ordinary or shipping-parent admission runs before backend work.
    mktempdir() do directory
        outcome = capability_run(
            request,
            directory;
            executor = case.executor,
            operation = case.operation,
        )
        report = capability_members(capability_json(outcome.report))
        # Then: exit2 carries the one recipe reason, with no manufactured exit5 predicate.
        @test outcome.exit_code == report["exit_code"] == 2
        @test report["status"] == "usage_or_configuration_error"
        @test capability_members(report["error"])["reason_code"] ==
              "fp16_not_in_training_recipe"
        @test report["refusal"] === nothing && isempty(report["outputs"])
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should preserve FP16 recipe refusal when fixed master or accumulation slots decode [$field]" for field in
                                                                                                           (
    "master_dtype",
    "accumulation_dtype",
)
    # Given: a recognized FP16 token in a slot whose fixed training recipe rejects it.
    execution = RunnerTestSupport.execution_document(CAPABILITY_HOST_EXECUTION)
    execution[field] = "fp16"
    # When: the ordinary execution decoder rejects it before a backend can be loaded.
    error = try
        Kamerton._runner_execution(Kamerton._parse_json(Kamerton._canonical_json(execution)))
        nothing
    catch failure
        failure
    end
    # Then: the existing exit2 classification uses the fixed recipe reason, not hardware absence.
    @test error isa RunnerError
    @test error.code === :fp16_not_in_training_recipe
    @test Kamerton._runner_operation_error_class(error, "capabilities") ==
          (2, "fp16_not_in_training_recipe")
end

@testset "Should refuse configured FP16 before validation or backend work when the requested dtype is valid [$route-$field]" for (
        route,
        executor,
    ) in (
        ("openblas", Kamerton._RunnerForwardExecutor()),
        (
            "reactant",
            KamertonReactantHost._RunnerReactantExecutor(
                (args...) -> error("FP16 reached backend"),
            ),
        ),
    ),
    field in ("master_dtype", "compute_dtype", "accumulation_dtype", "storage_dtype")
    # Given: a valid requested execution but FP16 in the complete configuration scope.
    original = optimizer_test_record()
    document = request_document(
        verb = "forward",
        configuration = capability_json(serialize_configuration(original)),
    )
    document["requested_execution"] = execution_document(original.execution_configuration)
    configuration = capability_members(document["configuration"])
    execution = capability_members(configuration["execution_configuration"])
    execution[field] = "fp16"
    configuration["execution_configuration"] = execution
    document["configuration"] = configuration
    request = parse_request(Kamerton._canonical_json(document))
    # When: ordinary admission runs without any input files or native port available.
    mktempdir() do directory
        outcome = capability_run(request, directory; executor)
        report = capability_members(capability_json(outcome.report))
        # Then: even fixed slots precede validation, route mismatch and input/backend work.
        @test outcome.exit_code == report["exit_code"] == 2
        @test capability_members(report["error"])["reason_code"] ==
              "fp16_not_in_training_recipe"
        @test report["refusal"] === nothing && isempty(report["outputs"])
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should reproduce the in-process capability bytes when a fresh host process answers" begin
    # Given: the same request file name and report path in two isolated repository build directories
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    request = capability_request(CAPABILITY_HOST_EXECUTION)
    mktempdir(build) do in_process_directory
        mktempdir(build) do fresh_directory
            expected = with_host_launcher_blas() do
                topology = Kamerton.allowed_physical_cores_with_basis()
                capabilities =
                    Kamerton.backend_capabilities(Kamerton.cpu_blas_backend())
                @test capabilities.blas_threads == max(2, topology.count)
                capability_run(request, in_process_directory)
            end
            write(joinpath(fresh_directory, "request.json"), request.canonical_json)
            mkpath(joinpath(fresh_directory, "out"))
            entrypoint = normpath(joinpath(@__DIR__, "../../../bin/julia.jl"))
            project = normpath(joinpath(@__DIR__, "../../../environments/reactant"))
            command = addenv(
                `$(Base.julia_cmd()) --optimize=2 --startup-file=no --threads=$(Threads.nthreads(:default)) --project=$project $entrypoint capabilities --request $(joinpath(fresh_directory, "request.json")) --report out/report.json`,
                CAPABILITY_SOURCE...,
                "OPENBLAS_NUM_THREADS" => "1",
            )

            # When: the executable adapter answers in a fresh process
            process = captured_test_process(command)

            # Then: no prose on either stream, and report and evidence bytes are identical
            @test process.exit_code == 0
            @test isempty(process.stdout)
            @test isempty(process.stderr)
            @test read(joinpath(fresh_directory, "out", "report.json")) == expected.report
            @test read(joinpath(fresh_directory, "out", "capability.json")) ==
                  expected.evidence
        end
    end
end

@testset "Should publish no evidence when host capabilities lack the orchestration source binding" begin
    # Given: the host request in a process without KAMERTON_SOURCE_COMMIT and _TREE
    request = capability_request(CAPABILITY_HOST_EXECUTION)
    mktempdir() do directory
        # When: the assessment cannot bind its producer identity
        run = capability_run(
            request,
            directory;
            environment = (
                "KAMERTON_SOURCE_COMMIT" => nothing,
                "KAMERTON_SOURCE_TREE" => nothing,
            ),
        )

        # Then: a failed report without evidence, refusal or capability claim
        report = capability_members(capability_json(run.report))
        @test run.exit_code == 1 && run.evidence === nothing
        @test report["capabilities"] === nothing && report["refusal"] === nothing
        @test capability_members(report["error"])["reason_code"] ==
              "capabilities_execution_failed"
    end
end

@testset "Should report operation_not_implemented when the OpenBLAS executor receives a Reactant request" begin
    # Given: a Reactant capability request deliberately delivered to the OpenBLAS executor.
    request = capability_request(train_step_execution("2a", "bf16"; backend = :reactant))
    mktempdir() do directory
        # When: the host executor admits the request
        run = capability_run(request, directory)

        # Then: the unserved route is failed exit 1 at the reached route, never a refusal
        error = capability_members(capability_members(capability_json(run.report))["error"])
        @test run.exit_code == 1 && run.evidence === nothing
        @test error["reason_code"] == "operation_not_implemented"
        @test error["reached_route"] == "julia.capabilities"
    end
end
@testset "Should refuse the shared direct BLAS predicate when FP32 has no usable entry or layout" begin
    # Given: the same unsupported mechanism tag produced by matrix and capability admission.
    mechanism = :unsupported_direct_fp32
    # When: the production predicate guard consumes that tag.
    failure =
        captured_test_failure(() -> Kamerton._require_cpu_blas_matrix_mechanism(mechanism))
    # Then: the existing truthful reason refuses; the supported mechanisms remain unchanged.
    @test failure isa CapabilityRefused
    @test failure.message == "blas_direct_input_layout_or_entry_unavailable"
    for allowed in
        (:pinned_sgemm, :pinned_sbgemm_ftz_daz_permitted, :pinned_sgemm_widened_bf16)
        @test Kamerton._require_cpu_blas_matrix_mechanism(allowed) === allowed
    end
end
