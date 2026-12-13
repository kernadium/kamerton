struct _OversizedRunnerPayload <: AbstractVector{UInt8} end

Base.size(::_OversizedRunnerPayload) = (16 * 1024 * 1024 + 1,)
Base.getindex(::_OversizedRunnerPayload, ::Int) = error("oversized payload was read")

let
    evidence_output = RunnerOutputDeclaration(
        "capability_evidence",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "out/capability.json",
    )
    input = input_reference("input", "inputs/input.bin", UInt8[0x01])
    cases = (
        ("capabilities-output-is-missing", request_document(verb = "capabilities")),
        (
            "capabilities-configuration-is-nonempty",
            request_document(
                verb = "capabilities",
                configuration = Dict("foreign" => true),
                expected_outputs = (evidence_output,),
            ),
        ),
        (
            "capabilities-input-is-present",
            request_document(
                verb = "capabilities",
                inputs = (input,),
                expected_outputs = (evidence_output,),
            ),
        ),
        (
            "capabilities-output-contract-is-foreign",
            request_document(
                verb = "capabilities",
                expected_outputs = (
                    declaration("capability_evidence", "out/capability.json"),
                ),
            ),
        ),
        (
            "selftest-output-is-present",
            request_document(
                verb = "selftest",
                expected_outputs = (declaration("output", "out/output.bin"),),
            ),
        ),
        (
            "selftest-configuration-is-nonempty",
            request_document(verb = "selftest", configuration = Dict("foreign" => true)),
        ),
        (
            "selftest-substitution-is-allowed",
            request_document(verb = "selftest", allow_substitution = true),
        ),
    )

    for (case_id, document) in cases
        @testset "Should reject a special request when $case_id" begin
            # Given: one malformed special-operation request adjacent to its exact closed shape

            # When: semantic admission examines the verb-specific inventory and substitution flag
            error = captured_test_failure() do
                parse_request(RunnerTestSupport._canonical_json(document))
            end

            # Then: the malformed special-operation request does not reach execution
            @test error isa RunnerError
            @test error.code == :invalid_request
        end
    end
end

@testset "Should avoid reading payload bytes when request extent exceeds 16 MiB" begin
    # Given: a vector that advertises an over-limit extent and poisons every element read
    payload = _OversizedRunnerPayload()

    # When: request admission checks the finite 16 MiB boundary
    error = captured_test_failure() do
        parse_request(payload)
    end

    # Then: admission rejects from extent metadata without allocating or reading the payload
    @test error isa RunnerError
    @test error.code == :invalid_request
    @test occursin("16 MiB", error.message)
end

@testset "Should refuse admission when a caller creates mismatched request authority" begin
    # Given: a parsed request, a lookalike token, and copied fields with altered verb and digest
    parsed = make_request(request_id = "request-authority")
    lookalike = Kamerton._RunnerRequestAdmissionToken()

    # When: direct construction is attempted with lookalike and discoverable internal authority
    token_error = captured_test_failure() do
        RunnerRequest(
            parsed.request_id,
            "forward",
            parsed.output_directory,
            parsed.requested_execution,
            parsed.allow_substitution,
            parsed.configuration_json,
            parsed.inputs,
            parsed.expected_outputs,
            parsed.canonical_json,
            repeat("0", 64),
            lookalike,
        )
    end
    forged = RunnerRequest(
        parsed.request_id,
        "forward",
        parsed.output_directory,
        parsed.requested_execution,
        parsed.allow_substitution,
        parsed.configuration_json,
        parsed.inputs,
        parsed.expected_outputs,
        parsed.canonical_json,
        repeat("0", 64),
        Kamerton._RUNNER_REQUEST_ADMISSION_TOKEN,
    )
    identity_error = captured_test_failure() do
        RunnerPublicationPlan(
            forged;
            request_directory = ".",
            report_destination = "out/forged-report.json",
        )
    end

    # Then: token identity and canonical field identity independently prevent admission
    @test token_error isa RunnerError
    @test token_error.code == :invalid_request
    @test identity_error isa RunnerError
    @test identity_error.code == :invalid_request
end

@testset "Should publish deeply authenticated evidence when a capability result is exact" begin
    # Given: one exact capability request, authority, report, and canonical evidence artifact
    fixture = capability_fixture(request_id = "capability-valid")
    executor =
        TestExecutor(result_overrides = Dict(fixture.request.request_id => fixture.result))
    writer = TestWriter()

    # When: dispatch authenticates the full denominator, device joins, predicates, and pointers
    result = dispatch(
        make_dispatch(
            fixture.request,
            executor,
            writer;
            capability_authority = fixture.authority,
        ),
    )

    # Then: evidence commits before the report and both exact byte identities are retained
    @test result.exit_code == 0
    @test length(writer.artifacts) == 2
    @test only(writer.publication_orders) ==
          [abspath("out/capability.json"), abspath("out/report.json")]
    @test writer.artifacts[abspath("out/capability.json")] == fixture.payload.bytes
end

for (case_id, bytes) in (
    ("invalid-json-byte", UInt8[0x01]),
    ("shape-empty-object", Vector{UInt8}(codeunits("{}"))),
)
    @testset "Should publish nothing when capability evidence is $case_id" begin
        # Given: a valid capability report whose retained evidence has the named malformed bytes
        fixture = capability_fixture(request_id = "capability-bad-evidence-$case_id")
        payload = RunnerArtifactPayload(fixture.request.expected_outputs[1], bytes)
        report = deepcopy(fixture.report)
        report["outputs"] = [artifact_document(payload.reference)]
        result =
            RunnerExecutionResult(0, RunnerTestSupport._canonical_json(report), (payload,))
        executor =
            TestExecutor(result_overrides = Dict(fixture.request.request_id => result))
        writer = TestWriter()

        # When: dispatch attempts to authenticate the exact retained byte sequence
        error = captured_test_failure() do
            dispatch(
                make_dispatch(
                    fixture.request,
                    executor,
                    writer;
                    capability_authority = fixture.authority,
                ),
            )
        end
        # Then: malformed evidence is rejected before any artifact publication
        @test error isa RunnerError
        @test error.code == :invalid_result
        @test isempty(writer.artifacts)
    end
end

@testset "Should reject success when the capabilities result is shape-empty" begin
    # Given: authenticated retained evidence paired with a shape-empty capabilities member
    fixture = capability_fixture(request_id = "capability-empty-result")
    invalid = result_with_report_mutation(
        fixture,
        report -> begin
            report["capabilities"] = Dict{String,Any}()
        end,
    )
    executor = TestExecutor(result_overrides = Dict(fixture.request.request_id => invalid))
    writer = TestWriter()

    # When: dispatch authenticates the claimed success result
    error = captured_test_failure() do
        dispatch(
            make_dispatch(
                fixture.request,
                executor,
                writer;
                capability_authority = fixture.authority,
            ),
        )
    end

    # Then: success without the exact capability denominator is invalid and publishes nothing
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test isempty(writer.artifacts)
end

@testset "Should reject a result when predicate evidence points to a same-valued foreign fact" begin
    # Given: two named, false compiled-route facts with distinct authenticated pointers
    fixture = capability_fixture(request_id = "capability-foreign-pointer")
    invalid = result_with_report_mutation(
        fixture,
        report -> begin
            rows = report["capabilities"]["predicate_rows"]
            route = fixture.authority.provider_route_id
            shared_memory_row = only(
                row for row in rows if row["predicate_id"] ==
                "$route.software_managed_shared_memory_route_present"
            )
            vector_row = only(
                row for row in rows if
                row["predicate_id"] == "$route.vector_instruction_route_present"
            )
            @test shared_memory_row["predicate_value"] === false
            @test vector_row["predicate_value"] === false
            shared_memory_reference = shared_memory_row["evidence_reference"]
            vector_reference = vector_row["evidence_reference"]
            @test shared_memory_reference !== nothing
            @test vector_reference !== nothing
            @test shared_memory_reference["evidence_json_pointer"] !=
                  vector_reference["evidence_json_pointer"]
            shared_memory_reference["evidence_json_pointer"] =
                vector_reference["evidence_json_pointer"]
        end,
    )
    executor = TestExecutor(result_overrides = Dict(fixture.request.request_id => invalid))
    writer = TestWriter()

    # When: dispatch binds every pointer to its exact registered predicate fact
    error = captured_test_failure() do
        dispatch(
            make_dispatch(
                fixture.request,
                executor,
                writer;
                capability_authority = fixture.authority,
            ),
        )
    end

    # Then: equal booleans cannot make two evidence facts interchangeable
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test error.message == "predicate evidence pointer addresses another fact"
    @test isempty(writer.artifacts)
end

@testset "Should reject capability evidence when its target token is not authority-observed" begin
    # Given: exact retained evidence paired with an authority for another host CPU target
    fixture = capability_fixture(request_id = "capability-foreign-target")
    foreign_authority = RunnerCapabilityAuthority(
        fixture.request.requested_execution;
        target_identity_scheme = "julia_machine_cpu_tuple",
        target_identity_value = "[\"x86_64-linux-gnu\",\"foreign-cpu\"]",
        producer_identity_sha256 = repeat("a", 64),
        producer_argv = ("julia-capability-probe",),
    )
    executor =
        TestExecutor(result_overrides = Dict(fixture.request.request_id => fixture.result))
    writer = TestWriter()

    # When: dispatch joins the retained target token to trusted route composition
    error = captured_test_failure() do
        dispatch(
            make_dispatch(
                fixture.request,
                executor,
                writer;
                capability_authority = foreign_authority,
            ),
        )
    end

    # Then: a syntactically valid but foreign target token cannot establish capability evidence
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test isempty(writer.artifacts)
end

for (case_id, mutation) in (
    (
        "predicate-is-unregistered",
        report ->
            report["refusal"]["capability_predicate_id"] = "foreign.route.execution_environment_strict_scalar_semantics",
    ),
    (
        "reason-is-caller-selected",
        report -> report["refusal"]["reason_code"] = "caller_selected_reason",
    ),
)
    @testset "Should reject a capability refusal when $case_id" begin
        # Given: a false refusal that substitutes predicate ownership or its registered reason
        request = make_request(request_id = "refusal-authority-$case_id")
        result = _result_from_report(request, 5, mutation)
        executor = TestExecutor(result_overrides = Dict(request.request_id => result))
        writer = TestWriter()

        # When: dispatch resolves the refusal against route-owned predicate registrations
        error = captured_test_failure() do
            dispatch(make_dispatch(request, executor, writer))
        end
        # Then: caller-selected refusal evidence is rejected without publication
        @test error isa RunnerError
        @test error.code == :invalid_result
        @test isempty(writer.artifacts)
    end
end

@testset "Should accept only exact route affinity when operation-not-implemented is reported" begin
    # Given: one exact and one foreign route diagnostic for separate admitted forward requests
    exact_request = make_request(request_id = "exact-reached-route", verb = "forward")
    foreign_request = make_request(request_id = "foreign-reached-route", verb = "forward")
    operation_failure(route) =
        report ->
            report["error"] = Dict(
                "reason_code" => "operation_not_implemented",
                "message" => "operation is not implemented",
                "reached_route" => route,
            )
    exact = _result_from_report(exact_request, 1, operation_failure("julia_test.forward"))
    foreign = _result_from_report(foreign_request, 1, operation_failure("foreign.forward"))
    exact_writer = TestWriter()
    foreign_writer = TestWriter()

    # When: dispatch authenticates both report-first failed outcomes
    accepted = dispatch(
        make_dispatch(
            exact_request,
            TestExecutor(result_overrides = Dict(exact_request.request_id => exact)),
            exact_writer,
        ),
    )
    error = captured_test_failure() do
        dispatch(
            make_dispatch(
                foreign_request,
                TestExecutor(
                    result_overrides = Dict(foreign_request.request_id => foreign),
                ),
                foreign_writer,
            ),
        )
    end

    # Then: only the engine-and-verb route actually reached is admissible evidence
    @test accepted.exit_code == 1
    @test accepted.report_published
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test isempty(foreign_writer.artifacts)
end

@testset "Should reject a report when operation-not-implemented does not use failed exit one" begin
    # Given: an exact reached-route diagnostic mislabeled as a usage/configuration outcome
    request = make_request(request_id = "wrong-operation-exit", verb = "forward")
    result = _result_from_report(
        request,
        2,
        report -> begin
            report["error"] = Dict(
                "reason_code" => "operation_not_implemented",
                "message" => "operation is not implemented",
                "reached_route" => "julia_test.forward",
            )
        end,
    )
    executor = TestExecutor(result_overrides = Dict(request.request_id => result))
    writer = TestWriter()

    # When: dispatch authenticates the in-band operation failure mapping
    error = captured_test_failure() do
        dispatch(make_dispatch(request, executor, writer))
    end

    # Then: operation-not-implemented cannot escape the report-first failed exit class
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test isempty(writer.artifacts)
end

@testset "Should reject a report when resolved execution substitutes the request" begin
    # Given: a successful ordinary report that changes its resolved device identity
    request = make_request(request_id = "resolved-substitution", verb = "forward")
    result = _result_from_report(
        request,
        0,
        report -> begin
            report["resolved_execution"]["device_id"] = "cpu_1"
        end,
    )
    executor = TestExecutor(result_overrides = Dict(request.request_id => result))
    writer = TestWriter()

    # When: dispatch compares requested and resolved execution fieldwise
    error = captured_test_failure() do
        dispatch(make_dispatch(request, executor, writer))
    end

    # Then: the forbidden substitution cannot be reported as success
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test isempty(writer.artifacts)
end
