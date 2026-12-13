@testset "Should commit outputs before the report when artifacts are published" begin
    # Given: two declared outputs, their authenticated bytes, and an empty atomic writer
    first = declaration("first", "out/first.bin")
    second = declaration("second", "out/second.bin")
    request = make_request(
        request_id = "publish-success",
        verb = "forward",
        expected_outputs = (first, second),
    )
    outputs = (
        RunnerArtifactPayload(first, UInt8[0x01, 0x02]),
        RunnerArtifactPayload(second, UInt8[0x03]),
    )
    executor = TestExecutor(outputs = Dict("publish-success" => outputs))
    result = result_for_request(executor, request)
    plan = RunnerPublicationPlan(
        request;
        request_directory = ".",
        report_destination = "out/report.json",
    )
    writer = TestWriter()

    # When: publish_artifacts commits the complete set through one writer call
    receipt = publish_artifacts(
        plan,
        result,
        writer;
        capability_authority = test_capability_authority(request.requested_execution),
    )

    # Then: declarations retain order, every receipt authenticates bytes, and report is last
    @test writer.publication_orders == [[
        plan.output_destinations[1],
        plan.output_destinations[2],
        plan.report_destination,
    ]]
    @test last(writer.publication_orders[1]) == plan.report_destination
    @test length(receipt.artifacts) == 3
    @test writer.artifacts[plan.output_destinations[1]] == outputs[1].bytes
    @test writer.artifacts[plan.output_destinations[2]] == outputs[2].bytes
    @test writer.artifacts[plan.report_destination] == result.report_bytes
end

@testset "Should refuse the complete set when an output destination already exists" begin
    # Given: a valid one-output publication whose destination is already occupied
    output = declaration("result", "out/result.bin")
    request = make_request(
        request_id = "publish-create-once",
        verb = "forward",
        expected_outputs = (output,),
    )
    payload = RunnerArtifactPayload(output, UInt8[0xaa])
    executor = TestExecutor(outputs = Dict("publish-create-once" => (payload,)))
    result = result_for_request(executor, request)
    plan = RunnerPublicationPlan(
        request;
        request_directory = ".",
        report_destination = "out/report-create-once.json",
    )
    writer = TestWriter()
    writer.artifacts[plan.output_destinations[1]] = "older-bytes"

    # When: publication preflights the complete destination set
    error = captured_test_failure() do
        publish_artifacts(
            plan,
            result,
            writer;
            capability_authority = test_capability_authority(request.requested_execution),
        )
    end

    # Then: no new output or report is visible and the prior artifact is unchanged
    @test error isa RunnerError
    @test error.code == :output_commit_failed
    @test writer.artifacts == Dict(plan.output_destinations[1] => "older-bytes")
    @test isempty(writer.publication_orders)
end

@testset "Should return an IO-class result when atomic publication fails during dispatch" begin
    # Given: a valid execution whose platform-neutral writer refuses before committing
    request = make_request(request_id = "publish-failure", verb = "forward")
    writer = TestWriter(fail_before_commit = true)
    admitted = make_dispatch(request, TestExecutor(), writer)

    # When: dispatch reaches its publication transaction
    result = dispatch(admitted)

    # Then: exit four has no report commit marker and the writer remains empty
    @test result.exit_code == 4
    @test !result.report_published
    @test isempty(result.report_bytes)
    @test isempty(writer.artifacts)
end

@testset "Should expose a writer defect when publication receipts do not authenticate bytes" begin
    # Given: a writer that commits bytes but forges the resulting SHA-256 receipt
    request = make_request(request_id = "receipt-defect", verb = "forward")
    writer = TestWriter(corrupt_receipt = true)
    admitted = make_dispatch(request, TestExecutor(), writer)

    # When: dispatch authenticates the receipt returned by the writer contract
    error = captured_test_failure() do
        dispatch(admitted)
    end

    # Then: the contract defect propagates instead of claiming an ordinary absent-report IO result
    @test error isa RunnerError
    @test error.code == :writer_contract_violation
end

@testset "Should reject escaping paths when an artifact plan is constructed" begin
    # Given: a request whose expected output resolves outside its authenticated root
    output = declaration("escape", "../escape.bin")
    request = make_request(
        request_id = "path-escape",
        verb = "forward",
        expected_outputs = (output,),
    )

    # When: the runner resolves the publication plan
    error = captured_test_failure() do
        RunnerPublicationPlan(
            request;
            request_directory = ".",
            report_destination = "out/report.json",
        )
    end

    # Then: containment fails before a writer observes any destination
    @test error isa RunnerError
    @test error.code == :path_escape
end
@testset "Should authenticate a fresh output root when the public publication plan has missing parents" begin
    # Given: an admitted request with a missing nested output directory
    core = Kamerton
    mktempdir() do directory
        request = make_request(verb = "forward", output_directory = "missing/nested/out")
        plan = RunnerPublicationPlan(
            request;
            request_directory = directory,
            report_destination = "missing/nested/out/report.json",
        )
        # When: the existing process join prepares its root, then verifies it again
        identity = core._runner_prepare_publication_root!(plan)
        repeated = core._runner_prepare_publication_root!(plan)
        # Then: one real non-symlink root exists without publishing any artifact
        @test isdir(plan.output_directory) && !islink(plan.output_directory)
        @test identity.path == plan.output_directory
        @test (identity.device, identity.inode) == (repeated.device, repeated.inode)
        @test isempty(readdir(plan.output_directory))
        @test !ispath(plan.report_destination)
    end
end

@testset "Should retain directory refusal when a public output ancestor is a symbolic link or file [$kind]" for kind in
                                                                                                                (
    :link,
    :file,
)
    # Given: a declared output path whose existing ancestor is not an owned directory
    core = Kamerton
    mktempdir() do directory
        blocked = joinpath(directory, "blocked")
        target = joinpath(directory, "target")
        mkdir(target)
        kind === :link ? symlink(target, blocked) : write(blocked, "occupied")
        request = make_request(verb = "forward", output_directory = "blocked/nested/out")
        plan = RunnerPublicationPlan(
            request;
            request_directory = directory,
            report_destination = "blocked/nested/out/report.json",
        )
        # When: the public join attempts the same authenticated root preparation
        failure = captured_test_failure() do
            core._runner_prepare_publication_root!(plan)
        end
        # Then: creation does not follow the link, replace the file or publish a report
        @test failure isa RunnerError
        @test failure.code === :output_commit_failed
        @test isempty(readdir(target))
        @test kind === :link ? islink(blocked) : read(blocked, String) == "occupied"
        @test !ispath(plan.report_destination)
    end
end

@testset "Should preserve the exact operation report when process publication fails" begin
    # Given: a real closed failure result and the existing writer failure control
    core = Kamerton
    request = make_request(request_id = "unpublished-original", verb = "forward")
    result = result_for_request(
        TestExecutor(exit_codes = Dict(request.request_id => 4)),
        request,
    )
    plan = RunnerPublicationPlan(
        request;
        request_directory = ".",
        report_destination = "out/unpublished.json",
    )
    writer = TestWriter(fail_before_commit = true)
    outcome = (
        result = result,
        authority = test_capability_authority(request.requested_execution),
    )
    mktemp() do path, stream
        # When: the public process publication join fails while retaining stderr
        failure = redirect_stderr(stream) do
            captured_test_failure() do
                core._runner_publish_process_outcome(plan, outcome, writer)
            end
        end
        flush(stream)
        # Then: the IO failure remains typed and the original operation body is intact
        @test failure isa RunnerError
        @test failure.code === :output_commit_failed
        @test read(path, String) ==
              "UNPUBLISHED_ENGINE_REPORT " * result.report_bytes * "\n"
        @test isempty(writer.artifacts) && isempty(writer.publication_orders)
    end
end

struct _UnadmittedPublicationExecutor <: AbstractRunnerExecutor end
Kamerton._runner_execute_capabilities(
    ::_UnadmittedPublicationExecutor,
    ::RunnerRequest,
    ::Kamerton._RunnerCapabilityInvocation,
) = Kamerton._runner_forward_not_implemented("requested execution is not implemented")
Kamerton._runner_capability_failure(
    ::_UnadmittedPublicationExecutor,
    request::RunnerRequest,
    error,
) = Kamerton._runner_capabilities_execution_failure(request, error)
Kamerton._execute_runner_request(
    executor::_UnadmittedPublicationExecutor,
    request::RunnerRequest,
    inputs::Tuple,
) = Kamerton._runner_native_request(executor, request, inputs)

@testset "Should publish the original admission failure when a public $verb process has a fresh output root" for verb in
                                                                                                                 (
    "selftest",
    "capabilities",
)
    # Given: an unadmitted execution and absent output root, without any vendor runtime
    core = Kamerton
    mktempdir() do directory
        destination = "missing/process/out"
        outputs =
            verb == "capabilities" ?
            (
                RunnerOutputDeclaration(
                    "capability_evidence",
                    "kamerton:engine_protocol:1.0",
                    "application/json",
                    "$destination/evidence.json",
                ),
            ) : ()
        request = make_request(
            verb = verb,
            output_directory = destination,
            expected_outputs = outputs,
        )
        report_path = "$destination/report.json"
        executor = _UnadmittedPublicationExecutor()
        execute() =
            verb == "capabilities" ?
            core._runner_capabilities_process(
                executor,
                request,
                directory,
                report_path,
                "request.json",
            ) : core._runner_ordinary_process(request, directory, report_path; executor)
        # When: the actual public process refuses admission and publishes through the filesystem
        exit_code = execute()
        report_bytes = read(joinpath(directory, report_path))
        report = Dict(core._parse_json(report_bytes).members)
        # Then: the real failure is retained instead of an output-root error, without overwriting it
        @test exit_code == report["exit_code"] == 1
        @test report["status"] == "failed" && report["request_sha256"] == request.sha256
        @test Dict(report["error"].members)["reason_code"] == "operation_not_implemented"
        @test isempty(report["outputs"])
        @test readdir(joinpath(directory, destination)) == ["report.json"]
        @test_throws RunnerError r"report destination must be unused" execute()
        @test read(joinpath(directory, report_path)) == report_bytes
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end
@testset "Should project genuine common payload identities when the retained selftest rows execute [$fixture_id]" for fixture_id in
                                                                                                                      (
    "dtype_scalar_conversion_kat",
    "initialization_kat",
    "normal_random_numbers_kat",
    "random_permutation_kat",
)
    # Given: the authenticated shared roster, with unchanged retained expected digests.
    core = Kamerton
    inventory = core._runner_selftest_inventory(core._runner_read_selftest_inventory())
    context = core._runner_selftest_fixture_context(inventory)
    row = only(
        Dict(value.members) for value in inventory["common_rows"] if
        Dict(value.members)["fixture_id"] == fixture_id
    )
    # When: the existing backend-free ordinary product executes its actual common KAT.
    result = core._runner_selftest_exact_result(context, row)
    observed = core._runner_selftest_common_output(context, row)
    parsed = core._parse_json(core._canonical_json(result))
    # Then: output identity, not an input wrapper, carries all five selected fields.
    @test result["verdict"] == "pass"
    @test core._runner_authenticate_selftest_result(row, parsed; context) == "pass"
    @test Set(keys(result["observed_identity"])) ==
          Set(("name", "contract_id", "media_type", "byte_count", "sha256"))
    @test result["observed_identity"]["byte_count"] == string(length(observed))
    @test result["observed_identity"]["sha256"] == bytes2hex(core.sha256(observed))
    @test result["comparison_evidence"]["expected_sha256"] ==
          Dict(row["comparison"].members)["expected_sha256"]
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should refuse corrupt common identity carriers when a selftest output field is substituted [$field]" for field in
                                                                                                                   (
    "name",
    "contract_id",
    "media_type",
    "byte_count",
    "sha256",
    "bare_digest",
    "expected_count",
)
    # Given: actual common KAT bytes and their authenticated original answer.
    core = Kamerton
    inventory = core._runner_selftest_inventory(core._runner_read_selftest_inventory())
    context = core._runner_selftest_fixture_context(inventory)
    row = Dict(first(inventory["common_rows"]).members)
    result = core._runner_selftest_exact_result(context, row)
    # When: one five-field carrier boundary changes, without changing retained inputs.
    if field == "bare_digest"
        result["observed_identity"] = result["observed_identity"]["sha256"]
    elseif field == "expected_count"
        result["expected_identity"]["byte_count"] = "1"
    else
        result["observed_identity"][field] = field == "byte_count" ? "1" : "foreign"
    end
    failure = captured_test_failure() do
        core._runner_authenticate_selftest_result(
            row,
            core._parse_json(core._canonical_json(result));
            context,
        )
    end
    # Then: neither digest-only identity nor a forged count yields a completed PASS.
    @test failure isa RunnerError
end

@testset "Should retain named compared packs when synthetic selftest carriers have unavailable numerical outcomes [$purpose]" for purpose in
                                                                                                                                  (
    "graph_case1a_forward_backward",
    "optimizer_apply_kat",
)
    # Given: retained declarations and synthetic serializer-only NoEvidence, not engine execution.
    core = Kamerton
    expected, result = RunnerTestSupport.selftest_identity_fixture(purpose)
    count = purpose == "graph_case1a_forward_backward" ? 2 : 16
    # When: the ordinary reader authenticates only existing closed carrier fields.
    parsed = core._parse_json(core._canonical_json(result))
    verdict = core._runner_authenticate_selftest_result(expected, parsed)
    # Then: one identity per compared pack preserves order, while grading stays unavailable.
    @test verdict == "no_evidence"
    @test length(result["expected_identity"]) ==
          length(result["observed_identity"]) ==
          count
    @test all(
        Set(keys(identity)) ==
        Set(("name", "contract_id", "media_type", "byte_count", "sha256")) for
        identity in result["observed_identity"]
    )
    @test all(
        identity["contract_id"] == "kamerton:tensorpack:1.0" for
        identity in result["observed_identity"]
    )
    names = [identity["name"] for identity in result["observed_identity"]]
    @test names == (
        purpose == "graph_case1a_forward_backward" ?
        ["phase01_expected_forward", "phase01_expected_backward"] :
        repeat(
            [
                name for index = 1:4 for name in (
                    "apply0$(index)_next_parameters",
                    "apply0$(index)_next_optimizer_state_tensorpack",
                )
            ],
            2,
        )
    )
    incomplete = deepcopy(result)
    pop!(incomplete["observed_identity"])
    @test_throws RunnerError core._runner_authenticate_selftest_result(
        expected,
        core._parse_json(core._canonical_json(incomplete)),
    )
    result["observed_identity"][1]["name"] = "foreign"
    @test_throws RunnerError core._runner_authenticate_selftest_result(
        expected,
        core._parse_json(core._canonical_json(result)),
    )
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
