@testset "Should preserve exact report bytes when shared composition serves $id" for (
    id,
    verb,
    code,
) in (
    ("forward-failure", "forward", 3),
    ("apply", "apply-optimizer", 0),
    ("train-step", "train-step", 0),
    ("reset", "reset-neurons", 0),
    ("capability-refusal", "capabilities", 5),
)
    # Given: an admitted envelope with nonempty input/output transport and distinct evidence
    core = Kamerton
    source = input_reference("source", "source.bin", UInt8[1, 2])
    output = RunnerArtifactPayload(declaration("product", "out/product.bin"), UInt8[3, 4])
    request = if verb == "capabilities"
        output_declaration = RunnerOutputDeclaration(
            "capability_evidence",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "out/capability.json",
        )
        make_request(verb = verb, expected_outputs = (output_declaration,))
    else
        make_request(verb = verb, inputs = (source,))
    end
    outputs = code == 0 ? (output,) : ()
    expected = RunnerTestSupport.report_document(request, code, outputs)
    provenance = Dict{String,Any}(
        "snapshots" => Any[],
        "train_steps" => Any[],
        "selftest" => nothing,
        "update_evidence" => nothing,
        "source_state_configuration_sha256" => nothing,
    )
    expected["provenance"] = provenance
    evidence = Dict("before" => "before-state", "after" => "after-state")
    snapshot = Dict("snapshot_identity" => "retained-snapshot")
    configuration_sha = repeat("a", 64)
    # When: only the operation-specific report composer runs, without executing any engine
    result = if id == "forward-failure"
        core._runner_forward_result(request, code, outputs, expected["error"])
    elseif id == "apply"
        steps = Any[Dict("step" => "one")]
        provenance["train_steps"] = steps
        provenance["update_evidence"] = evidence
        provenance["source_state_configuration_sha256"] = configuration_sha
        core._runner_apply_result(
            request,
            outputs,
            evidence,
            configuration_sha;
            train_steps = steps,
        )
    elseif id == "train-step"
        provenance["snapshots"] = Any[snapshot, snapshot]
        provenance["update_evidence"] = evidence
        provenance["source_state_configuration_sha256"] = configuration_sha
        core._runner_train_step_result(
            request,
            outputs,
            (snapshot, snapshot),
            evidence,
            configuration_sha,
        )
    elseif id == "reset"
        provenance["source_state_configuration_sha256"] = configuration_sha
        core._runner_reset_result(request, outputs, configuration_sha)
    else
        core._runner_capability_report(request, code, outputs, nothing, expected["refusal"])
    end
    # Then: the independent fixture envelope agrees byte-for-byte, including operation evidence
    @test result.exit_code == code
    @test result.outputs === outputs
    @test collect(codeunits(result.report_bytes)) == core._canonical_json(expected)
end

@testset "Should retain authenticated capability evidence when the shared report envelope succeeds" begin
    # Given: the existing complete registered-predicate fixture, without a runtime probe
    fixture = capability_fixture()
    # When: the production capability report composer serializes that exact evidence
    result = Kamerton._runner_capability_report(
        fixture.request,
        0,
        (fixture.payload,),
        fixture.report["capabilities"],
        nothing,
    )
    # Then: exact fixture bytes and their report authentication remain unchanged
    @test result.report_bytes == fixture.result.report_bytes
    @test Kamerton._authenticate_runner_result(
        fixture.request,
        result,
        fixture.authority,
    ) === nothing
end

@testset "Should reject JSON-escaped trailing newline hex words when host capability evidence is validated [$case_id]" for (
    case_id,
    original_word,
    expected_message,
) in (
    (
        "probe-words",
        "0000000000003fc0",
        "probe expected_bits is not canonical 64-bit lowercase hex",
    ),
    (
        "witness-words",
        "0000000000000000",
        "witness expected_bits is not canonical 64-bit lowercase hex",
    ),
)
    # Given: host capability evidence JSON whose hex words carry a JSON-escaped trailing newline
    fixture = capability_fixture(request_id = "capability-newline-$case_id")
    mutated_json =
        replace(fixture.payload.bytes, "\"$original_word\"" => "\"0123456789abcdef\\n\"")
    payload = RunnerArtifactPayload(
        fixture.request.expected_outputs[1],
        Vector{UInt8}(codeunits(mutated_json)),
    )
    report = deepcopy(fixture.report)
    report["outputs"] = [artifact_document(payload.reference)]
    report["capabilities"] = RunnerCapabilityTestSupport._capability_result(
        fixture.request,
        payload.reference,
        fixture.authority,
    )
    result = RunnerExecutionResult(0, RunnerTestSupport._canonical_json(report), (payload,))
    executor = TestExecutor(result_overrides = Dict(fixture.request.request_id => result))
    writer = TestWriter()

    # When: dispatch decodes the JSON bytes and authenticates the capability evidence boundary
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

    # Then: the 17-byte trailing-newline word is refused as invalid evidence with nothing published
    @test !isempty(case_id)
    @test occursin("\"0123456789abcdef\\n\"", mutated_json)
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test occursin(expected_message, error.message)
    @test isempty(writer.artifacts)
end

@testset "Should publish an authenticated report when an ordinary request is dispatched" begin
    # Given: one parsed ordinary request, typed executor, and empty create-once writer
    request = make_request(request_id = "dispatch-success", verb = "forward")
    executor = TestExecutor()
    writer = TestWriter()
    admitted = make_dispatch(request, executor, writer)

    # When: the runner dispatches through the typed executor seam
    result = dispatch(admitted)

    # Then: the exact canonical report is published and returned unchanged
    @test result.exit_code == 0
    @test result.report_published
    @test executor.calls == ["dispatch-success"]
    @test writer.artifacts[admitted.publication_plan.report_destination] ==
          result.report_bytes
    @test RunnerTestSupport._canonical_json(
        Kamerton._parse_json(collect(codeunits(result.report_bytes))),
    ) == collect(codeunits(result.report_bytes))
end

@testset "Should refuse unauthenticated reports when dispatch binds request identity" begin
    # Given: an executor whose report substitutes the request digest
    request = make_request(request_id = "dispatch-corrupt")
    executor = TestExecutor(corrupt_request_sha = true)
    writer = TestWriter()
    admitted = make_dispatch(request, executor, writer)

    # When: dispatch authenticates the executor result before publication
    error = captured_test_failure() do
        dispatch(admitted)
    end

    # Then: the mismatch is an implementation defect and no report is published
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test isempty(writer.artifacts)
end

@testset "Should authenticate exact input bytes when a dispatch request is admitted" begin
    # Given: a request binding one exact input and two candidate byte payloads
    expected_bytes = UInt8[0x10, 0x20, 0x30]
    wrong_bytes = UInt8[0x10, 0x20, 0x31]
    expected_reference = input_reference("input", "inputs/input.bin", expected_bytes)
    wrong_reference = input_reference("input", "inputs/input.bin", wrong_bytes)
    request = make_request(
        request_id = "input-auth",
        verb = "forward",
        inputs = (expected_reference,),
    )
    wrong_payload = RunnerArtifactPayload(wrong_reference, wrong_bytes)
    exact_payload = RunnerArtifactPayload(expected_reference, expected_bytes)
    executor = TestExecutor()

    # When: dispatch admission receives mismatched and then exact evidence
    mismatch = captured_test_failure() do
        make_dispatch(request, executor, TestWriter(); authenticated_inputs = (wrong_payload,))
    end
    admitted = make_dispatch(
        request,
        executor,
        TestWriter();
        authenticated_inputs = (exact_payload,),
    )
    result = dispatch(admitted)

    # Then: only the exact byte-authenticated request reaches execution
    @test mismatch isa RunnerError
    @test mismatch.code == :input_digest_mismatch
    @test result.exit_code == 0
    @test executor.calls == ["input-auth"]
end

@testset "Should preserve capability refusal when a valid request cannot execute" begin
    # Given: a valid request and an executor returning the closed refusal outcome
    request = make_request(request_id = "dispatch-refusal", verb = "forward")
    executor = TestExecutor(exit_codes = Dict("dispatch-refusal" => 5))
    writer = TestWriter()

    # When: the valid request reaches dispatch and its refusal report is authenticated
    result = dispatch(make_dispatch(request, executor, writer))

    # Then: refusal remains exit five with a committed report rather than a failure or crash
    @test result.exit_code == 5
    @test result.report_published
    @test !isempty(result.report_bytes)
end

@testset "Should reject a true predicate when capability refusal is authenticated" begin
    # Given: a valid request and an executor forging a refusal around a true predicate
    request = make_request(request_id = "dispatch-forged-refusal")
    executor = TestExecutor(
        exit_codes = Dict("dispatch-forged-refusal" => 5),
        corrupt_refusal_predicate = true,
    )
    writer = TestWriter()

    # When: dispatch authenticates the closed capability-refusal record
    error = captured_test_failure() do
        dispatch(make_dispatch(request, executor, writer))
    end

    # Then: false-predicate evidence is mandatory and no report is committed
    @test error isa RunnerError
    @test error.code == :invalid_result
    @test isempty(writer.artifacts)
end

@testset "Should stop at the first failure when an ordered batch is dispatched" begin
    # Given: three identity-bearing requests whose second request fails
    executor = TestExecutor(exit_codes = Dict("batch-2" => 1))
    writer = TestWriter()
    requests = [make_request(request_id = "batch-$index", verb = "forward") for index = 1:3]
    items = [
        OrderedBatchItem(
            "item-$index",
            make_dispatch(
                requests[index],
                executor,
                writer;
                report_name = "batch-$index.json",
            ),
        ) for index = 1:3
    ]

    # When: the resident batch runs in declared order
    result = run_ordered_batch(OrderedBatchRequest(items), OrderedBatchCancellationSource())

    # Then: first and second execute, while the third identity remains explicitly not-run
    @test executor.calls == ["batch-1", "batch-2"]
    @test map(item -> item.item_id, result.items) == ("item-1", "item-2", "item-3")
    @test map(item -> item.disposition, result.items) ==
          (:executed_success, :executed_failure, :not_run_after_failure)
    @test result.items[3].single_request_result === nothing
end

@testset "Should preserve exact single-request bytes when an ordered batch executes" begin
    # Given: equivalent direct and one-item batch requests with independent publication stores
    request = make_request(request_id = "equivalent-request", verb = "forward")
    direct_executor = TestExecutor()
    batch_executor = TestExecutor()
    direct = make_dispatch(request, direct_executor, TestWriter())
    batched = make_dispatch(request, batch_executor, TestWriter())

    # When: one request follows each admitted route
    direct_result = dispatch(direct)
    batch_result = run_ordered_batch(
        OrderedBatchRequest((OrderedBatchItem("same", batched),)),
        OrderedBatchCancellationSource(),
    ).items[1].single_request_result

    # Then: batch preserves the exact exit, report presence, and report bytes
    @test batch_result.exit_code == direct_result.exit_code
    @test batch_result.report_published == direct_result.report_published
    @test batch_result.report_bytes == direct_result.report_bytes
end

@testset "Should reject duplicate identities when an ordered batch is admitted" begin
    # Given: two valid items carrying the same stable batch identity
    executor = TestExecutor()
    writer = TestWriter()
    first = OrderedBatchItem(
        "duplicate",
        make_dispatch(
            make_request(request_id = "duplicate-1"),
            executor,
            writer;
            report_name = "duplicate-1.json",
        ),
    )
    second = OrderedBatchItem(
        "duplicate",
        make_dispatch(
            make_request(request_id = "duplicate-2"),
            executor,
            writer;
            report_name = "duplicate-2.json",
        ),
    )

    # When: the complete ordered envelope is admitted
    error = captured_test_failure() do
        OrderedBatchRequest((first, second))
    end

    # Then: identity ambiguity is rejected before either request executes
    @test error isa RunnerError
    @test error.code == :batch_admission_failed
    @test isempty(executor.calls)
end

for (case_id, item_count) in (("zero", 0), ("above-maximum", 1025))
    @testset "Should reject an ordered batch when item count is $case_id" begin
        # Given: a captured sequence outside one versioned finite boundary
        items =
            item_count == 0 ? OrderedBatchItem[] :
            fill(
                OrderedBatchItem(
                    "bounded-item",
                    make_dispatch(
                        make_request(request_id = "bounded-request"),
                        TestExecutor(),
                        TestWriter(),
                    ),
                ),
                item_count,
            )

        # When: the ordered batch constructor applies its item-count bound
        error = captured_test_failure() do
            OrderedBatchRequest(items)
        end

        # Then: the stable boundary row is rejected before resident execution
        @test error isa RunnerError
        @test error.code == :batch_admission_failed
    end
end

@testset "Should observe cancellation only between items when a batch is running" begin
    # Given: an executor that requests cancellation while its first item is executing
    cancellation = OrderedBatchCancellationSource()
    executor = TestExecutor(cancel_source = cancellation, cancel_after_request = "cancel-1")
    writer = TestWriter()
    first = make_dispatch(
        make_request(request_id = "cancel-1", verb = "forward"),
        executor,
        writer;
        report_name = "cancel-1.json",
    )
    second = make_dispatch(
        make_request(request_id = "cancel-2", verb = "forward"),
        executor,
        writer;
        report_name = "cancel-2.json",
    )

    # When: the two-item batch reaches that cooperative boundary
    result = run_ordered_batch(
        OrderedBatchRequest((
            OrderedBatchItem("cancel-item-1", first),
            OrderedBatchItem("cancel-item-2", second),
        )),
        cancellation,
    )
    repeated_receipt = cancel(cancellation)

    # Then: the active item completes, the next never starts, and cancellation is idempotent
    @test executor.calls == ["cancel-1"]
    @test result.items[1].disposition == :executed_success
    @test result.items[2].disposition == :cancelled_before_execution
    @test repeated_receipt.was_already_requested
    @test repeated_receipt.is_cancellation_requested
end
@testset "Should retain declared training status when Reactant capability residency authenticates" begin
    # Given: source-owned GPU and admitted CPU implemented declarations.
    core = Kamerton
    rows = core._runner_training_state_residency("julia")
    # When: the existing closed residency validator authenticates their canonical projection
    result = core._runner_validate_training_state_residency(
        core._parse_json(core._canonical_json(rows)),
        "julia",
    )
    # Then: all three resident training routes report their declared implemented status.
    @test result === nothing
    @test Set((row["resolved_execution"]["provider_id"], row["status"]) for row in rows) ==
          Set((
        ("julia_project_owned_blas", "implemented"),
        ("reactant_project_owned_cpu_optimizer", "implemented"),
        ("reactant_project_owned_optimizer", "implemented"),
    ))
end

@testset "Should refuse a substituted training status when a declared Reactant route authenticates [$device]" for device in
                                                                                                                  (
    "cpu",
    "gfx1151",
)
    # Given: one source-owned residency row with only its status inverted
    core = Kamerton
    rows = core._runner_training_state_residency("julia")
    row = only(
        row for
        row in rows if row["resolved_execution"]["backend_id"] == "reactant_xla" &&
            row["resolved_execution"]["device_id"] == device
    )
    row["status"] = row["status"] == "implemented" ? "not_started" : "implemented"
    # When: the existing closed residency validator consumes the substituted claim
    # Then: a valid enum value cannot replace the route's actual source declaration
    @test_throws RunnerError "training residency status differs from its declaration" core._runner_validate_training_state_residency(
        core._parse_json(core._canonical_json(rows)),
        "julia",
    )
end
