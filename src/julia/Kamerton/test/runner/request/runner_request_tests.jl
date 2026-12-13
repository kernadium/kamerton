@testset "Should reject malformed judging rules when tolerance assets name another decision [$id]" for id in
                                                                                                       (
    "missing",
    "foreign",
)
    # Given: a current tolerance asset with one invalid rule name.
    core = Kamerton
    asset = Dict("tolerance_decision_id" => (id == "missing" ? nothing : "foreign"))
    # When: the production guard consumes the invalid rule name.
    failure = captured_test_failure() do
        core._runner_require_selftest_asset_generation(asset)
    end
    # Then: its exact typed rejection fires before any numerical matcher or backend
    @test failure isa RunnerError
    @test failure.code === :invalid_selftest_fixture
    @test occursin("tolerance decision", failure.message)
end

@testset "Should own and authenticate request bytes when a valid envelope is parsed" begin
    # Given: a valid noncanonical envelope in caller-owned mutable storage
    document = request_document(request_id = "owned-request")
    canonical = RunnerTestSupport._canonical_json(document)
    payload = vcat(UInt8[' ', '\n'], canonical, UInt8[' ', '\n'])
    expected_sha256 = bytes2hex(SHA.sha256(canonical))

    # When: the runner parses the envelope and the caller later destroys its buffer
    request = parse_request(payload)
    fill!(payload, 0x00)

    # Then: the typed request retains canonical immutable values and RFC 8785 identity
    @test request.request_id == "owned-request"
    @test request.verb == "selftest"
    @test request.configuration_json == "{}"
    @test request.sha256 == expected_sha256
    @test collect(codeunits(request.canonical_json)) == canonical
end

@testset "Should reject unknown and duplicate fields when request JSON is parsed" begin
    # Given: one otherwise valid request with an unknown field and one duplicate-key object
    unknown = request_document()
    unknown["surprise"] = true
    duplicate = Vector{UInt8}(
        codeunits(
            "{\"contract_id\":\"kamerton:engine_protocol:1.0\"," *
            "\"contract_id\":\"kamerton:engine_protocol:1.0\"}",
        ),
    )

    # When: each closed envelope is parsed
    unknown_error = captured_test_failure() do
        parse_request(RunnerTestSupport._canonical_json(unknown))
    end
    duplicate_error = captured_test_failure() do
        parse_request(duplicate)
    end

    # Then: both are typed request refusals before dispatch
    @test unknown_error isa RunnerError
    @test unknown_error.code == :invalid_request
    @test duplicate_error isa RunnerError
    @test duplicate_error.code == :invalid_request
end

@testset "Should enforce byte and depth bounds when hostile request JSON is parsed" begin
    # Given: a BOM, excessive nesting, an unsafe integer, and a non-byte payload
    bom = vcat(UInt8[0xef, 0xbb, 0xbf], UInt8[UInt8('{'), UInt8('}')])
    too_deep = Vector{UInt8}(codeunits(repeat("[", 65) * repeat("]", 65)))
    unsafe_integer = request_document(
        configuration = Dict("unsafe_integer" => big(9_007_199_254_740_992)),
    )

    # When: bounded request parsing is attempted
    bom_error = captured_test_failure() do
        parse_request(bom)
    end
    depth_error = captured_test_failure() do
        parse_request(too_deep)
    end
    integer_error = captured_test_failure() do
        parse_request(RunnerTestSupport._canonical_json(unsafe_integer))
    end
    type_error = captured_test_failure() do
        parse_request("{}")
    end

    # Then: each invalid boundary is rejected with no inferred request
    @test bom_error isa RunnerError
    @test depth_error isa RunnerError
    @test integer_error isa RunnerError
    @test type_error isa RunnerError
end

@testset "Should resolve missing catalog evidence from original selftest assets when the current judge differs [$purpose]" for purpose in
                                                                                                                               (
    "graph_case1a_forward_backward",
    "optimizer_apply_kat",
)
    # Given: authenticated original asset bytes and the separate installed inventory binding.
    core = Kamerton
    fixture = RunnerTestSupport.selftest_retained_tolerance(purpose)
    asset = fixture.asset
    @test asset["tolerance_decision_id"] == "TOL-001"
    @test !haskey(asset, "tolerance_decision_sha256")
    # When: the existing resolver receives the unchanged original requirements and no Julia profile.
    base = if purpose == "graph_case1a_forward_backward"
        last(core._tolerance_graph_asset_closure(asset))
    else
        rows = (
            asset["master_parameters"]...,
            asset["first_moments"]...,
            asset["second_moments"]...,
            asset["first_beta_product"],
            asset["second_beta_product"],
        )
        core._tolerance_optimizer_base(Tuple(Dict(value.members) for value in rows))
    end
    requirements = core._tolerance_requirements(asset["route_envelope_requirements"])
    result = core._tolerance_resolve_bounds(
        base,
        requirements,
        core._RUNNER_SELFTEST_JULIA_ELEMENTARY_BINDINGS,
        core._RUNNER_SELFTEST_JULIA_ELEMENTARY_ENVELOPES,
    )
    document = core._tolerance_result_document(result)
    # Then: actual missing requirement IDs mechanically produce NoEvidence, not tolerance grading or PASS.
    @test !isempty(requirements)
    @test result isa core.ToleranceComparisonNoEvidence
    @test document["reason_id"] == "unresolved_elementary_function_envelope"
    @test Set(document["detail_ids"]) == Set(row.requirement_id for row in requirements)
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should retain all six rows when actual common KATs and synthetic numerical carriers compose a failed selftest" begin
    # Given: the complete retained route roster; synthetic identities are NOT native observations.
    core = Kamerton
    document = request_document(verb = "selftest")
    document["requested_execution"] =
        core._execution_object(runner_declared_execution("julia", "gfx1151"))
    request = parse_request(core._canonical_json(document))
    inventory_bytes = core._runner_read_selftest_inventory()
    selected =
        core._runner_selftest_selected_rows(request.requested_execution, inventory_bytes)
    context = core._runner_selftest_fixture_context(
        core._runner_selftest_inventory(inventory_bytes),
    )
    results = Any[]
    for row in selected.rows
        if Dict(row["comparison"].members)["kind"] == "exact_bytes"
            push!(results, core._runner_selftest_exact_result(context, row))
        else
            # This carrier-only control has no native observations or numerical verdict.
            # Actual original-asset resolution is checked separately above.
            _, result = RunnerTestSupport.selftest_identity_fixture(
                row["purpose"];
                execution = request.requested_execution,
            )
            result["fixture_id"] = row["fixture_id"]
            push!(results, result)
        end
    end
    # When: the real completed-roster composer and authenticator consume this host control.
    result = core._runner_selftest_completed_result(request, selected, results)
    core._authenticate_runner_result(request, result, nothing)
    report = Dict(core._parse_json(core._runner_bytes(result.report_bytes)).members)
    provenance = Dict(Dict(report["provenance"].members)["selftest"].members)
    # Then: genuine common PASS never hides either unavailable numerical row or earns scenario qualification.
    @test result.exit_code == 1
    @test Dict(report["error"].members)["reason_code"] == "selftest_no_evidence"
    @test provenance["fixture_roster_sha256"] == selected.roster_sha256
    @test [Dict(value.members)["fixture_id"] for value in provenance["results"]] == [row["fixture_id"] for row in selected.rows]
    @test count(row -> row["verdict"] == "pass", results) == 4
    @test count(row -> row["verdict"] == "no_evidence", results) == 2
    @test isempty(result.outputs)
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should keep engine elementary evidence unavailable when external tolerance judging exists" begin
    # Given: the retained original selftest asset under the independently installed judge.
    core = Kamerton
    fixture = RunnerTestSupport.selftest_retained_tolerance("optimizer_apply_kat")
    # When: original-asset authentication is kept distinct from external tolerance judging.
    @test core._runner_require_selftest_asset_generation(fixture.asset) === nothing
    @test fixture.asset["tolerance_decision_id"] == "TOL-001"
    # Then: no elementary implementation profile or engine tolerance grading was introduced.
    @test isempty(core._RUNNER_SELFTEST_JULIA_ELEMENTARY_BINDINGS)
    @test isempty(core._RUNNER_SELFTEST_JULIA_ELEMENTARY_ENVELOPES)
end

@testset "Should preserve only the actual backward loss when native selftest records are projected [$id]" for (
    id,
    has_loss,
) in (
    ("present", true),
    ("absent", false),
)
    # Given: byte-level host transport controls, not a numerical execution or reference loss.
    core = Kamerton
    input = TensorRecord(
        name = "input_gradient",
        dtype = core.FP32,
        shape = (UInt64(1),),
        payload = UInt8[0, 0, 128, 63],
    )
    gradient = TensorRecord(
        name = "output_projection.weight",
        dtype = core.FP32,
        shape = (UInt64(1),),
        payload = UInt8[0, 0, 0, 64],
    )
    loss = TensorRecord(
        name = "loss",
        dtype = core.FP32,
        shape = (),
        payload = UInt8[0, 0, 128, 62],
    )
    products = (;
        backward_records = has_loss ? (input, loss) : (input,),
        gradient_records = (gradient,),
    )
    # When: the production transport projects this one input group without filtering loss.
    records = core._runner_selftest_backward_records(products)
    by_name = Dict(record.name => record for record in records)
    # Then: a present loss is byte-identical; an absent loss is never fabricated.
    @test haskey(by_name, "loss") == has_loss
    @test length(records) == (has_loss ? 3 : 2)
    @test core._payload_bytes(by_name["input_projection.input_gradient"]) ==
          core._payload_bytes(input)
    @test core._payload_bytes(by_name["output_projection.weight_gradient"]) ==
          core._payload_bytes(gradient)
    if has_loss
        @test by_name["loss"].dtype === loss.dtype
        @test by_name["loss"].shape == loss.shape
        @test core._payload_bytes(by_name["loss"]) == core._payload_bytes(loss)
    else
        @test core._tolerance_graph_missing_roles(
            (Dict("comparison_id" => "loss"),),
            Dict("loss" => loss),
            by_name,
        ) == ["candidate:missing:loss"]
    end
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should reject unregistered verbs when an ordinary request is parsed [$verb]" for verb in
                                                                                           (
    "unknown-verb-a",
    "unknown-verb-b",
    "unknown-verb-c",
    "unknown-verb-d",
)
    # Given: a structurally valid envelope naming a verb outside the ordinary registry
    document = request_document(; verb)

    # When: parse_request resolves the closed ordinary verb registry
    error = captured_test_failure() do
        parse_request(RunnerTestSupport._canonical_json(document))
    end

    # Then: unregistered verbs do not enter ordinary dispatch
    @test error isa RunnerError
    @test error.code == :unknown_verb
end
