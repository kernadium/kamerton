include("calibrated_graph_test_support.jl")

@testset "Should reject shared peer corruption when the canonical graph judge receives Julia BF16 packs [$direction/$id]" for (
    direction,
    id,
) in (
    (direction, id) for direction in ("forward", "backward") for
    id in ("nonfinite", "finite_corruption")
)
    # Given: one selected reference role with a literal corrupt BF16 code, not a fitted limit.
    fixture = calibrated_graph_fixture("1a", "phase01", direction)
    records = calibrated_graph_fixture_records(fixture)
    record = first(record for record in records if record.dtype === Kamerton.BF16)
    @test record.dtype === Kamerton.BF16
    bytes = Kamerton._payload_bytes(record)
    bytes[1:2] = id == "nonfinite" ? UInt8[0x80, 0x7f] : UInt8[0x7f, 0x7f]
    altered = TensorRecord(;
        name = record.name,
        dtype = record.dtype,
        shape = record.shape,
        payload = bytes,
    )
    corrupted =
        Tuple(candidate.name == record.name ? altered : candidate for candidate in records)
    peers = (corrupted, deepcopy(corrupted))
    @test write_tensor_pack(first(peers)) == write_tensor_pack(last(peers))
    # When: the existing canonical judge applies its unchanged numerical/store laws.
    results = map(peers) do peer
        stores = Kamerton._runner_selftest_graph_store_records(
            Dict(candidate.name => candidate for candidate in peer),
            "canonical_" * direction * "_v1",
        )
        calibrated_published_graph_judgment("1a", "phase01", direction, stores)
    end
    # Then: the corruption fails even though payload count, digest and closure authenticate.
    for result in results
        @test result["status"] == "fail"
        @test any(row -> Dict(row.members)["status"] == "fail", result["comparisons"])
    end
end

@testset "Should preserve native store names when ordinary graph projection consumes authenticated host fixtures [$roster/$phase/$direction]" for (
    roster,
    phase,
    direction,
) in (
    (roster, phase, direction) for (roster, phase) in CALIBRATED_GRAPH_PHASES for
    direction in ("forward", "backward")
)
    # Given: retained records standing for transport only, not actual native computation.
    core = Kamerton
    fixture = calibrated_graph_fixture(roster, phase, direction)
    expected = calibrated_graph_fixture_records(fixture)
    forward = Tuple(
        TensorRecord(;
            name = record.name in ("prediction", "logits") ? "output" :
                   record.name == "final_normalization" ?
                   "final_normalization.normalized" : record.name,
            dtype = record.dtype,
            shape = record.shape,
            payload = Kamerton._payload_bytes(record),
        ) for record in expected
    )
    if direction == "forward"
        identity = fixture.source.artifacts["configuration"]
        bytes = core._runner_selftest_bytes(fixture.context.suite_root, identity)
        configuration = validate_configuration(
            parse_configuration(
                bytes;
                expected_byte_count = length(bytes),
                expected_sha256 = identity["sha256"],
            ),
        )
        plan = Dict(
            name => (dtype, shape) for
            (name, dtype, shape) in core._runner_device_cache_plan(configuration)
        )
        @test all(
            record -> get(plan, record.name, nothing) == (record.dtype, record.shape),
            forward,
        )
    end
    products = (; records = forward, backward_records = expected, gradient_records = ())
    # When: the same projection used by the ordinary device test exports each declared role.
    actual = calibrated_graph_observation(fixture, products)
    # Then: names, shapes, storage dtypes and payloads remain exact without vendor imports.
    @test write_tensor_pack(actual) == write_tensor_pack(expected)
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should retain every graph role independently when authenticated reference packs cross Julia transport" begin
    # Given: the15 existing BF16 graph contexts, never native execution evidence.
    inputs = Tuple(
        map((
            (roster, phase, direction) for (roster, phase) in CALIBRATED_GRAPH_PHASES
            for direction in ("forward", "backward")
        )) do (roster, phase, direction)
            fixture = calibrated_graph_fixture(roster, phase, direction)
            calibrated_graph_phase_input(
                fixture,
                calibrated_graph_fixture_records(fixture),
            )
        end,
    )
    # When: the existing canonical graph judge compares all persisted stores separately.
    results = calibrated_graph_judge(inputs)
    # Then: partial role success never conceals a refusal or qualifies a route.
    @test length(results) == 30
    @test sum(length(result["comparisons"]) for result in results) == 274
    for result in results
        rows = Tuple(Dict(value.members) for value in result["comparisons"])
        @test !isempty(rows)
        assert_calibrated_comparison_pass(result)
    end
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should keep missing elementary evidence explicit when unchanged FP32 graph stores are transported [$direction]" for direction in
                                                                                                                              (
    "forward",
    "backward",
)
    # Given: an authenticated FP32 reference, without an admitted Julia elementary envelope.
    fixture = calibrated_graph_fixture("1a", "phase01", direction; numeric_mode = "fp32")
    phase = calibrated_graph_phase_input(fixture, calibrated_graph_fixture_records(fixture))
    # When: the existing unselected-role r1 judge receives matching reference bytes.
    result = only(calibrated_graph_judge((phase,)))
    # Then: matching/repeated bytes cannot manufacture numerical admission.
    @test result["status"] == "no_evidence"
    @test all(row -> Dict(row.members)["status"] == "no_evidence", result["comparisons"])
end

@testset "Should refuse altered graph transport before judging when authenticated role closure or scope differs [$id]" for id in
                                                                                                                           (
    "count",
    "digest",
    "missing",
    "extra",
    "golden_binding",
    "scope",
    "direction",
)
    # Given: one unchanged forward reference with one independently corrupted boundary.
    fixture = calibrated_graph_fixture("1a", "phase01", "forward")
    records = calibrated_graph_fixture_records(fixture)
    phase = calibrated_graph_phase_input(fixture, records)
    if id == "count"
        phase["candidate"]["byte_count"] += 1
    elseif id == "digest"
        phase["candidate"]["sha256"] = repeat("0", 64)
    elseif id == "missing"
        phase["candidate"] =
            calibrated_optimizer_transport(write_tensor_pack(records[2:end]))
    elseif id == "extra"
        record = first(records)
        extra = TensorRecord(;
            name = "foreign_role",
            dtype = record.dtype,
            shape = record.shape,
            payload = Kamerton._payload_bytes(record),
        )
        phase["candidate"] =
            calibrated_optimizer_transport(write_tensor_pack((records..., extra)))
    elseif id == "golden_binding"
        phase["golden"] = calibrated_optimizer_transport(write_tensor_pack(records[2:end]))
    elseif id == "scope"
        phase["case_manifest_sha256"] = repeat("0", 64)
    else
        phase["direction"] = "backward"
    end
    # When: the authenticated asset/pack join receives the false boundary.
    failure = captured_test_failure(() -> calibrated_graph_judge((phase,)))
    # Then: missing output is a refusal, not an empty successful denominator.
    @test failure isa ProcessFailedException
end
@testset "Should fail unresolved numerical judgments [$reason] when their reason is not the exact control-evidence exception" for reason in
                                                                                                                                  (
    nothing,
    "comparison_role_closure",
    "comparison_tensor_contract",
    "calibrated_role_not_selected",
    "calibrated_required_control_evidence_extra",
)
    # Given: one NoEvidence row with an absent, contract, unselected or altered reason.
    row = Dict{String,Any}("status" => "no_evidence", "reason_id" => reason)
    # When: the numerical acceptance boundary classifies that actual reason field.
    disposition = calibrated_comparison_disposition(row)
    # Then: no generic NoEvidence or dtype/shape/closure reason is a pass or skip.
    @test disposition === :fail
end

@testset "Should distinguish pass and the named control-evidence skip when canonical row statuses are classified" begin
    # Given: the exact permitted skip, a passing row, and a failure with that same reason.
    skipped = Dict(
        "status" => "no_evidence",
        "reason_id" => "calibrated_required_control_evidence",
    )
    passing = Dict("status" => "pass")
    failing =
        Dict("status" => "fail", "reason_id" => "calibrated_required_control_evidence")
    # When: the same acceptance predicate used by the publication controls classifies them.
    outcomes = calibrated_comparison_disposition.((skipped, passing, failing))
    # Then: only the exact NoEvidence row skips, and neither failure nor skip becomes pass.
    @test outcomes === (:skip, :pass, :fail)
end

# Capture the existing Test assertions without converting an expected failure to Broken.
function calibrated_comparison_control_results(result)
    captured = Test.DefaultTestSet("synthetic ordinary-check control")
    Test.@with_testset captured begin
        assert_calibrated_comparison_pass(result)
    end
    return captured.results
end

@testset "Should enforce an ordinary hard check [$case_id] when a gate-weight row is judged" for (
    case_id,
    passed,
) in (
    ("passing-row", true),
    ("failing-row", false),
)
    # Given: a synthetic ordinary judge row, with no exception signature or bit anchor.
    row = Dict(
        "comparison_id" => "blocks.00000000.gate_projection.weight.master_parameter",
        "status" => passed ? "pass" : "fail",
        "passed" => passed,
        "failure_reason_ids" => passed ? String[] : ["normwise_limit"],
    )
    result = Dict(
        "case_manifest_sha256" => repeat("0", 64),
        "phase_id" => "apply04",
        "status" => passed ? "pass" : "fail",
        "comparisons" => [row],
        "exact_failure_reason_ids" => String[],
    )
    before = deepcopy(result)
    # When: the same ordinary assertion used for every chronology phase consumes it.
    recorded = calibrated_comparison_control_results(result)
    # Then: a failed gate row records a real failure, never an accepted Broken outcome.
    @test any(outcome -> outcome isa Test.Fail, recorded) === !passed
    @test !any(outcome -> outcome isa Union{Test.Broken,Test.Error}, recorded)
    @test result == before
end

@testset "Should report distinct RMS and elementwise limits when calibrated comparison failure is formatted" begin
    # Given: a planted norm-wise failure with error_norm > effective_limit but < max_abs_limit,
    # alongside a coordinate-level elementwise failure.
    normwise_row = Dict(
        "status" => "fail",
        "reference_norm" => 1.25,
        "error_norm" => 0.01,
        "effective_limit" => 0.008,
        "max_abs_limit" => 0.02,
        "first_violating_flat_index" => 2,
        "failure_reason_ids" => ["normwise_limit"],
        "elementwise_violation" => nothing,
    )
    elementwise_row = Dict(
        "status" => "fail",
        "failure_reason_ids" => ["elementwise_limit"],
        "elementwise_violation" => Dict(
            "flat_index" => 3,
            "element_index" => [1, 1],
            "expected" => -2.0,
            "actual" => -2.5,
            "absolute_error" => 0.5,
            "limit" => 0.05,
        ),
    )
    # When: both failure diagnostics are formatted for test failure output.
    normwise_text = calibrated_failure_summary("ctx/phase01", "weights", normwise_row)
    elementwise_text = calibrated_failure_summary("ctx/phase01", "weights", elementwise_row)
    # Then: norm-wise output labels reference_rms, rms_error, rms_limit, and max_abs_limit distinctly,
    # while elementwise output reports the violating coordinate index, expected, actual, and limit.
    @test occursin("normwise_limit", normwise_text)
    @test occursin("index=2", normwise_text)
    @test occursin("reference_rms=1.25", normwise_text)
    @test occursin("rms_error=0.01", normwise_text)
    @test occursin("rms_limit=0.008", normwise_text)
    @test occursin("max_abs_limit=0.02", normwise_text)
    @test occursin("elementwise_limit", elementwise_text)
    @test occursin("index=3([1, 1])", elementwise_text)
    @test occursin("expected=-2.0", elementwise_text)
    @test occursin("actual=-2.5", elementwise_text)
    @test occursin("limit=0.05", elementwise_text)
end
