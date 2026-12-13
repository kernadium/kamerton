# Authenticated graph fixtures/transport, not a graph executor or tolerance rule.
isdefined(@__MODULE__, :calibrated_comparison_judge) ||
    include("calibrated_optimizer_test_support.jl")
isdefined(@__MODULE__, :CALIBRATED_GRAPH_JUDGE) ||
    include("calibrated_graph_judge_support.jl")

const CALIBRATED_GRAPH_PHASES = (
    ("1a", "phase01"),
    ("1b", "phase01"),
    ("1-adv", "apply01"),
    (
        (roster, "apply" * lpad(string(index), 2, '0')) for roster in ("2a", "2b", "3")
        for index = 1:4
    )...,
)

function calibrated_graph_fixture(roster, phase, direction; numeric_mode = "bf16")
    direction in ("forward", "backward") || error("ordinary graph direction differs")
    core = Kamerton
    context, source, identity = calibrated_comparison_case(roster; numeric_mode)
    tolerance = source.artifacts[phase*"_"*direction*"_tolerance"]
    expected = source.artifacts[phase*"_expected_"*direction]
    return (;
        context,
        source,
        identity,
        roster,
        phase,
        direction,
        numeric_mode,
        tolerance,
        tolerance_bytes = core._runner_selftest_bytes(context.suite_root, tolerance),
        expected_bytes = core._runner_selftest_bytes(context.suite_root, expected),
    )
end

function calibrated_graph_phase_input(fixture, records)
    return Dict(
        "case_id" => fixture.source.document["case_id"],
        "roster_id" => fixture.source.document["roster_id"],
        "case_manifest_sha256" => fixture.identity["sha256"],
        "phase_id" => fixture.phase,
        "direction" => fixture.direction,
        "numeric_mode" => fixture.numeric_mode,
        "manifest" => calibrated_optimizer_transport(
            Kamerton._runner_selftest_bytes(fixture.context.suite_root, fixture.identity),
        ),
        "asset" => calibrated_optimizer_transport(fixture.tolerance_bytes),
        "golden" => calibrated_optimizer_transport(fixture.expected_bytes),
        "candidate" => calibrated_optimizer_transport(write_tensor_pack(records)),
    )
end

function calibrated_graph_fixture_records(fixture)
    bytes = fixture.expected_bytes
    return read_tensor_pack(
        bytes;
        expected_sha256 = bytes2hex(Kamerton.sha256(bytes)),
        resource_budget = TensorPackResourceBudget(;
            maximum_file_byte_count = length(bytes),
            maximum_tensor_count = length(bytes) ÷ 64,
            maximum_total_payload_byte_count = length(bytes),
        ),
    )
end

function calibrated_graph_observation(fixture, products)
    core = Kamerton
    direction = fixture.direction
    actual = if direction == "forward"
        Dict(
            calibrated_graph_forward_store_name(record.name) => record for
            record in products.records
        )
    else
        core._runner_selftest_graph_store_records(
            Dict(
                record.name => record for
                record in (products.backward_records..., products.gradient_records...)
            ),
            "canonical_backward_v1",
        )
    end
    return Tuple(
        map(calibrated_graph_fixture_records(fixture)) do reference
            projected = core._runner_selftest_graph_store_records(
                Dict(reference.name => reference),
                "canonical_" * direction * "_v1",
            )
            observed = actual[only(keys(projected))]
            TensorRecord(;
                name = reference.name,
                dtype = observed.dtype,
                shape = observed.shape,
                payload = core._payload_bytes(observed),
            )
        end,
    )
end

function calibrated_graph_forward_store_name(name)
    name == "output" && return "output_projection"
    name == "final_normalization.normalized" && return "final_normalization"
    return name
end

"""Distance in representable values for diagnostic output; not an accuracy bound."""
function stored_float_distances(observed::TensorRecord, expected::TensorRecord)
    observed.dtype === expected.dtype && observed.shape == expected.shape ||
        throw(ArgumentError("stored float formats or shapes differ"))
    signed_type = if observed.dtype === Kamerton.BF16
        Int16
    elseif observed.dtype === Kamerton.FP32
        Int32
    else
        throw(ArgumentError("stored float distances require BF16 or FP32"))
    end
    # Sign-magnitude IEEE words: -0 and +0 have the same position.
    magnitude_mask = Int64(typemax(signed_type))
    position(word) = word < 0 ? -(Int64(word) & magnitude_mask) : Int64(word)
    words(record) = reinterpret(signed_type, Kamerton._payload_bytes(record))
    return [
        abs(position(left) - position(right)) for
        (left, right) in zip(words(observed), words(expected))
    ]
end

calibrated_graph_judge(phases) = calibrated_comparison_judge(phases, CALIBRATED_GRAPH_JUDGE)

function calibrated_comparison_disposition(row)
    get(row, "status", nothing) == "pass" && return :pass
    get(row, "status", nothing) == "no_evidence" &&
        get(row, "reason_id", nothing) == "calibrated_required_control_evidence" &&
        return :skip
    return :fail
end

function calibrated_failure_summary(context, role, row)
    reasons = get(row, "failure_reason_ids", ())
    reason_text = isempty(reasons) ? get(row, "reason_id", "unknown") : join(reasons, ",")
    raw_violation = get(row, "elementwise_violation", nothing)
    if raw_violation !== nothing
        violation =
            raw_violation isa AbstractDict ? raw_violation : Dict(raw_violation.members)
        flat_index = get(violation, "flat_index", "?")
        coords = get(violation, "element_index", ())
        expected = get(violation, "expected", "?")
        actual = get(violation, "actual", "?")
        limit = get(violation, "limit", "?")
        return "[$context/$role] reasons=[$reason_text] index=$flat_index($coords) expected=$expected actual=$actual limit=$limit"
    end
    flat_index = something(get(row, "first_violating_flat_index", nothing), "none")
    reference_rms = something(get(row, "reference_norm", nothing), "none")
    rms_error = something(get(row, "error_norm", nothing), "none")
    rms_limit = something(get(row, "effective_limit", nothing), "none")
    max_abs_limit = something(get(row, "max_abs_limit", nothing), "none")
    return "[$context/$role] reasons=[$reason_text] index=$flat_index reference_rms=$reference_rms rms_error=$rms_error rms_limit=$rms_limit max_abs_limit=$max_abs_limit"
end

"""Require every canonical comparison to pass, with only the named control-evidence skip."""
function assert_calibrated_comparison_pass(result)
    rows = Tuple(
        row isa AbstractDict ? row : Dict(row.members) for row in result["comparisons"]
    )
    @test !isempty(rows)
    context = result["case_manifest_sha256"] * "/" * result["phase_id"]
    for row in rows
        role = get(row, "stored_name", get(row, "comparison_id", "unnamed"))
        disposition = calibrated_comparison_disposition(row)
        if disposition === :skip
            @testset "Should skip calibrated_required_control_evidence [$context/$role] when canonical negative controls are absent" begin
                # Given: the canonical owner's exact missing-control reason for this stored role.
                # When: this numerical comparison is reported without the required controls.
                # Then: it is explicitly skipped, never a passing numerical verdict.
                @test_skip false
            end
        else
            disposition === :pass || @error "Calibrated comparison failed" detail =
                calibrated_failure_summary(context, role, row)
            @test disposition === :pass
        end
    end
    expected =
        any(row -> calibrated_comparison_disposition(row) === :skip, rows) ? "no_evidence" :
        "pass"
    @test result["status"] == expected
    @test isempty(get(result, "exact_failure_reason_ids", ()))
    return nothing
end

"""Judge only actually published stores; the canonical owner still selects every bound."""
function calibrated_published_graph_judgment(
    roster,
    phase,
    direction,
    observed::AbstractDict;
    numeric_mode = "bf16",
)
    fixture = calibrated_graph_fixture(roster, phase, direction; numeric_mode)
    records = map(calibrated_graph_fixture_records(fixture)) do reference
        name = only(
            keys(
                Kamerton._runner_selftest_graph_store_records(
                    Dict(reference.name => reference),
                    "canonical_" * direction * "_v1",
                ),
            ),
        )
        value = get(observed, name, nothing)
        value === nothing && return nothing
        return TensorRecord(;
            name = reference.name,
            dtype = value.dtype,
            shape = value.shape,
            payload = Kamerton._payload_bytes(value),
        )
    end
    selected = Tuple(record for record in records if record !== nothing)
    length(selected) == length(observed) || error("published graph role projection differs")
    transport = calibrated_graph_phase_input(fixture, selected)
    transport["selected_stored_names"] = Tuple(record.name for record in selected)
    return only(calibrated_graph_judge((transport,)))
end

function assert_stamped_backward_input(roster, phase, record)
    # Accuracy uses the retained stamp, not scalar-order BF16 exactness.
    judgment = calibrated_published_graph_judgment(
        roster,
        phase,
        "backward",
        Dict("input_projection.input_gradient" => record),
    )
    assert_calibrated_comparison_pass(judgment)
    println("GOLDEN_BACKWARD_COMPARISON $roster/bf16 $phase ", judgment)
    return judgment
end
