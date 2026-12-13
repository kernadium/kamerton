include("calibrated_optimizer_test_support.jl")

function calibrated_optimizer_candidate_mutation(phase, predicate, value)
    core = Kamerton
    bytes = hex2bytes(phase["candidate"]["payload_hex"])
    records = read_tensor_pack(
        bytes;
        expected_sha256 = phase["candidate"]["sha256"],
        resource_budget = TensorPackResourceBudget(;
            maximum_file_byte_count = length(bytes),
            maximum_tensor_count = length(bytes) ÷ 64,
            maximum_total_payload_byte_count = length(bytes),
        ),
    )
    altered = TensorRecord[]
    selected = false
    for record in records
        values = core._float32_values(record.payload_storage)
        if !selected && predicate(record, values)
            values[1] = value
            selected = true
        end
        push!(
            altered,
            TensorRecord(;
                name = record.name,
                dtype = record.dtype,
                shape = record.shape,
                payload = collect(reinterpret(UInt8, values)),
            ),
        )
    end
    selected || error("comparison mutation selected no record")
    result = deepcopy(phase)
    result["candidate"] = calibrated_optimizer_transport(write_tensor_pack(altered))
    return result
end

@testset "Should preserve per-role judging when unchanged authenticated canonical stores cross the Julia transport" begin
    # Given: all13 selected optimizer phases, not engine-generated numerical evidence.
    rows = (
        ("1-adv", "apply01"),
        (
            (roster, "apply" * lpad(string(index), 2, '0')) for
            roster in ("2a", "2b", "3") for index = 1:4
        )...,
    )
    inputs = Tuple(
        map(rows) do (roster, phase)
            fixture = calibrated_optimizer_fixture(roster, phase)
            candidate = (;
                parameter_registry = fixture.golden.parameters,
                state_and_ledger = fixture.golden.state,
            )
            calibrated_optimizer_phase_input(fixture, candidate)
        end,
    )
    # When: ONE unchanged existing canonical judge compares every transported role.
    results = calibrated_optimizer_judge(inputs)
    # Then: partial role success never rescues missing controls or qualifies an engine.
    @test length(results) == 13
    for (row, result) in zip(rows, results)
        expected_status = row == ("2a", "apply04") ? "no_evidence" : "pass"
        @test result["status"] == expected_status
    end
    @test sum(length(result["comparisons"]) for result in results) == 527
    for result in results
        compared = [Dict(row.members) for row in result["comparisons"]]
        @test all(row -> row["status"] != "fail", compared)
        @test all(
            row -> row["status"] == "no_evidence" || haskey(row, "center_payload_sha256"),
            compared,
        )
        @test isempty(result["exact_failure_reason_ids"])
    end
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should reject local corruptions independently when frozen canonical optimizer predicates judge Julia packs" begin
    # Given: an authenticated complete-control phase and independent exact-law corruptions.
    fixture = calibrated_optimizer_fixture("1-adv", "apply01")
    candidate = (;
        parameter_registry = fixture.golden.parameters,
        state_and_ledger = fixture.golden.state,
    )
    valid = calibrated_optimizer_phase_input(fixture, candidate)
    master = calibrated_optimizer_candidate_mutation(
        valid,
        (record, _) -> record.name == "input_projection.weight.master_parameter",
        100.0f0,
    )
    cohort = calibrated_optimizer_candidate_mutation(
        valid,
        (record, _) -> record.name == "optimizer_state.first_beta_product",
        0.5f0,
    )
    zero = calibrated_optimizer_candidate_mutation(
        valid,
        (record, values) ->
            endswith(record.name, ".first_moment") && all(iszero, values),
        nextfloat(0.0f0),
    )
    nonfinite = calibrated_optimizer_candidate_mutation(
        valid,
        (record, _) -> record.name == "input_projection.weight.master_parameter",
        Inf32,
    )
    count = deepcopy(valid)
    count["update_count"] = "2"
    relabelled = deepcopy(valid)
    relabelled["case_manifest_sha256"] = repeat("0", 64)
    # When: one existing judge evaluates the whole batch without fitted allowances.
    results = calibrated_optimizer_judge((master, cohort, zero, nonfinite, count))
    # Then: RMS, exact cohort/zero/count and unauthenticated scope remain distinct.
    @test all(result -> result["status"] == "fail", results)
    scope_failure = captured_test_failure(() -> calibrated_optimizer_judge((relabelled,)))
    @test scope_failure isa ProcessFailedException
    @test results[5]["exact_failure_reason_ids"] == ["exact_update_count"]
    for (index, reason) in (
        (1, "normwise_limit"),
        (2, "exact_cohort_product"),
        (3, "exact_zero"),
        (4, "nonfinite_candidate"),
    )
        compared = [Dict(row.members) for row in results[index]["comparisons"]]
        @test any(
            row -> haskey(row, "failure_reason_ids") && reason ∈ row["failure_reason_ids"],
            compared,
        )
    end
end

@testset "Should refuse broken transport before judging when independent count or digest authentication fails [$id]" for id in
                                                                                                                         (
    "count",
    "digest",
)
    # Given: a valid phase whose transport envelope has one false authentication field.
    fixture = calibrated_optimizer_fixture("1-adv", "apply01")
    candidate = (;
        parameter_registry = fixture.golden.parameters,
        state_and_ledger = fixture.golden.state,
    )
    phase = calibrated_optimizer_phase_input(fixture, candidate)
    id == "count" ? (phase["candidate"]["byte_count"] += 1) :
    (phase["candidate"]["sha256"] = repeat("0", 64))
    # When: the existing TensorPack/asset boundary receives that false envelope.
    failure = captured_test_failure(() -> calibrated_optimizer_judge((phase,)))
    # Then: absent comparison output cannot become a pass or an empty denominator.
    @test failure isa ProcessFailedException
end

# Original-generation/current-judge controls live in runner_request_tests.jl,
# where both retained assets are authenticated without invoking this external judge.
@testset "Should refuse empty comparison input when no ordinary optimizer phase is supplied" begin
    # Given: no phase and therefore no comparison denominator.
    phases = ()
    # When: the ordinary comparison entry is called.
    failure = captured_test_failure(() -> calibrated_optimizer_judge(phases))
    # Then: missing evidence cannot be turned into an empty passing judge result.
    @test failure isa ErrorException
end
