@testset "Should declare every shipping Julia route exactly once when training residency is reported" begin
    # Given: one engine, with distinct OpenBLAS CPU, Reactant CPU and Reactant GPU routes.
    engine = "julia"
    cpu_rows, gpu_rows = 45, 1
    core = Kamerton
    rows = core._runner_training_state_residency(engine)
    parsed = core._parse_json(core._canonical_json(rows))
    # When: the current closed wire declaration is decoded
    # Then: declare training residency over every build-owned route [$engine]
    @test core._runner_validate_training_state_residency(parsed, engine) === nothing
    roster = core._parse_json(
        core._runner_declared_selftest_roster(
            engine,
            core._runner_read_selftest_inventory(),
        ),
    )
    declared = Set{String}()
    for value in roster
        comparison = Dict(Dict(value.members)["comparison"].members)
        haskey(comparison, "admitted_route") || continue
        push!(declared, String(core._canonical_json(comparison["admitted_route"])))
    end
    @test Set(
        String(core._canonical_json(row["resolved_execution"])) for
        row in rows if row["status"] == "implemented"
    ) == declared
    @test length(declared) == length(rows) == cpu_rows + gpu_rows
    devices = [row["resolved_execution"]["device_id"] for row in rows]
    @test count(==("cpu"), devices) == cpu_rows
    @test count(==("gfx1151"), devices) == gpu_rows
    digests = [
        bytes2hex(core.sha256(core._canonical_json(row["resolved_execution"]))) for
        row in rows
    ]
    @test issorted(digests) && length(unique(digests)) == length(rows)
    @test all(Set(keys(row)) == Set(("resolved_execution", "status")) for row in rows)
    @test all(row -> row["status"] == "implemented", rows)
    rows[1]["status"] = rows[1]["status"] == "implemented" ? "not_started" : "implemented"
    @test_throws RunnerError core._runner_validate_training_state_residency(
        core._parse_json(core._canonical_json(rows)),
        engine,
    )
end

@testset "Should reject unauthenticated training residency [$case_id] when unauthenticated capability evidence is submitted" for (
    case_id,
    mutation,
) in (
    ("missing-field", result -> delete!(result, "training_state_residency")),
    ("not-array", result -> (result["training_state_residency"] = nothing)),
    ("empty", result -> empty!(result["training_state_residency"])),
    ("omitted", result -> pop!(result["training_state_residency"])),
    (
        "extra",
        result -> push!(
            result["training_state_residency"],
            deepcopy(result["training_state_residency"][1]),
        ),
    ),
    (
        "duplicate",
        result -> (
            result["training_state_residency"][2] =
                deepcopy(result["training_state_residency"][1])
        ),
    ),
    ("unordered", result -> reverse!(result["training_state_residency"])),
    (
        "unknown-status",
        result -> (result["training_state_residency"][1]["status"] = "supported"),
    ),
    ("missing-status", result -> delete!(result["training_state_residency"][1], "status")),
    (
        "extra-row-field",
        result -> (result["training_state_residency"][1]["predicate"] = true),
    ),
    (
        "substituted-route",
        result -> (
            result["training_state_residency"][1]["resolved_execution"]["configuration_id"] = "unregistered"
        ),
    ),
    (
        "extra-route-field",
        result ->
            (result["training_state_residency"][1]["resolved_execution"]["extra"] = true),
    ),
)
    # Given: fixture inputs from capability_fixture
    fixture = capability_fixture(request_id = "residency-$case_id")
    invalid =
        result_with_report_mutation(fixture, report -> mutation(report["capabilities"]))
    # When: the consumer authenticates the deliberately mutated report
    # Then: reject unauthenticated training residency [$case_id]
    @test_throws RunnerError Kamerton._authenticate_runner_result(
        fixture.request,
        invalid,
        fixture.authority,
    )
end
