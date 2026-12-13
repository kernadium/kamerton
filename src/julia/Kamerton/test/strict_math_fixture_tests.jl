@testset "Should authenticate and replay the retained fixture when strict math is assessed" begin
    # Given: the exact package-retained fixture authenticated during module admission
    fixture_path = joinpath(dirname(pathof(Kamerton)), "fixtures", "strict-math-kats.json")
    payload = read(fixture_path)

    # When: the retained bytes are independently authenticated and parsed
    fixture = Kamerton._authenticate_strict_math_fixture(payload)
    identity = strict_math_fixture_identity()

    # Then: identity, complete PRNG-owned denominators, and runtime replay all agree
    @test identity.source_path == STRICT_MATH_FIXTURE_SOURCE_PATH
    @test identity.byte_count == length(payload)
    @test identity.sha256 == bytes2hex(Kamerton.sha256(payload))
    @test identity.schema_version == STRICT_MATH_FIXTURE_SCHEMA_VERSION
    @test length(fixture.division_rows) == 10
    @test length(fixture.logarithm_rows) == 19
    @test length(fixture.square_root_rows) == 17
    @test Kamerton._strict_fixture_supported(fixture)
    @test strict_normal_math_supported()
end

@testset "Should detect a wrong expected word when a well-formed strict-math fixture is assessed" begin
    # Given: the independent fixture with a single finite logarithm answer changed.
    path = joinpath(dirname(pathof(Kamerton)), "fixtures", "strict-math-kats.json")
    root = Dict(Kamerton._parse_fixture_document(read(path)).members)
    operations = Dict(root["operations"].members)
    rows = copy(operations["log32"])
    position = findfirst(rows) do value
        row = Dict(value.members)
        Dict(row["expected"].members)["class"] == "finite"
    end
    row = Dict(rows[position].members)
    expected = Dict(row["expected"].members)
    expected["bits"] = string(
        xor(parse(UInt32, expected["bits"]; base = 16), UInt32(1));
        base = 16,
        pad = 8,
    )
    row["expected"] = expected
    rows[position] = row
    operations["log32"] = rows
    root["operations"] = operations
    # When: valid JSON is parsed without a repository fingerprint gate.
    fixture = Kamerton._authenticate_strict_math_fixture(
        Kamerton._canonical_json(
            Dict("schema_version" => root["schema_version"], "operations" => operations),
        ),
    )
    # Then: numerical replay itself rejects the wrong answer.
    @test !Kamerton._strict_fixture_supported(fixture)
end

@testset "Should refuse invalid JSON when strict-math fixture bytes are substituted" begin
    # Given: one same-length invalid JSON substitution and one truncated payload
    fixture_path = joinpath(dirname(pathof(Kamerton)), "fixtures", "strict-math-kats.json")
    payload = Vector{UInt8}(codeunits(rstrip(read(fixture_path, String))))
    substituted = copy(payload)
    substituted[end] = xor(substituted[end], UInt8(1))

    # When: each candidate crosses the strict duplicate-free JSON boundary
    substituted_error = captured_test_failure() do
        Kamerton._authenticate_strict_math_fixture(substituted)
    end
    truncated_error = captured_test_failure() do
        Kamerton._authenticate_strict_math_fixture(payload[1:(end-1)])
    end

    # Then: malformed documents cannot become numerical evidence without a static file pin
    @test substituted_error isa StrictMathFixtureError
    @test occursin("JSON", substituted_error.message)
    @test truncated_error isa StrictMathFixtureError
    @test occursin("JSON", truncated_error.message)
end

@testset "Should keep strict-math domain classification invariant when subnormals flush to zero" begin
    # Given: the authenticated strict-math fixture and baseline IEEE subnormal expectations
    fixture_path = joinpath(dirname(pathof(Kamerton)), "fixtures", "strict-math-kats.json")
    fixture = Kamerton._authenticate_strict_math_fixture(read(fixture_path))
    row_refusals(active_fixture) = (
        Tuple(
            Kamerton._strict_fixture_row_refused("div32", row) for
            row in active_fixture.division_rows
        ),
        Tuple(
            Kamerton._strict_fixture_row_refused("log32", row) for
            row in active_fixture.logarithm_rows
        ),
        Tuple(
            Kamerton._strict_fixture_row_refused("sqrt32", row) for
            row in active_fixture.square_root_rows
        ),
    )
    baseline_refusals = row_refusals(fixture)
    baseline_log = Kamerton._StrictMathWitness[]
    Kamerton._append_strict_logarithm_witnesses!(baseline_log, fixture)

    # When: domain classification and logarithm witnesses execute under flushed subnormals
    flushed_refusals, flushed_log = if set_zero_subnormals(true)
        try
            observed_log = Kamerton._StrictMathWitness[]
            Kamerton._append_strict_logarithm_witnesses!(observed_log, fixture)
            (row_refusals(fixture), observed_log)
        finally
            set_zero_subnormals(false)
        end
    else
        (baseline_refusals, baseline_log)
    end

    # Then: subnormal log32 and negative-subnormal sqrt32 rows retain exact expected words
    log_words(rows) = [(row.witness_id, row.expected_word) for row in rows]
    @test flushed_refusals == baseline_refusals
    @test !flushed_refusals[2][3]
    @test !flushed_refusals[2][4]
    @test flushed_refusals[3][14]
    @test log_words(flushed_log) == log_words(baseline_log)
    @test log_words(flushed_log)[3] == ("log32.2", UInt64(0x00000000c2ce8ed0))
    @test log_words(flushed_log)[4] == ("log32.3", UInt64(0x00000000c2aeac50))
end
