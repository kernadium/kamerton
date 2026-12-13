@testset "Should retain current generation identity when authenticated selftest answers are read" begin
    # Given: the generator-owned stored-answer entrypoint.
    core = Kamerton
    bytes = core._runner_read_selftest_inventory()
    # When: the strict reader validates the current generated document.
    inventory = core._runner_selftest_inventory(bytes)
    generation = Dict(inventory["generation_identity"].members)
    # Then: generator/inputs and consumed meanings survive without static source pins.
    @test Set(keys(generation)) == Set((
        "canonical_numerics_id",
        "generator_id",
        "input_files",
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
    ))
    @test !isempty(generation["canonical_numerics_id"])
    @test !isempty(generation["generator_id"])
    @test !isempty(generation["input_files"])
    versions = core._JsonObject(
        Pair{String,Any}[
            category => generation[category] for
            category in ("spec_versions", "file_format_versions", "protocol_versions")
        ],
    )
    @test core._runner_version_maps(versions) == core._runner_consumed_versions()
    @test core._canonical_json(inventory) == bytes
end

@testset "Should refuse unknown generation fields when stored answers carry extra metadata" begin
    # Given: the current document with an unexpected extra generation field.
    core = Kamerton
    bytes = core._runner_read_selftest_inventory()
    document = Dict(core._parse_json(bytes).members)
    generation = Dict(document["generation_identity"].members)
    generation["unknown_generation_field"] = "a"^40
    document["generation_identity"] = generation
    # When: closed generation validation consumes the altered metadata.
    # Then: closed validation refuses any unexpected field in generation_identity.
    @test_throws RunnerError core._runner_selftest_inventory(core._canonical_json(document))
end

@testset "Should refuse alternate answer files when their bytes match the generated entrypoint" begin
    # Given: byte-identical data at a caller-selected path.
    core = Kamerton
    bytes = core._runner_read_selftest_inventory()
    mktempdir() do directory
        path = joinpath(directory, "unbound-inventory.json")
        write(path, bytes)
        # When: the existing file reader receives that alternate path.
        # Then: it refuses even byte-identical current input, rather than opening a loose alias.
        @test_throws RunnerError core._runner_read_selftest_inventory(path)
    end
end

@testset "Should refuse unknown snapshot fields when a snapshot omits version categories" begin
    # Given: a caller-authored snapshot projection with unrecognized keys and no version categories.
    core = Kamerton
    snapshot = Dict(
        "unknown_field_a" => "a"^64,
        "unknown_field_b" => "b"^64,
        "unknown_field_c" => "c"^64,
    )
    # When: the actual gradient/cache admission seam checks current consumed semantic maps.
    # Then: unrecognized keys without required version categories are refused.
    @test_throws RunnerError core._runner_require_snapshot_versions(snapshot)
end
