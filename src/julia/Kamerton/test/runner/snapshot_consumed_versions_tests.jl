@testset "Should project semantic meanings when shared Julia reads its source declaration" begin
    # Given: the one neutral source-owned declaration, not any installed rule digest.
    core = Kamerton
    path = joinpath(core._runner_repository_root(), "spec/assets/consumed-versions.json")
    bytes = read(path)
    document = core._parse_json(bytes)
    # When: the native source declaration is decoded independently of any backend.
    versions = core._runner_consumed_versions()
    # Then: all and only Julia's actually interpreted meanings survive canonically.
    @test core._canonical_json(versions) == bytes
    for category in keys(core._RUNNER_CONSUMED_VERSION_KEYS)
        @test sort(collect(keys(versions[String(category)]))) ==
              collect(getfield(core._RUNNER_CONSUMED_VERSION_KEYS, category))
    end
    @test versions["file_format_versions"]["activation_cache"] == "activation_cache_v1"
    @test versions["file_format_versions"]["optimizer_q8"] ==
          "dynamic_blockwise_q8_moment_tensors_v1"
    @test haskey(versions["file_format_versions"], "suite_manifest")
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should admit nullable public claims when an inline producer source is parsed" begin
    # Given: the existing closed inline source grammar, not authentication by native Git.
    core = Kamerton
    producer = Dict{String,Any}(
        "implementation" => Dict(
            "projection_id" => "julia",
            "family_id" => "julia",
            "engine_id" => nothing,
            "registered" => false,
        ),
        "source" => Dict{String,Any}(
            "commit" => nothing,
            "tree" => "a"^64,
            "roots" => Any["src/julia/Kamerton"],
        ),
    )
    parsed(value) = Dict(core._parse_json(core._canonical_json(value)).members)
    # When: the actual native inline source reader checks nullable public-commit syntax.
    paths = core._runner_validate_snapshot_source_identity(parsed(producer))
    # Then: source claims survive without inventing a public revision; malformed claims still refuse.
    @test paths(["src/julia/Kamerton"])
    producer["source"]["commit"] = "b"^64
    @test core._runner_validate_snapshot_source_identity(parsed(producer)) isa Function
    producer["source"]["commit"] = "private-label"
    @test_throws ConfigurationError core._runner_validate_snapshot_source_identity(
        parsed(producer),
    )
end

@testset "Should publish the current cache type when the actual cache snapshot constructor executes" begin
    # Given: a small authenticated TensorPack and explicit metadata, without graph/device execution.
    core = Kamerton
    model = ModelConfiguration(
        input_width = 2,
        model_width = 2,
        intermediate_width = 2,
        block_count = 1,
        output_width = 2,
        output_bias = true,
        rms_epsilon = 1.0e-5,
    )
    bytes = write_tensor_pack((
        TensorRecord(
            name = "cache",
            dtype = core.FP32,
            shape = (UInt64(1),),
            payload = UInt8[0, 0, 0, 0],
        ),
    ))
    digest = bytes2hex(core.sha256(bytes))
    artifact = RunnerArtifactPayload(
        RunnerArtifactReference(
            "activation_cache",
            core._RUNNER_TENSORPACK_IDENTITY...,
            "cache.tpk",
            UInt64(length(bytes)),
            digest,
        ),
        bytes,
    )
    metadata = Dict{String,Any}(
        "configuration" => core._parse_json(
            core._canonical_json(
                Dict("execution_configuration" => Dict("fixture" => "execution")),
            ),
        ),
        "parameter_generation_id" => "a"^64,
        "parameter_fingerprint_sha256" => "b"^64,
    )
    # When: the ordinary cache publisher reauthenticates its actual payload inventory.
    snapshot = core._runner_cache_snapshot(
        (; model_configuration = model),
        metadata,
        artifact,
        Dict("sha256" => "c"^64),
        Dict("fixture" => "producer"),
        core._runner_consumed_versions(),
    )
    # Then: the sole new cache type is used and actual payload/configuration facts remain bound.
    @test snapshot["snapshot_identity"]["type"] == "activation_cache_v1"
    @test snapshot["file_format_versions"]["activation_cache"] == "activation_cache_v1"
    @test snapshot["payload_inventory_identity"]["artifact"]["sha256"] == digest
    @test snapshot["parameter_generation_id"] == "a"^64
    @test snapshot["target_artifact_identity"] === nothing
end

@testset "Should refuse rule-like identities when a semantic map contains $label" for (
    label,
    identifier,
) in (
    ("empty", ""),
    ("numeric-revision", "12"),
    ("sha1-digest", "a"^40),
    ("sha256-digest", "b"^64),
    ("whitespace", "has space"),
)
    # Given: a canonical category object with an invalid semantic identity.
    core = Kamerton
    versions = core._runner_consumed_versions()
    versions["spec_versions"]["graph"] = identifier
    # When: the native version-map grammar consumes it.
    # Then: opaque rule revisions/digests cannot substitute for actual semantic identifiers.
    @test_throws RunnerError core._runner_version_maps(
        core._parse_json(core._canonical_json(versions)),
    )
end

@testset "Should enforce used keys when a snapshot carries source-owned semantic maps" begin
    # Given: the native shared version helper, with no stored-answer generation conversion.
    core = Kamerton
    versions = core._runner_consumed_versions()
    parsed(value) = core._parse_json(core._canonical_json(value))
    # When: the current exact snapshot maps are admitted.
    # Then: missing/unknown/changed-used meanings fail without rewriting original facts.
    @test core._runner_require_version_maps(parsed(versions)) === nothing
    for (category, key, replacement) in (
        ("spec_versions", "graph", "other_graph_v1"),
        ("file_format_versions", "optimizer_q8", "other_optimizer_q8_v1"),
        ("protocol_versions", "engine", "other_engine_v1"),
        ("file_format_versions", "unknown_format", "unknown_v1"),
    )
        changed = deepcopy(versions)
        changed[category][key] = replacement
        @test_throws RunnerError core._runner_require_version_maps(parsed(changed))
    end
    missing = deepcopy(versions)
    delete!(missing["spec_versions"], "graph")
    @test_throws RunnerError core._runner_require_version_maps(parsed(missing))
    unknown = deepcopy(versions)
    unknown["unexpected"] = Dict("extra" => "extra_v1")
    @test_throws RunnerError core._runner_require_version_maps(parsed(unknown))
    # The shared Julia family currently interprets every neutral key. Exercise the
    # private subset policy explicitly: a known but unconsumed meaning stays opaque.
    subset = deepcopy(versions)
    delete!(subset["file_format_versions"], "suite_manifest")
    unused = deepcopy(versions)
    unused["file_format_versions"]["suite_manifest"] = "other_unused_meaning_v1"
    @test core._runner_require_version_maps(
        parsed(unused);
        expected = subset,
        exact = false,
    ) === nothing
    @test_throws RunnerError core._runner_require_version_maps(
        parsed(unused);
        expected = subset,
    )
end

@testset "Should treat source values as claims when a public commit is absent or malformed" begin
    # Given: private orchestration claims, never native Git or authentication by environment.
    core = Kamerton
    for tree in ("a"^40, "b"^64)
        # When: a consumed tree is supplied with no designated public commit.
        context = withenv(
            core._RUNNER_SOURCE_TREE_VARIABLE => tree,
            core._RUNNER_SOURCE_COMMIT_VARIABLE => nothing,
        ) do
            core._runner_source_context()
        end
        # Then: the tree claim survives but no private checkout commit is invented.
        @test context == (; commit = nothing, tree)
    end
    for (tree, commit) in (("0"^40, nothing), ("A"^40, nothing), ("a"^40, "bad"))
        withenv(
            core._RUNNER_SOURCE_TREE_VARIABLE => tree,
            core._RUNNER_SOURCE_COMMIT_VARIABLE => commit,
        ) do
            @test_throws RunnerError core._runner_source_context()
        end
    end
end

@testset "Should publish only current maps when a graph snapshot record is constructed" begin
    # Given: backend-free explicit snapshot facts and the source-owned version projection.
    core = Kamerton
    model = ModelConfiguration(
        input_width = 2,
        model_width = 2,
        intermediate_width = 2,
        block_count = 1,
        output_width = 2,
        output_bias = true,
        rms_epsilon = 1.0e-5,
    )
    versions = core._runner_consumed_versions()
    # When: the same record constructor used by cache/gradient/diagnostic producers executes.
    snapshot = core._runner_graph_snapshot_record(
        execution = Dict("fixture" => "execution"),
        configuration_digest = "a"^64,
        model = model,
        generation_id = "b"^64,
        fingerprint = "c"^64,
        input_identity = Dict("sha256" => "d"^64),
        target_identity = nothing,
        producer = Dict("fixture" => "producer"),
        producer_verb = "forward",
        payload_inventory = Dict("sha256" => "e"^64),
        versions = versions,
        phase = "forward",
        snapshot_type = versions["file_format_versions"]["activation_cache"],
        payload_name = "activation_cache",
    )
    # Then: semantic version categories are recorded and every supplied actual fact remains unchanged.
    for category in keys(versions)
        @test snapshot[category] == versions[category]
    end
    @test Set(keys(snapshot)) == Set((
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
        "configuration_sha256",
        "parameter_inventory_sha256",
        "parameter_generation_id",
        "parameter_fingerprint_sha256",
        "optimizer_state_identity",
        "prng_identity",
        "input_artifact_identities",
        "target_artifact_identity",
        "execution_identities",
        "producer_identity",
        "snapshot_identity",
        "payload_inventory_identity",
    ))
    @test snapshot["snapshot_identity"]["type"] == "activation_cache_v1"
    @test snapshot["configuration_sha256"] == "a"^64
    @test snapshot["parameter_generation_id"] == "b"^64
    @test snapshot["parameter_fingerprint_sha256"] == "c"^64
    @test snapshot["input_artifact_identities"] == Any[Dict("sha256" => "d"^64)]
    @test snapshot["payload_inventory_identity"] == Dict("sha256" => "e"^64)
end
