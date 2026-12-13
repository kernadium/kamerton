# Protocol-only controls: no backend imports or numerical route qualification.
struct UnadmittedSelftestExecutor <: AbstractRunnerExecutor end

function runner_boundary_cache_metadata()
    core = Kamerton
    return Dict{String,Any}(
        "schema" => "kamerton.julia_reactant_cache/v1",
        "configuration" => core._parse_json(
            serialize_configuration(
                canonical_configuration_record(include_optimizer = true),
            ),
        ),
        "parameter_generation_id" => repeat("a", 64),
        "parameter_fingerprint_sha256" => repeat("b", 64),
        "batch_identity" => "boundary-batch",
        "integrity_digest" => repeat("c", 64),
    )
end

function runner_boundary_cache_artifact(records)
    output = RunnerOutputDeclaration(
        "activation_cache",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "out/cache.tensorpack",
    )
    return RunnerArtifactPayload(output, write_tensor_pack(records))
end

@testset "Should reject corrupted cache metadata when authenticated transport reaches decoding [$id]" for (
    id,
    expected_message,
) in (
    ("missing-row", "metadata is missing"),
    ("storage-dtype", "invalid storage shape"),
    ("noncanonical", "not canonical"),
    ("missing-field", "cache metadata"),
    ("unknown-schema", "version is unsupported"),
    ("parameter_generation_id", "not a digest"),
    ("parameter_fingerprint_sha256", "not a digest"),
    ("integrity_digest", "not a digest"),
    ("batch-type", "not a string"),
    ("batch-value", "batch identity"),
    ("no-workload", "origin has no workload"),
)
    # Given: valid cache metadata and one precisely identified semantic corruption
    core = Kamerton
    metadata = runner_boundary_cache_metadata()
    if id == "missing-field"
        delete!(metadata, "schema")
    elseif id == "unknown-schema"
        metadata["schema"] = "unsupported-cache/v99"
    elseif id in
           ("parameter_generation_id", "parameter_fingerprint_sha256", "integrity_digest")
        metadata[id] = "invalid-digest"
    elseif id == "batch-type"
        metadata["batch_identity"] = 1
    elseif id == "batch-value"
        metadata["batch_identity"] = ""
    elseif id == "no-workload"
        metadata["configuration"] = core._parse_json(
            serialize_configuration(
                canonical_configuration_record(include_optimizer = false),
            ),
        )
    end
    bytes = core._canonical_json(metadata)
    id == "noncanonical" && push!(bytes, 0x0a)
    name = id == "missing-row" ? "other" : "metadata"
    row =
        id == "storage-dtype" ?
        TensorRecord(; name, dtype = core.FP32, shape = (1,), payload = zeros(UInt8, 4)) :
        TensorRecord(; name, dtype = core.UINT8, shape = (length(bytes),), payload = bytes)
    artifact = runner_boundary_cache_artifact((row,))
    # When: digest-authenticated TensorPack bytes reach the existing native cache reader
    failure = captured_test_failure(() -> core._runner_cache_decode(artifact))
    # Then: semantic corruption retains its cache-encoding failure, not capability refusal
    @test failure isa RunnerError
    @test failure.code === :invalid_cache_encoding
    @test occursin(expected_message, failure.message)
end

@testset "Should retain exact stores when valid cache metadata and inventory are decoded" begin
    # Given: canonical metadata and a single finite fp32 tensor with an exact expected inventory
    core = Kamerton
    metadata = runner_boundary_cache_metadata()
    bytes = core._canonical_json(metadata)
    row = TensorRecord(
        name = "metadata",
        dtype = core.UINT8,
        shape = (length(bytes),),
        payload = bytes,
    )
    tensor = TensorRecord(
        name = "value",
        dtype = core.FP32,
        shape = (1,),
        payload = zeros(UInt8, 4),
    )
    expected = (("value", core.FP32, (UInt64(1),)),)
    # When: the native transport and tensor-view decoder consume the clean control
    decoded = core._runner_cache_decode(runner_boundary_cache_artifact((row,)))
    views = core._runner_cache_tensor_views(nothing, (tensor,); expected)
    # Then: configured workload and exact payload survive without graph execution
    @test decoded.metadata["batch_identity"] == "boundary-batch"
    @test decoded.configuration.workload_configuration isa WorkloadConfiguration
    @test Set(keys(views)) == Set(("value",))
end

@testset "Should refuse an altered cache inventory when retained tensor views are admitted [$id]" for (
    id,
    dtype,
    shape,
    expected_message,
) in (
    ("missing", Kamerton.FP32, (UInt64(1),), "inventory is incomplete"),
    ("dtype", Kamerton.UINT32, (UInt64(1),), "store dtype or shape differs"),
    ("shape", Kamerton.FP32, (UInt64(1), UInt64(1)), "store dtype or shape differs"),
)
    # Given: the same expected inventory and one missing or substituted record
    core = Kamerton
    tensor = TensorRecord(
        name = "value",
        dtype = dtype,
        shape = shape,
        payload = zeros(UInt8, 4),
    )
    records = id == "missing" ? () : (tensor,)
    expected = (("value", core.FP32, (UInt64(1),)),)
    # When: the native cache reader checks complete inventory before returning any view
    failure = captured_test_failure() do
        core._runner_cache_tensor_views(nothing, records; expected)
    end
    # Then: both missing membership and incorrect dtype/shape have exact encoding refusals
    @test failure isa RunnerError
    @test failure.code === :invalid_cache_encoding
    @test occursin(expected_message, failure.message)
end

@testset "Should refuse unknown selftest executors when no ordinary route is admitted" begin
    # Given: an authenticated selftest request and an executor with no concrete admission
    core = Kamerton
    request = make_request(verb = "selftest")
    executor = UnadmittedSelftestExecutor()
    # When: the neutral selftest entry resolves admission before fixture products
    result = core._runner_execute_selftest(executor, request)
    error = Dict(
        Dict(core._parse_json(core._runner_bytes(result.report_bytes)).members)["error"].members,
    )
    # Then: the request is refused without any backend or fixture execution
    @test result.exit_code == 1
    @test isempty(result.outputs)
    @test error["reason_code"] == "operation_not_implemented"
    @test occursin("not an admitted ordinary route", error["message"])
end

@testset "Should retain generator inputs when selftest provenance is read" begin
    # Given: the generated inventory with its current generator/input declaration.
    core = Kamerton
    bytes = core._runner_read_selftest_inventory()
    inventory = core._runner_selftest_inventory(bytes)
    generation = Dict(inventory["generation_identity"].members)
    # When: the native reader validates the closed generation metadata.
    # Then: generator and input names survive; unexpected metadata fields are rejected.
    @test !isempty(generation["generator_id"])
    @test !isempty(generation["input_files"])
    @test core._canonical_json(inventory) == bytes
    fixture = deepcopy(inventory)
    fixture["generation_identity"] =
        merge(generation, Dict("unknown_metadata_field" => "a"^64))
    @test_throws RunnerError core._runner_selftest_inventory(core._canonical_json(fixture))
end

@testset "Should reject a foreign judging rule when a tolerance asset is read" begin
    # Given: a current rule name after runtime payload authentication.
    core = Kamerton
    asset = Dict("tolerance_decision_id" => "TOL-001")
    @test core._runner_require_selftest_asset_generation(asset) === nothing
    # When: the asset names an unrelated rule.
    asset["tolerance_decision_id"] = "foreign"
    # Then: grammar refuses unrecognized tolerance decision IDs.
    @test_throws RunnerError core._runner_require_selftest_asset_generation(asset)
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
@testset "Should retain canonical host layout when runner values have $id storage" for (
    id,
    values,
    dtype,
) in (
    ("fp32", Float32[1, 2, 3, 4, 5, 6], Kamerton.FP32),
    ("bf16", BFloat16.(Float32[1, 2, 3, 4, 5, 6]), Kamerton.BF16),
    ("uint32", UInt32[1, 2, 3, 4, 5, 6], Kamerton.UINT32),
)
    # Given: decoded row-major values and an exact two-by-three logical extent
    shape = (UInt64(2), UInt64(3))
    # When: the shared transport helper wraps the original host storage
    view = Kamerton._runner_canonical_tensor_view(values, shape, dtype)
    # Then: descriptor fields and indexing preserve the same no-transform row-major layout
    @test view.shape_dimensions == shape
    @test view.strides_elements == (UInt64(3), UInt64(1))
    @test view.storage_offset_elements == 0
    @test view.storage_extent_elements == length(values)
    @test view.axis_order == (UInt8(0), UInt8(1))
    @test view.transform == NormalizedLayoutTransform((0, 1), (1, 1))
    @test view.element_dtype === dtype
    @test view[1, 2] == values[2]
    @test view[2, 1] == values[4]
end
