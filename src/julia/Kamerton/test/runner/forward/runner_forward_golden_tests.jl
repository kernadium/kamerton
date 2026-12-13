# Ordinary forward end to end on the host route over the four graph-only golden cells
# (case1_benign_graph_v1: roster 1a MSE with output bias, roster 1b
# cross-entropy without it; bf16 and fp32). The bf16 cells are the suite's mandatory conformance
# cells and use the existing stamped comparison, not scalar-order exactness. FP32 distances are
# diagnostic observations, not tolerance verdicts. Accuracy is unestablished until the existing
# stamped canonical comparator checks the actual outputs. No local limit replaces it. When
# KAMERTON_FORWARD_GOLDEN_OUTPUT names a directory, every cell's published packs are kept there.
const FORWARD_GOLDEN_ROOT = normpath(joinpath(@__DIR__, "../../../../../.."))
isdefined(@__MODULE__, :calibrated_published_graph_judgment) ||
    include("../../calibrated/calibrated_graph_test_support.jl")
const FORWARD_GOLDEN_PACK =
    ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")
const FORWARD_GOLDEN_BF16_ROSTERS = ("1a", "1b")
const FORWARD_GOLDEN_CELLS = Tuple(
    (roster_id, numeric_mode) for roster_id in FORWARD_GOLDEN_BF16_ROSTERS for
    numeric_mode in ("bf16", "fp32")
)

forward_golden_members(value) = Dict(value.members)
forward_golden_json(bytes) = Kamerton._parse_json(Vector{UInt8}(bytes))

"""Role => bytes for one golden cell, authenticated from the canonical status locator."""
function forward_golden_cell(roster_id, numeric_mode)
    return authenticated_golden_case_bytes(
        roster_id,
        numeric_mode;
        expected_case_id = "case1_benign_graph_v1",
        case_error_message = "golden roster $roster_id is not a graph cell",
    )
end

"""The golden model and workload under the host route in the cell's numeric mode."""
function forward_golden_request(
    golden,
    roster_id,
    numeric_mode;
    with_target = true,
    extra_outputs = (),
)
    bytes = golden["configuration"]
    record = authenticated_configuration_fixture(bytes)
    compute = Symbol(numeric_mode)
    execution = ExecutionConfiguration(
        engine_id = "julia",
        backend_id = "cpu_blas",
        provider_id = "julia_project_owned_blas",
        configuration_id = "golden_forward_$(roster_id)_$(numeric_mode)",
        target_id = "native",
        device_id = "cpu",
        master_dtype = :fp32,
        compute_dtype = compute,
        accumulation_dtype = :fp32,
        storage_dtype = compute,
        materialization_permission = "none",
    )
    workload =
        with_target ? record.workload_configuration :
        WorkloadConfiguration(
            batch_size = record.workload_configuration.batch_size,
            loss_identity = nothing,
        )
    configuration = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = record.model_configuration,
        workload_configuration = workload,
        optimizer_configuration = nothing,
        execution_configuration = execution,
    )
    roles = (
        ("parameters", "initial_parameters"),
        ("input", "logical_input"),
        (with_target ? (("target", "logical_target"),) : ())...,
    )
    sources = Tuple(
        RunnerArtifactPayload(
            RunnerOutputDeclaration(name, FORWARD_GOLDEN_PACK..., "$name.tensorpack"),
            golden[role],
        ) for (name, role) in roles
    )
    outputs = (
        Tuple(
            RunnerOutputDeclaration(name, FORWARD_GOLDEN_PACK..., "out/$name.tensorpack") for name in (with_target ? ("output", "loss") : ("output",))
        )...,
        extra_outputs...,
    )
    document = request_document(
        verb = "forward",
        request_id = "golden-forward-$(roster_id)-$(numeric_mode)",
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(source.reference for source in sources),
        expected_outputs = outputs,
    )
    document["requested_execution"] = execution_document(execution)
    return parse_request(Kamerton._canonical_json(document)), sources
end

"""Run the ordinary file path in `directory`; return the exit code and every published file."""
function forward_golden_run(request, sources, directory)
    mkpath(joinpath(directory, "out"))
    write(joinpath(directory, "request.json"), request.canonical_json)
    for source in sources
        write(joinpath(directory, source.reference.path), source.bytes)
    end
    exit_code = Kamerton._runner_ordinary_process(
        request,
        directory,
        "out/report.json";
        executor = Kamerton._RunnerForwardExecutor(),
    )
    published = Dict(
        name => read(joinpath(directory, "out", name)) for
        name in readdir(joinpath(directory, "out"))
    )
    return (; exit_code, published)
end

function forward_golden_records(bytes)
    payload = Vector{UInt8}(bytes)
    records = read_tensor_pack(
        payload;
        expected_sha256 = bytes2hex(Kamerton.sha256(payload)),
        resource_budget = TensorPackResourceBudget(
            maximum_file_byte_count = length(payload),
            maximum_tensor_count = 64,
            maximum_total_payload_byte_count = length(payload),
        ),
    )
    return Dict(record.name => record for record in records)
end

forward_golden_payload(record) = Vector{UInt8}(record.payload_storage)

"""One canonical row-major view over a golden record's stored elements."""
function forward_golden_view(record)
    payload = forward_golden_payload(record)
    values =
        record.dtype === Kamerton.BF16 ? BFloat16.(reinterpret(UInt16, payload)) :
        record.dtype === Kamerton.FP32 ? collect(reinterpret(Float32, payload)) :
        collect(reinterpret(UInt32, payload))
    shape = record.shape
    return canonical_tensor_view(values, shape)
end

function _forward_golden_matrix(record)
    view = forward_golden_view(record)
    rows, cols = Int(record.shape[1]), Int(record.shape[2])
    record.dtype === Kamerton.BF16 && return Core.BFloat16[
        reinterpret(Core.BFloat16, view[r, c].bits) for r = 1:rows, c = 1:cols
    ]
    return Float32[view[r, c] for r = 1:rows, c = 1:cols]
end

"""The configured loss kernel over the given output store and the golden stored target."""
function forward_golden_loss_oracle(output_record, golden)
    target = only(values(forward_golden_records(golden["effective_target"])))
    out_mat = _forward_golden_matrix(output_record)
    loss = if target.dtype === Kamerton.UINT32
        target_view = forward_golden_view(target)
        onehot = zeros(Float32, size(out_mat)...)
        for r = 1:size(out_mat, 1)
            onehot[r, Int(target_view[r])+1] = 1.0f0
        end
        Float32(Kamerton.compute_softmax_ce_loss(out_mat, onehot))
    else
        Float32(Kamerton.compute_mse_loss(out_mat, _forward_golden_matrix(target)))
    end
    return reinterpret(UInt32, loss)
end

forward_golden_word(record) = only(reinterpret(UInt32, forward_golden_payload(record)))

function forward_golden_keep(roster_id, numeric_mode, published)
    destination = get(ENV, "KAMERTON_FORWARD_GOLDEN_OUTPUT", "")
    isempty(destination) && return nothing
    cell = joinpath(destination, "$(roster_id)-$(numeric_mode)")
    mkpath(cell)
    for name in ("output.tensorpack", "loss.tensorpack", "report.json")
        write(joinpath(cell, name), published[name])
    end
    return nothing
end

@testset "Should publish the golden output and its loss when golden cell [$roster_id/$numeric_mode] is forwarded" for (
        roster_id,
        numeric_mode,
    ) in FORWARD_GOLDEN_CELLS
    # Given: the golden cell's model, workload and source objects as one host-route request
    golden = forward_golden_cell(roster_id, numeric_mode)
    request, sources = forward_golden_request(golden, roster_id, numeric_mode)
    bare_request, bare_sources =
        forward_golden_request(golden, roster_id, numeric_mode; with_target = false)

    # When: the ordinary file path forwards the cell twice with a target, once without one
    # Then: own repetition, stamped output and exact loss composition have separate controls.
    first, second, bare = mktempdir() do first_directory
        mktempdir() do second_directory
            mktempdir() do bare_directory
                (
                    forward_golden_run(request, sources, first_directory),
                    forward_golden_run(request, sources, second_directory),
                    forward_golden_run(bare_request, bare_sources, bare_directory),
                )
            end
        end
    end
    forward_golden_keep(roster_id, numeric_mode, first.published)

    @testset "Should publish repeatable artifacts when the cell runs with and without a target" begin
        # Given: the three ordinary executions over identical parameters and input.
        # When: their published artifacts and success reports are inspected.
        # Then: the target adds only its loss, and the same request has identical bytes.
        @test first.exit_code == 0 && bare.exit_code == 0
        @test sort(collect(keys(first.published))) ==
              ["loss.tensorpack", "output.tensorpack", "report.json"]
        @test sort(collect(keys(bare.published))) == ["output.tensorpack", "report.json"]
        @test first.published == second.published
        report = forward_golden_members(forward_golden_json(first.published["report.json"]))
        @test report["status"] == "success" &&
              report["refusal"] === nothing &&
              report["capabilities"] === nothing
        provenance = forward_golden_members(report["provenance"])
        @test Set(keys(provenance)) == Set((
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        )) && isempty(provenance["snapshots"])
    end

    expected_forward = forward_golden_records(golden["phase01_expected_forward"])
    site = haskey(expected_forward, "prediction") ? "prediction" : "logits"
    output = forward_golden_records(first.published["output.tensorpack"])
    @testset "Should preserve output store schema and bare-request bytes when the cell runs" begin
        # Given: the golden reference and the actual published output stores.
        # When: the published output tensorpack is decoded alongside the bare request.
        # Then: record key, dtype, shape and bare-request bytes match; distances are logged as diagnostics.
        @test collect(keys(output)) == ["output"]
        @test output["output"].dtype === expected_forward[site].dtype
        @test output["output"].shape == expected_forward[site].shape
        @test first.published["output.tensorpack"] == bare.published["output.tensorpack"]
        distances = stored_float_distances(output["output"], expected_forward[site])
        println(
            "GOLDEN_FORWARD $roster_id/$numeric_mode output_vs_$site elements=",
            length(distances),
            " exact=",
            count(iszero, distances),
            " max_distance=",
            maximum(distances),
        )
    end

    @testset "Should compose the declared loss when the published stores are its inputs" begin
        # Given: the output stores and the configured independent loss oracle.
        # When: the ordinary published loss is decoded.
        # Then: its exact kernel composition holds; reference distance is only evidence.
        loss = forward_golden_records(first.published["loss.tensorpack"])
        @test collect(keys(loss)) == ["loss"] &&
              loss["loss"].dtype === Kamerton.FP32 &&
              loss["loss"].shape == ()
        @test forward_golden_word(loss["loss"]) ==
              forward_golden_loss_oracle(output["output"], golden)
        golden_loss = forward_golden_records(golden["phase01_expected_backward"])["loss"]
        println(
            "GOLDEN_FORWARD $roster_id/$numeric_mode loss observed=",
            string(forward_golden_word(loss["loss"]); base = 16),
            " golden=",
            string(forward_golden_word(golden_loss); base = 16),
            " distance=",
            only(stored_float_distances(loss["loss"], golden_loss)),
        )
    end
end

@testset "Should judge the bf16 stored output when the existing cell stamp covers [$roster_id/bf16]" for roster_id in
                                                                                                         FORWARD_GOLDEN_BF16_ROSTERS
    # Given: the golden bf16 cell and its authenticated host-route forward request.
    golden = forward_golden_cell(roster_id, "bf16")
    request, sources = forward_golden_request(golden, roster_id, "bf16")

    # When: the ordinary file path forwards the cell and publishes output.tensorpack.
    run = mktempdir(directory -> forward_golden_run(request, sources, directory))

    # Then: the stamped canonical comparator judges the published bf16 output store.
    @test run.exit_code == 0
    output = forward_golden_records(run.published["output.tensorpack"])
    judgment = calibrated_published_graph_judgment(
        roster_id,
        "phase01",
        "forward",
        Dict("output_projection" => output["output"]),
    )
    assert_calibrated_comparison_pass(judgment)
    println("GOLDEN_FORWARD_COMPARISON $roster_id/bf16 ", judgment)
end

@testset "Should reproduce the in-process golden forward bytes when a fresh host process answers" begin
    # Given: golden cell 1b in bf16 with its target, laid out as request files in a build directory
    golden = forward_golden_cell("1b", "bf16")
    request, sources = forward_golden_request(golden, "1b", "bf16")
    # When: the executable adapter forwards the same files in a fresh process
    result = run_fresh_host_runner_case("forward", request, sources, forward_golden_run)

    # Then: no prose on either stream, and every published byte equals the in-process run
    @test result.process.exit_code == 0
    @test isempty(result.process.stdout) && isempty(result.process.stderr)
    @test result.actual == result.expected.published
end

@testset "Should publish the retained activation cache when a golden cell asks for it" begin
    # Given: golden cell 1a in bf16 declaring the independently optional activation cache
    golden = forward_golden_cell("1a", "bf16")
    cache = RunnerOutputDeclaration(
        "activation_cache",
        FORWARD_GOLDEN_PACK...,
        "out/activation_cache.tensorpack",
    )
    request, sources =
        forward_golden_request(golden, "1a", "bf16"; extra_outputs = (cache,))

    # When: the ordinary file path admits the request
    run = withenv(backward_source_environment()...) do
        mktempdir(directory -> forward_golden_run(request, sources, directory))
    end

    # Then: the prediction and retained cache are published with their original snapshot.
    report = forward_golden_members(forward_golden_json(run.published["report.json"]))
    @test run.exit_code == 0 && haskey(run.published, "activation_cache.tensorpack")
    @test length(forward_golden_members(report["provenance"])["snapshots"]) == 1
    @test report["refusal"] === nothing
end
