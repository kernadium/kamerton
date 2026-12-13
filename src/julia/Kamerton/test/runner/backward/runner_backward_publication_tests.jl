"""Compute a reference for the runner's serialization using the in-memory OpenBLAS API."""
function native_backward_for_publication(configuration, parameters, inputs)
    operands = native_graph_operands(configuration, parameters, inputs)
    return Kamerton.compute_graph_backward(
        Kamerton.cpu_blas_backend(),
        operands.host_params,
        operands.input_host,
        operands.target_host,
        operands.loss_kind,
        operands.rms_epsilon,
    )
end

# Expected wire names for this one-block biased fixture, independent of the publisher.
function fixture_gradient_arrays(gradients)
    block = only(gradients.blocks)
    return Dict(
        "input_projection.weight" => gradients.input_weight,
        "blocks.00000000.normalization_scale" => block.normalization_scale,
        "blocks.00000000.up_projection.weight" => block.up_weight,
        "blocks.00000000.gate_projection.weight" => block.gate_weight,
        "blocks.00000000.down_projection.weight" => block.down_weight,
        "final_normalization.normalization_scale" => gradients.final_scale,
        "output_projection.weight" => gradients.output_weight,
        "output_projection.bias" => gradients.output_bias,
    )
end

native_wire_words(values::AbstractVector{Float32}) = reinterpret(UInt32, values)
function native_wire_words(values::AbstractMatrix{Storage}) where {Storage}
    word = Storage === Float32 ? UInt32 : UInt16
    return [
        reinterpret(word, values[row, column]) for row in axes(values, 1) for
        column in axes(values, 2)
    ]
end

@testset "Should publish engine-exact backward outputs when a graph-only $loss request runs with bf16=$bf16" for loss in
                                                                                                                 (
        :mean_squared_error,
        :softmax_cross_entropy,
    ),
    bf16 in (false, true)
    # Given: current configuration, bare graph-only parameters and original source artifacts.
    request, configuration, parameters, inputs = runner_backward_fixture(; loss, bf16)
    reference = native_backward_for_publication(configuration, parameters, inputs)

    # When: the ordinary host route runs forward and backward privately over the same sources.
    result = runner_backward_execute(request, inputs)

    # Then: both declared packs decode to exactly the engine's loss, input gradient and gradients.
    @test result.exit_code == 0
    @test [output.reference.name for output in result.outputs] == ["backward_output", "gradient_snapshot"]
    backward_output = backward_records(result.outputs[1])
    @test sort(collect(keys(backward_output))) == ["input_gradient", "loss"]
    @test backward_output["loss"].dtype === Kamerton.FP32 &&
          backward_output["loss"].shape == ()
    @test only(record_bits(backward_output["loss"])) == reinterpret(UInt32, reference.loss)
    @test backward_output["input_gradient"].dtype === (bf16 ? Kamerton.BF16 : Kamerton.FP32)
    @test backward_output["input_gradient"].shape == (UInt64(1), UInt64(2))
    @test record_bits(backward_output["input_gradient"]) ==
          native_wire_words(reference.input_gradient)
    gradients = backward_records(result.outputs[2])
    expected = fixture_gradient_arrays(reference.param_gradients)
    @test keys(gradients) == keys(expected)
    for (name, values) in expected
        record = gradients[name]
        @test record.dtype === Kamerton.FP32
        @test record.shape == UInt64.(size(values))
        @test record_bits(record) == native_wire_words(values)
    end
    @test Kamerton._authenticate_runner_result(request, result, nothing) === nothing
end

@testset "Should reproduce its own fp32 backward bytes when the same original sources run twice" begin
    # Given: the scalar-order case; scalar-order words are informational only.
    # loss [0x3ccd0333]; input gradient [0x3d1b715f, 0x3d89d9cd];
    # output-bias gradient [0x3d112a2e, 0xbe623309]. No BLAS accuracy claim follows.
    request, _, _, inputs = runner_backward_fixture(input_values = Float32[0.25, -0.5])
    # When: the only ordinary CPU implementation answers two independent executions.
    first = runner_backward_execute(request, inputs)
    second = runner_backward_execute(request, inputs)
    # Then: both successful executions must produce identical output bytes.
    @test first.exit_code == 0 && second.exit_code == 0
    @test first.outputs == second.outputs
end

@testset "Should bind the gradient snapshot to consumed semantic identities when the snapshot is projected" begin
    # Given: a successful backward and independent oracles for each identity it must carry.
    request, configuration, _, inputs = runner_backward_fixture()
    # The neutral declaration is source input, not a hash of today's governing rules.
    expected_versions = backward_members(
        Kamerton._parse_json(
            read(joinpath(BACKWARD_REPOSITORY_ROOT, "spec/assets/consumed-versions.json")),
        ),
    )

    # When: the snapshot is read back from the committed report.
    result = runner_backward_execute(request, inputs)
    provenance = backward_members(backward_report(result)["provenance"])
    snapshot = backward_members(only(provenance["snapshots"]))

    # Then: every member is exact; semantic maps bind actual consumed meanings.
    @testset "Should bind consumed semantic identities when a gradient snapshot is published" begin
        # Given: independently parsed semantic declaration and the successful backward snapshot.
        # When: the report carries its configuration and source-generation identities.
        # Then: the closed wire fields and all consumed semantic meanings agree.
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
        for name in ("spec_versions", "file_format_versions", "protocol_versions")
            @test Kamerton._canonical_json(snapshot[name]) ==
                  Kamerton._canonical_json(expected_versions[name])
        end
        @test snapshot["configuration_sha256"] ==
              bytes2hex(Kamerton.sha256(serialize_configuration(configuration)))
        @test snapshot["parameter_inventory_sha256"] == BACKWARD_TINY_INVENTORY_SHA256
        @test snapshot["parameter_generation_id"] ==
              snapshot["parameter_fingerprint_sha256"] ==
              BACKWARD_SEED_ZERO_GENERATION
        @test snapshot["optimizer_state_identity"] === snapshot["prng_identity"] === nothing
    end
    content(reference) = Dict{String,Any}(
        "name" => reference.name,
        "contract_id" => reference.contract_id,
        "media_type" => reference.media_type,
        "byte_count" => string(reference.byte_count),
        "sha256" => reference.sha256,
    )
    @test backward_json(snapshot["input_artifact_identities"]) ==
          backward_json([content(inputs[2].reference)])
    @test backward_json(snapshot["target_artifact_identity"]) ==
          backward_json(content(inputs[3].reference))
    executions = backward_members(snapshot["execution_identities"])
    requested = execution_document(configuration.execution_configuration)
    @test backward_json(executions["requested_execution"]) ==
          backward_json(executions["resolved_execution"]) ==
          backward_json(requested)
    @test backward_json(snapshot["snapshot_identity"]) == backward_json(
        Dict{String,Any}(
            "producer_verb" => "backward",
            "phase" => "backward",
            "type" => "gradient_snapshot_v1",
            "payload_artifact_name" => "gradient_snapshot",
        ),
    )
    # TENSORPACK-001 layout arithmetic: 32-byte file header; each record has a 32-byte fixed header,
    # 8 bytes per dimension and its name, padded to 64 bytes before its payload.
    offset = 32
    expected_records = Any[]
    for (name, record) in sort(collect(backward_records(result.outputs[2])); by = first)
        offset += 32 + 8 * length(record.shape) + ncodeunits(name)
        offset += mod(-offset, 64)
        byte_count = sizeof(record.payload_storage)
        push!(
            expected_records,
            Dict{String,Any}(
                "name" => name,
                "dtype_code" => 1,
                "shape_dimensions" => Any[string(dimension) for dimension in record.shape],
                "payload_offset_bytes" => string(offset),
                "payload_byte_count" => string(byte_count),
            ),
        )
        offset += byte_count
    end
    @test offset == ncodeunits(result.outputs[2].bytes)
    inventory = backward_members(snapshot["payload_inventory_identity"])
    @test backward_json(inventory["artifact"]) ==
          backward_json(content(result.outputs[2].reference))
    @test backward_json(inventory["records"]) == backward_json(expected_records)
    @test inventory["records_sha256"] ==
          bytes2hex(Kamerton.sha256(Kamerton._canonical_json(expected_records)))
end

@testset "Should name the registered Julia producer when the orchestrator binds its source" begin
    # Given: a backward run with explicit orchestration commit and tree.
    request, _, _, inputs = runner_backward_fixture()

    # When: the producer identity is read from the committed snapshot.
    result = runner_backward_execute(request, inputs)
    snapshot = backward_members(
        only(backward_members(backward_report(result)["provenance"])["snapshots"]),
    )
    producer = backward_members(snapshot["producer_identity"])

    # Then: it names the registered CPU producer and its actual source and dependency lock.
    @test backward_json(producer["implementation"]) == backward_json(
        Dict{String,Any}(
            "projection_id" => "julia",
            "family_id" => "julia",
            "engine_id" => "julia",
            "registered" => true,
        ),
    )
    @test backward_json(producer["source"]) == backward_json(
        Dict{String,Any}(
            "commit" => BACKWARD_SOURCE_COMMIT,
            "tree" => BACKWARD_SOURCE_TREE,
            "roots" => ["src/julia/Kamerton"],
        ),
    )
    @test backward_json(producer["toolchain"]) ==
          backward_json([Dict{String,Any}("name" => "julia", "version" => string(VERSION))])
    relative_manifest = "src/julia/Kamerton/environments/reactant/Manifest.toml"
    manifest = joinpath(BACKWARD_REPOSITORY_ROOT, relative_manifest)
    @test backward_json(producer["dependency_locks"]) == backward_json(
        Dict{String,Any}(
            "files" => [
                Dict{String,Any}(
                    "path" => relative_manifest,
                    "sha256" => bytes2hex(Kamerton.sha256(read(manifest))),
                ),
            ],
            "absence_reason" => nothing,
        ),
    )
    artifacts = backward_members(producer["build_artifacts"])
    owners = (Kamerton, Base.get_extension(Kamerton, :KamertonEnzymeExt))
    origins = [Base.pkgorigins[Base.PkgId(owner)] for owner in owners]
    if all(origin -> origin.cachepath === nothing, origins)
        @test isempty(artifacts["files"]) && !isempty(artifacts["absence_reason"])
    else
        loaded = [
            (string(nameof(owner)), file) for
            (owner, origin) in zip(owners, origins) if origin.cachepath !== nothing for
            file in (origin.cachepath, Base.ocachefile_from_cachefile(origin.cachepath)) if
            isfile(file)
        ]
        expected = sort(
            [
                Dict{String,Any}(
                    "path" =>
                        "compiled/v$(VERSION.major).$(VERSION.minor)/$(owner)/" *
                        basename(file),
                    "sha256" => bytes2hex(open(Kamerton.sha256, file)),
                ) for (owner, file) in loaded
            ];
            by = row -> row["path"],
        )
        @test artifacts["absence_reason"] === nothing
        @test backward_json(artifacts["files"]) == backward_json(expected)
    end
end

@testset "Should derive the inventory digest from the admitted model when blocks and bias change" begin
    # Given: a three-block model without output bias and the canonical reference's digest for it.
    request, _, _, inputs = runner_backward_fixture(block_count = 3, output_bias = false)

    # When: its backward snapshot is projected.
    result = runner_backward_execute(request, inputs)
    snapshot = backward_members(
        only(backward_members(backward_report(result)["provenance"])["snapshots"]),
    )

    # Then: the projection follows the model, not a fixed inventory.
    @test result.exit_code == 0
    @test snapshot["parameter_inventory_sha256"] ==
          BACKWARD_THREE_BLOCK_UNBIASED_INVENTORY_SHA256
    @test snapshot["parameter_generation_id"] == snapshot["parameter_fingerprint_sha256"]
end

@testset "Should refuse an unreadable parameter state report [$case_id] as an invalid backward artifact when given a valid graph-only request whose parameter state report is not a closed EngineReport" for (
    case_id,
    extra_inputs,
) in (
    ("report-alone", ("parameter_state_report",)),
    ("report-and-reset-event", ("parameter_state_report", "last_reset_event")),
)
    # Given: a valid graph-only request whose parameter state report is not a closed EngineReport.
    _, _, _, base_inputs = runner_backward_fixture()
    inputs = (base_inputs..., (backward_protocol_input(name) for name in extra_inputs)...)
    request, _, _, _ = runner_backward_fixture(; inputs)

    # When: the host route admits the request.
    result = runner_backward_execute(request, inputs)

    # Then: the report is an unreadable artifact; it never falls back to graph-only capture.
    @test result.exit_code == 4 && isempty(result.outputs)
    error = backward_members(backward_report(result)["error"])
    @test error["reason_code"] == "invalid_backward_artifact"
    @test occursin("parameter state report is not a closed EngineReport", error["message"])
end

@testset "Should report operation_not_implemented when an unactivated backward variant [$case_id] is requested" for (
    case_id,
    extra_inputs,
    extra_outputs,
) in ((
    "diagnostic-capture",
    ("diagnostic_capture_selection",),
    ("diagnostic_capture",),
),)
    # Given: a valid graph-only request extended by one deferred PROTOCOL-001 variant.
    _, _, _, base_inputs = runner_backward_fixture()
    inputs = (base_inputs..., (backward_protocol_input(name) for name in extra_inputs)...)
    outputs = (
        backward_declaration("backward_output", "out/backward_output.tensorpack"),
        backward_declaration("gradient_snapshot", "out/gradient_snapshot.tensorpack"),
        (backward_declaration(name, "out/$name.tensorpack") for name in extra_outputs)...,
    )
    request, _, _, _ = runner_backward_fixture(; inputs, outputs)

    # When: the host route admits the request.
    result = runner_backward_execute(request, inputs)

    # Then: a report-first failure names the reached route and publishes no numerical output.
    @test result.exit_code == 1 && isempty(result.outputs)
    error = backward_members(backward_report(result)["error"])
    @test error["reason_code"] == "operation_not_implemented"
    @test error["reached_route"] == "julia.backward"
end
