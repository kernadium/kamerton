isdefined(@__MODULE__, :RunnerTestSupport) || include("../execution/runner_test_support.jl")

function _native_cyclic_training_fixture(execution; seed = 0x0123)
    prediction = Kamerton._runner_prediction_support_fixture(execution)
    model = prediction.configuration.model_configuration
    optimizer = OptimizerConfiguration(
        optimizer_variant = :adamw32,
        variant_payload = OptimizerVariantPayload(),
        learning_rate = 0.0001,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.1,
    )
    configuration = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :mean_squared_error,
        ),
        optimizer_configuration = optimizer,
        execution_configuration = execution,
    )
    parameters = initialize_parameters(model, test_initialization_input(seed))
    initialization = test_initialization_record(model; seed, optimizer)
    state = OptimizerStateAndLedger(
        create_state(optimizer, model, parameters),
        NeuronResetGenerationLedger(initialization.sha256),
    )
    return (;
        configuration,
        parameters,
        state,
        initialization,
        inputs = Tuple(prediction.inputs),
        target = prediction.inputs[2],
    )
end

function _native_train_wire_request(configuration, rows)
    references = RunnerArtifactReference[]
    payloads = RunnerArtifactPayload[]
    for (name, identity, path, bytes) in rows
        raw = Vector{UInt8}(bytes)
        reference = RunnerArtifactReference(
            name,
            identity[1],
            identity[2],
            path,
            UInt64(length(raw)),
            bytes2hex(Kamerton.sha256(raw)),
        )
        push!(references, reference)
        push!(payloads, RunnerArtifactPayload(reference, raw))
    end
    outputs = Tuple(
        RunnerOutputDeclaration(
            name,
            identity[1],
            identity[2],
            "out/$name." *
            (identity == Kamerton._RUNNER_TENSORPACK_IDENTITY ? "tensorpack" : "json"),
        ) for (name, identity) in Kamerton._RUNNER_TRAIN_OUTPUTS
    )
    document = RunnerTestSupport.request_document(
        verb = "train",
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(references),
        expected_outputs = outputs,
    )
    document["requested_execution"] =
        RunnerTestSupport.execution_document(configuration.execution_configuration)
    return parse_request(Kamerton._canonical_json(document)), Tuple(payloads)
end

function _native_train_base_rows(fixture)
    configuration = fixture.configuration
    model = configuration.model_configuration
    parameter_bytes = dump_state(
        InitializedEngine(model, fixture.parameters, nothing, nothing, Val(:owned)),
    ).bytes
    dumped =
        dump_state(OptimizerStateBindings(configuration, fixture.parameters), fixture.state)
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    state_id = Kamerton._RUNNER_OPTIMIZER_STATE_IDENTITY
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    init_id = ("kamerton:initialization:1.0", "application/json")
    return Any[
        ("parameters", pack, "parameters.tensorpack", parameter_bytes),
        ("optimizer_state", state_id, "optimizer_state.json", dumped.descriptor_storage),
        (
            "optimizer_state_tensorpack",
            pack,
            "optimizer_state.tensorpack",
            dumped.state_tensorpack_storage,
        ),
        (
            "neuron_reset_ledger",
            state_id,
            "neuron_reset_ledger.json",
            dumped.neuron_reset_generation_ledger_storage,
        ),
        (
            "freeze_selection",
            protocol_json,
            "freeze_selection.json",
            Kamerton._canonical_json(Dict("frozen_cohort_ordinals" => Any[])),
        ),
        (
            "initialization_record",
            init_id,
            "initialization_record.json",
            Vector{UInt8}(codeunits(fixture.initialization.canonical_storage)),
        ),
    ]
end

function _native_train_step_rows(fixture, input_indices::Tuple)
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    target_bytes =
        write_tensor_pack((Kamerton._engine_tensor_record("target", fixture.target),))
    rows = Any[]
    for (step_index, input_slot) in enumerate(input_indices)
        ordinal = lpad(string(step_index - 1), 8, '0')
        input_bytes = write_tensor_pack((
            Kamerton._engine_tensor_record("input", fixture.inputs[input_slot]),
        ))
        push!(
            rows,
            (
                "step_$(ordinal)_input",
                pack,
                "step_$(ordinal)_input.tensorpack",
                input_bytes,
            ),
        )
        push!(
            rows,
            (
                "step_$(ordinal)_target",
                pack,
                "step_$(ordinal)_target.tensorpack",
                target_bytes,
            ),
        )
    end
    return rows
end

function _native_stage_source_binding(directory::String, commit::String, tree::String)
    carrier = Kamerton._canonical_json(
        merge(
            Kamerton._runner_consumed_versions(),
            Dict{String,Any}(
                "source_commit" => commit,
                "source_tree" => tree,
                "source_object_format" => "sha1",
                "source_input_paths" => ["src/julia/Kamerton/Project.toml"],
            ),
        ),
    )
    write(joinpath(directory, "source-binding.json"), carrier)
    return String(
        Kamerton._canonical_json(
            Dict{String,Any}(
                "path" => "source-binding.json",
                "byte_count" => length(carrier),
                "sha256" => bytes2hex(Kamerton.sha256(carrier)),
            ),
        ),
    )
end

function _native_session_input_stream(
    request,
    limit::Int,
    counts::Tuple;
    send_finish::Bool = true,
)
    input = IOBuffer()
    Kamerton._runner_session_write_frame(
        input,
        Dict{String,Any}(
            "kind" => "open",
            "request" =>
                Kamerton._parse_json(Vector{UInt8}(codeunits(request.canonical_json))),
            "sequence" => 0,
            "session_id" => repeat("c", 32),
            "session_work_limit" => limit,
        ),
    )
    for (sequence, count) in enumerate(counts)
        Kamerton._runner_session_write_frame(
            input,
            Dict{String,Any}(
                "kind" => "run",
                "sequence" => sequence,
                "work_count" => count,
            ),
        )
    end
    if send_finish
        Kamerton._runner_session_write_frame(
            input,
            Dict{String,Any}("kind" => "finish", "sequence" => length(counts) + 1),
        )
    end
    seekstart(input)
    return input
end

function _native_run_framed_cyclic_train(
    executor,
    request,
    payloads,
    limit::Int,
    counts::Tuple;
    send_finish::Bool = true,
    stage_only_control::Bool = false,
    commit::String = get(
        ENV,
        "KAMERTON_SOURCE_COMMIT",
        "0123456789abcdef0123456789abcdef01234567",
    ),
    tree::String = get(
        ENV,
        "KAMERTON_SOURCE_TREE",
        "89abcdef0123456789abcdef0123456789abcdef",
    ),
)
    return mktempdir() do directory
        for payload in payloads
            stage_only_control &&
                payload.reference.name != "train_sequence_control" &&
                continue
            write(joinpath(directory, payload.reference.path), payload.bytes)
        end
        source_reference = _native_stage_source_binding(directory, commit, tree)
        input = _native_session_input_stream(request, limit, counts; send_finish)
        output = IOBuffer()
        exit_code = cd(directory) do
            withenv(
                "KAMERTON_SOURCE_COMMIT" => commit,
                "KAMERTON_SOURCE_TREE" => tree,
                "KAMERTON_SOURCE_BINDING_REFERENCE" => source_reference,
            ) do
                Kamerton._runner_session_main(
                    ["train", "--session", "--report", "out/report.json"];
                    executor,
                    input,
                    output,
                )
            end
        end
        published = Dict{String,Vector{UInt8}}()
        out_dir = joinpath(directory, "out")
        if isdir(out_dir)
            for name in readdir(out_dir)
                published[name] = read(joinpath(out_dir, name))
            end
        end
        output_bytes = take!(output)
        frame_stream = IOBuffer(output_bytes)
        frames = Dict{String,Any}[]
        while !eof(frame_stream)
            push!(
                frames,
                Dict(
                    Kamerton._runner_session_object(
                        Kamerton._runner_session_read_frame(frame_stream),
                    ).members,
                ),
            )
        end
        return (; exit_code, published, frames, output_bytes)
    end
end

function assert_native_cyclic_training_session(executor, execution)
    # Given: K=2 distinct (input, target) pairs, step_count=10, and an unrolled 4-step reference [0, 1, 0, 1].
    fixture = _native_cyclic_training_fixture(execution)
    base_rows = _native_train_base_rows(fixture)
    protocol_json = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    control_bytes = Kamerton._canonical_json(
        Dict{String,Any}(
            "schema" => "kamerton.train-sequence-control/v1",
            "step_count" => 10,
        ),
    )
    cyclic_rows = vcat(
        base_rows,
        _native_train_step_rows(fixture, (1, 2)),
        Any[(
            "train_sequence_control",
            protocol_json,
            "train_sequence_control.json",
            control_bytes,
        )],
    )
    unrolled_rows = vcat(base_rows, _native_train_step_rows(fixture, (1, 2, 1, 2)))
    cyclic_request, cyclic_payloads =
        _native_train_wire_request(fixture.configuration, cyclic_rows)
    unrolled_request, unrolled_payloads =
        _native_train_wire_request(fixture.configuration, unrolled_rows)
    commit = get(ENV, "KAMERTON_SOURCE_COMMIT", "0123456789abcdef0123456789abcdef01234567")
    tree = get(ENV, "KAMERTON_SOURCE_TREE", "89abcdef0123456789abcdef0123456789abcdef")
    # When: one-shot unrolled train runs [0, 1, 0, 1] and cyclic --session train runs RUN(1)+RUN(3) then early FINISH (< 10).
    unrolled =
        withenv("KAMERTON_SOURCE_COMMIT" => commit, "KAMERTON_SOURCE_TREE" => tree) do
            Kamerton._execute_runner_request(executor, unrolled_request, unrolled_payloads)
        end
    cyclic = _native_run_framed_cyclic_train(
        executor,
        cyclic_request,
        cyclic_payloads,
        10,
        (1, 3),
    )
    # Then: framed session responses, exact published files, final state bytes, update_count, loss, and pair-1 provenance match bit-for-bit.
    @test unrolled.exit_code == 0 && cyclic.exit_code == 0
    @test [frame["kind"] for frame in cyclic.frames] == ["ready", "completed", "completed", "finished"]
    @test cyclic.frames[1]["session_work_limit"] == 10
    @test cyclic.frames[2]["completed_total_work"] == 1
    @test cyclic.frames[3]["completed_total_work"] == 4
    @test cyclic.frames[4]["completed_total_work"] == 4
    expected_files =
        sort!(vcat([basename(o.reference.path) for o in unrolled.outputs], ["report.json"]))
    @test sort!(collect(keys(cyclic.published))) == expected_files
    for output in unrolled.outputs
        @test cyclic.published[basename(output.reference.path)] ==
              Vector{UInt8}(codeunits(output.bytes))
    end
    cyclic_report = Dict(Kamerton._parse_json(cyclic.published["report.json"]).members)
    unrolled_report =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(unrolled.report_bytes))).members)
    cyclic_prov = Dict(cyclic_report["provenance"].members)
    unrolled_prov = Dict(unrolled_report["provenance"].members)
    evidence = Dict(cyclic_prov["update_evidence"].members)
    before = Dict(evidence["before"].members)
    after = Dict(evidence["after"].members)
    @test before["update_count"] == "0" && after["update_count"] == "4"
    @test length(cyclic_prov["train_steps"]) == 1
    final_cyclic = Dict(only(cyclic_prov["train_steps"]).members)
    final_unrolled = Dict(unrolled_prov["train_steps"][4].members)
    @test final_cyclic["step_ordinal"] == "00000001"
    @test final_cyclic["loss"] == final_unrolled["loss"] && isfinite(final_cyclic["loss"])
    @test final_cyclic["incoming_parameter_generation_id"] ==
          final_unrolled["incoming_parameter_generation_id"]
    @test final_cyclic["incoming_parameter_generation_id"] !=
          before["parameter_generation_id"]
    @test final_cyclic["outgoing_parameter_generation_id"] ==
          after["parameter_generation_id"] ==
          final_unrolled["outgoing_parameter_generation_id"]
    step_by_name =
        Dict(payload.reference.name => payload.reference for payload in cyclic_payloads)
    for role in ("input", "target")
        @test Dict(final_cyclic["$(role)_artifact_identity"].members) ==
              Kamerton._runner_content_identity(step_by_name["step_00000001_$role"])
    end
    return nothing
end

function _reactant_provider_id(reactant_route::String)
    reactant_route == "cpu" && return "reactant_project_owned_cpu_optimizer"
    reactant_route == "rocm" && return "reactant_project_owned_optimizer"
    throw(ArgumentError("unknown Reactant test route: $reactant_route"))
end

"""Select the declared Reactant execution without constructing or probing a device."""
function declared_reactant_test_execution(provider_id::String)
    route = only(
        row for row in Kamerton._runner_declared_execution_routes("julia") if
        row["backend_id"] == "reactant_xla" && row["provider_id"] == provider_id
    )
    return Kamerton._execution_from_json(
        Kamerton._parse_json(Kamerton._canonical_json(route)),
    )
end

function _reactant_cyclic_session_executor_and_execution(
    executor_constructor,
    extension,
    provider_id::String,
)
    execution = declared_reactant_test_execution(provider_id)
    executor = executor_constructor(
        (request, configuration, sources) ->
            extension._reactant_runner_native_products(
                request.verb,
                configuration,
                sources,
            ),
    )
    return executor, execution
end

function assert_reactant_cyclic_training_session(
    executor_constructor,
    extension,
    provider_id::String,
)
    executor, execution = _reactant_cyclic_session_executor_and_execution(
        executor_constructor,
        extension,
        provider_id,
    )
    return assert_native_cyclic_training_session(executor, execution)
end
