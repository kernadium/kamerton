isdefined(@__MODULE__, :RunnerTestSupport) || include("../execution/runner_test_support.jl")

function native_session_test_request(configuration, verb)
    outputs =
        verb == "forward" ?
        (
            RunnerOutputDeclaration(
                "output",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "out/output.tensorpack",
            ),
        ) : ()
    document = RunnerTestSupport.request_document(
        verb = verb,
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        expected_outputs = outputs,
    )
    document["requested_execution"] =
        RunnerTestSupport.execution_document(configuration.execution_configuration)
    return parse_request(Kamerton._canonical_json(document))
end

function native_session_candidate_bytes(configuration, candidate)
    engine = InitializedEngine(
        configuration.model_configuration,
        candidate.parameter_registry,
        nothing,
        nothing,
        Val(:owned),
    )
    optimizer = dump_state(
        OptimizerStateBindings(configuration, candidate.parameter_registry),
        candidate.state_and_ledger,
    )
    return (
        dump_state(engine).bytes,
        optimizer.descriptor_storage,
        optimizer.state_tensorpack_storage,
        optimizer.neuron_reset_generation_ledger_storage,
    )
end

function assert_native_training_prefix_equivalence(executor, fixture)
    # Given: three ordinary batches and two independently loaded native trajectories.
    configuration = fixture.configuration
    request = native_session_test_request(configuration, "train")
    ordinals = ("00000000", "00000001", "00000002")
    artifacts = Dict{String,RunnerArtifactPayload}()
    for ordinal in ordinals,
        (role, tensor) in (("input", fixture.input), ("target", fixture.target))

        name = "step_$(ordinal)_$role"
        artifacts[name] = RunnerArtifactPayload(
            RunnerOutputDeclaration(
                name,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "$name.tensorpack",
            ),
            write_tensor_pack((Kamerton._engine_tensor_record(role, tensor),)),
        )
    end
    admitted = (;
        fixture.parameters,
        fixture.state,
        fixture.initialization,
        history = nothing,
        freeze = OptimizerFreezeSelection(configuration.model_configuration),
    )
    sources = (; artifacts, admitted, ordinals, cyclic_step_limit = nothing)
    owned = Kamerton._runner_owned_native_sources(executor, request, configuration, sources)
    ordinary = load_training(
        configuration,
        fixture.parameters,
        fixture.state,
        fixture.initialization,
    )
    retained = load_training(
        configuration,
        fixture.parameters,
        fixture.state,
        fixture.initialization,
    )
    resident_parameters = retained.params
    resident_optimizer = retained.optimizer_state
    expected = owned.owned_training.products(ordinary)
    operation = Kamerton._runner_prepare_resident_training_session(
        request,
        sources,
        retained;
        owned_runtime = owned.owned_runtime,
    )
    # When: the retained owner completes the same three steps as separate RUN prefixes.
    completed = [operation.run(count) for count in (1, 2)]
    actual = Kamerton._runner_resident_candidate(retained, owned.owned_runtime.checkpoint)
    # Then: exact final checkpoint bytes match the ordinary sequence on that same GPU route.
    @test completed == [1, 3]
    @test retained.params === resident_parameters
    @test retained.optimizer_state === resident_optimizer
    @test retained.step_cursor == resident_optimizer.update_count == 3
    @test native_session_candidate_bytes(configuration, actual) ==
          native_session_candidate_bytes(configuration, expected.candidate)
end

include("runner_cyclic_session_test_support.jl")
