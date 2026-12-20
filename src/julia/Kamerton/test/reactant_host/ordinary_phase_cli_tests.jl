include("../reactant/ordinary/ordinary_phase_cli_test_support.jl")
include("../reactant/ordinary/ordinary_composed_observer_fixture_support.jl")

@testset "Should preserve serialized roles when isolated and chronological graph publications share transport [$roster-$phase]" for (
    roster,
    phase,
) in (
    ("1b", "phase01"),
    ("2a", "apply01"),
)
    # Given: authored records in explicitly synthetic publications, not native computation.
    core = Kamerton
    fixture = ordinary_phase_graph_fixture(roster, phase)
    forward = calibrated_graph_fixture(roster, phase, "forward")
    backward = calibrated_graph_fixture(roster, phase, "backward")
    expected = map(calibrated_graph_fixture_records, (forward, backward))
    cache_records = Tuple(
        TensorRecord(;
            name = record.name in ("prediction", "logits") ? "output" :
                   record.name == "final_normalization" ?
                   "final_normalization.normalized" : record.name,
            dtype = record.dtype,
            shape = record.shape,
            payload = core._payload_bytes(record),
        ) for record in expected[1]
    )
    metadata = Dict(
        "schema" => "kamerton.julia_reactant_cache/v1",
        "configuration" =>
            core._parse_json(serialize_configuration(fixture.configuration)),
        "parameter_generation_id" => repeat("0", 64),
        "parameter_fingerprint_sha256" => repeat("0", 64),
        "batch_identity" => "batch.synthetic-graph-transport",
        "integrity_digest" => repeat("0", 64),
    )
    payload(name, bytes) = RunnerArtifactPayload(
        RunnerOutputDeclaration(name, BACKWARD_TENSORPACK..., name * ".tensorpack"),
        bytes,
    )
    graph = (;
        forward = (;
            outputs = Dict(
                "activation_cache" => payload(
                    "activation_cache",
                    core._runner_cache_pack(cache_records, metadata),
                ),
            )
        ),
        backward = (;
            outputs = Dict(
                "backward_output" =>
                    payload("backward_output", write_tensor_pack(expected[2][1:1])),
                "gradient_snapshot" =>
                    payload("gradient_snapshot", write_tensor_pack(expected[2][2:end])),
            )
        ),
    )
    # When: the exact saved shared wrapper projects both publication kinds.
    actual = ordinary_graph_publication_transports(graph, roster, phase)
    # Then: original roles, bytes and independently authenticated fixture scopes survive.
    @test length(actual) == 2
    @test Tuple(row["direction"] for row in actual) == ("forward", "backward")
    @test all(row -> row["phase_id"] == phase, actual)
    @test Tuple(row["candidate"] for row in actual) == Tuple(
        calibrated_optimizer_transport(write_tensor_pack(records)) for records in expected
    )
    if roster == "2a"
        @test ordinary_trajectory_graph_transports(merge(graph, (; index = 1)), roster) ==
              actual
    end
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should prepare only independently authored inputs when isolated CLI graph contexts are selected [$roster-$phase]" for (
    roster,
    phase,
) in (
    ("1a", "phase01"),
    ("1b", "phase01"),
    ("1-adv", "apply01"),
    ("2a", "apply01"),
    ("2a", "apply02"),
    ("2a", "apply03"),
    ("2a", "apply04"),
    ("2b", "apply01"),
    ("2b", "apply02"),
    ("2b", "apply03"),
    ("2b", "apply04"),
    ("3", "apply01"),
    ("3", "apply02"),
    ("3", "apply03"),
    ("3", "apply04"),
)
    # Given: one retained independently authored phase, not generated Julia numeric evidence.
    core = Kamerton
    selected = calibrated_graph_fixture(roster, phase, "forward")
    # When: the source-bound graph preparation selects its exact input artifacts.
    fixture = ordinary_phase_graph_fixture(roster, phase)
    parameter_role =
        roster in ("1a", "1b") ? "initial_parameters" : phase * "_starting_parameters"
    request, inputs = reactant_canonical_lifecycle_request(
        fixture.configuration,
        "forward",
        "prepared-$roster-$phase",
        fixture.initial;
        roles = Tuple(
            name => core._RUNNER_TENSORPACK_IDENTITY for
            name in ("output", "loss", "activation_cache")
        ),
    )
    core._authenticate_dispatch_inputs(request, inputs)
    core._require_runner_forward_artifact_roles(
        request,
        fixture.configuration.workload_configuration,
    )
    # Then: no later state/reference output leaks into the producer's input set.
    @test Set(keys(fixture.initial)) == Set(("parameters", "input", "target"))
    @test fixture.initial["parameters"].reference.sha256 ==
          selected.source.artifacts[parameter_role]["sha256"]
    @test fixture.initial["input"].reference.sha256 ==
          selected.source.artifacts["logical_input"]["sha256"]
    @test fixture.initial["target"].reference.sha256 ==
          selected.source.artifacts["logical_target"]["sha256"]
    @test request.requested_execution.compute_dtype == :bf16
    @test request.requested_execution.device_id == "gfx1151"
    @test Set(output.name for output in request.expected_outputs) ==
          Set(("output", "loss", "activation_cache"))
end

@testset "Should retain only same-result observations when the composed test seam receives synthetic host owners" begin
    # Given: synthetic device tokens and exact existing cache-plan storage, not GPU proof.
    mktempdir() do base
        control = ordinary_composed_observer_fixture(base)
        # When: the actual test-only exporter joins and serializes that incoming result.
        withenv(backward_source_environment()...) do
            ordinary_composed_observation_export(
                control.trajectory,
                control.result,
                nothing,
                control.extension,
                control.prepared.arguments[3],
                control.products,
            )
        end
        observed = ordinary_composed_observation_read(
            base,
            "observer-control",
            control.published,
            control.source,
            control.fixture.configuration,
        )
        rocm_environment = synthetic_reactant_rocm_environment()
        command = withenv("ROCM_PATH" => rocm_environment["ROCM_PATH"]) do
            ordinary_composed_observation_command(control.prepared.arguments)
        end
        # Then: exact bytes survive, target checking precedes serialization, and public roles stay unchanged.
        @test write_tensor_pack(observed) == write_tensor_pack(control.records)
        @test control.checks == [:target, :cache, :records]
        @test length(control.prepared.request.expected_outputs) == 7
        @test occursin("ordinary_install_composed_observer", join(command.exec, " "))
        @test occursin("reactant_ordinary_main", join(command.exec, " "))
        @test ordinary_composed_incoming_cache(control.result) ==
              (control.result._phase, control.result.forward_result._cache)
        foreign = merge(
            control.result,
            (; backward_result = (; parameter_generation = (; foreign = true))),
        )
        @test_throws RunnerError ordinary_composed_incoming_cache(foreign)
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should stop before host serialization when a synthetic composed observer has a foreign client" begin
    # Given: a joined result whose target token belongs only to the original client.
    mktempdir() do base
        control = ordinary_composed_observer_fixture(base)
        foreign = merge(
            control.trajectory,
            (;
                optimizer_trajectory = (;
                    runtime_handle = (; backend_client = :foreign_client)
                ),
            ),
        )
        # When: the actual exporter reaches its target check, before retained stores.
        failure = captured_test_failure(
            () -> ordinary_composed_observation_export(
                foreign,
                control.result,
                nothing,
                control.extension,
                control.prepared.arguments[3],
                control.products,
            ),
        )
        # Then: no host record, sidecar or native numerical credit exists.
        @test failure isa ErrorException
        @test isempty(control.checks)
        path = ordinary_composed_observation_path(control.prepared.arguments[3])
        @test !ispath(path * ".tensorpack")
        @test !ispath(path * ".json")
    end
end

@testset "Should refuse changed observation bindings when synthetic composed transport is corrupted [$field]" for field in
                                                                                                                  (
    "request_sha256",
    "source_commit",
    "source_tree",
    "input_sha256",
    "target_sha256",
    "parameter_generation_id",
    "byte_count",
    "sha256",
)
    # Given: an explicitly synthetic host export from the same shared test seam.
    mktempdir() do base
        control = ordinary_composed_observer_fixture(base)
        withenv(backward_source_environment()...) do
            ordinary_composed_observation_export(
                control.trajectory,
                control.result,
                nothing,
                control.extension,
                control.prepared.arguments[3],
                control.products,
            )
        end
        # When: one identity or independently checked count/digest changes.
        path = ordinary_composed_observation_path(control.prepared.arguments[3]) * ".json"
        core = Kamerton
        header = Dict(core._parse_json(read(path)).members)
        header[field] =
            field == "byte_count" ? string(parse(Int, header[field]) - 1) : repeat("0", 64)
        write(path, core._canonical_json(header))
        failure = captured_test_failure(
            () -> ordinary_composed_observation_read(
                base,
                "observer-control",
                control.published,
                control.source,
                control.fixture.configuration,
            ),
        )
        # Then: corruption never yields missing-role success or numerical evidence.
        @test failure isa Union{RunnerError,TensorPackFormatError,ErrorException}
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should prepare lawful composed ingress when public adversary train-step is selected" begin
    # Given: independently authored initial state and composition-site aliases.
    core = Kamerton
    fixture = ordinary_adversary_apply_fixture()
    # When: the existing public request/admission seam receives only mandatory roles.
    request, inputs = reactant_canonical_lifecycle_request(
        fixture.configuration,
        "train-step",
        "prepared-composed-1-adv",
        fixture.initial;
        roles = core._RUNNER_TRAIN_STEP_OUTPUTS,
    )
    core._authenticate_dispatch_inputs(request, inputs)
    original_project = Base.active_project()
    admitted = try
        Base.set_active_project(joinpath(@__DIR__, "../../environments/reactant/Project.toml"))
        core._runner_admit_train_step(
            KamertonReactantHost._RunnerReactantExecutor(nothing),
            request,
            fixture.configuration,
        )
    finally
        Base.set_active_project(original_project)
    end
    scope = ordinary_adversary_composed_forward_scope(fixture.selected)
    # Then: no diagnostic activation or missing-site observation is invented.
    @test admitted === fixture.configuration
    @test length(request.expected_outputs) == 7
    @test Set(input.name for input in request.inputs) == Set(keys(fixture.initial))
    @test !any(input -> input.name == "diagnostic_capture_selection", request.inputs)
    @test !any(output -> output.name == "diagnostic_capture", request.expected_outputs)
    @test length(scope.required_roles) == 8
    @test length(scope.published_roles) == 1
    @test length(scope.unpublished_roles) == 7
    @test Set(scope.required_roles) ==
          union(Set(scope.published_roles), Set(scope.unpublished_roles))
    println(
        "JULIA_COMPOSED_FORWARD_SCOPE ",
        String(
            core._canonical_json(
                Dict(
                    "required_roles" => scope.required_roles,
                    "published_roles" => scope.published_roles,
                    "unpublished_roles" => scope.unpublished_roles,
                    "reference_sha256" =>
                        fixture.selected.source.artifacts["apply01_composed_forward"]["sha256"],
                ),
            ),
        ),
    )
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should prepare initial state only when the public adversary experiment requests graph-generated gradients" begin
    # Given: authenticated1-adv starting state and the existing closed public input roles.
    core = Kamerton
    # When: public preparation collects only initial state and request-local data.
    fixture = ordinary_adversary_apply_fixture()
    graph = ordinary_phase_graph_fixture("1-adv", "apply01")
    admitted = core._runner_train_step_state(fixture.configuration, fixture.initial)
    # Then: it is fresh, agrees on graph inputs, and contains no fabricated gradient receipt.
    @test admitted.state.optimizer_state.cohort_ages.update_count == UInt64(0)
    @test admitted.history === nothing
    @test Set(keys(fixture.initial)) == Set((
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
        "freeze_selection",
        "input",
        "target",
    ))
    @test !haskey(fixture.initial, "gradient_snapshot")
    @test !haskey(fixture.initial, "gradient_snapshot_report")
    for role in ("parameters", "input", "target")
        @test fixture.initial[role].bytes == graph.initial[role].bytes
    end
    @test fixture.configuration.execution_configuration.compute_dtype == :bf16
    @test_throws ErrorException ordinary_phase_graph_fixture("2a", "apply05")
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
