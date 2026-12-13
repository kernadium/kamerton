# Real CLI producers reuse the existing chronological request and transport helpers.
isdefined(@__MODULE__, :reactant_canonical_lifecycle_request) ||
    include("../canonical/test_support.jl")
isdefined(@__MODULE__, :ordinary_trajectory_fixture) ||
    include("ordinary_trajectory_test_support.jl")
isdefined(@__MODULE__, :ordinary_graph_publication_transports) ||
    include("ordinary_trajectory_comparison_test_support.jl")
isdefined(@__MODULE__, :ordinary_trajectory_cli_context) ||
    include("ordinary_trajectory_cli_test_support.jl")
isdefined(@__MODULE__, :ordinary_composed_observation_command) ||
    include("ordinary_composed_observer_test_support.jl")

function ordinary_phase_graph_fixture(roster, phase)
    core = Kamerton
    (roster, phase) in CALIBRATED_GRAPH_PHASES ||
        error("ordinary graph context is not selected")
    fixture = calibrated_graph_fixture(roster, phase, "forward")
    configuration = core._runner_selftest_configuration(
        fixture.context,
        fixture.source,
        calibrated_gpu_execution(),
    )
    parameter_role =
        roster in ("1a", "1b") ? "initial_parameters" : phase * "_starting_parameters"
    initial = Dict(
        name => core._runner_selftest_payload(
            fixture.context,
            fixture.source.artifacts[role],
            name,
        ) for (role, name) in (
            (parameter_role, "parameters"),
            ("logical_input", "input"),
            ("logical_target", "target"),
        )
    )
    return (; configuration, initial, forward_reference = fixture)
end

function ordinary_source_bound_graph(fixture, identity)
    core = Kamerton
    context = ordinary_trajectory_cli_context(identity)
    graph = ordinary_trajectory_graph(
        fixture.configuration,
        identity,
        fixture.initial,
        context.dispatcher,
    )
    parameter = fixture.initial["parameters"]
    after = RunnerArtifactPayload(
        parameter.reference,
        read(
            core._runner_resolve_path(context.artifact_directory, parameter.reference.path),
        ),
    )
    return merge(
        graph,
        (;
            context.source,
            context.artifact_directory,
            before = parameter.bytes,
            after = after.bytes,
        ),
    )
end

function ordinary_graph_publication_words(graph)
    return (
        Tuple(
            (record.name, record.dtype, record.shape, Kamerton._payload_bytes(record)) for
            record in
            Kamerton._runner_cache_decode(graph.forward.outputs["activation_cache"]).records
        ),
        graph.forward.outputs["output"].bytes,
        graph.forward.outputs["loss"].bytes,
        graph.backward.outputs["backward_output"].bytes,
        graph.backward.outputs["gradient_snapshot"].bytes,
    )
end

function ordinary_adversary_apply_fixture()
    selected = calibrated_optimizer_fixture("1-adv", "apply01")
    roles = (
        "configuration",
        "apply01_starting_parameters",
        "apply01_starting_optimizer_state",
        "apply01_starting_optimizer_state_tensorpack",
        "apply01_starting_neuron_reset_ledger",
        "logical_input",
        "logical_target",
        "initialization_record",
        "apply01_freeze_selection",
    )
    core = Kamerton
    golden = Dict(
        role => (
            core._runner_selftest_bytes(
                selected.context.suite_root,
                selected.source.artifacts[role],
            ),
            selected.source.artifacts[role],
        ) for role in roles
    )
    return (;
        configuration = selected.configuration,
        initial = reactant_canonical_lifecycle_inputs(golden),
        selected,
    )
end

function ordinary_source_bound_adversary_apply(fixture, identity)
    context = ordinary_trajectory_cli_context(identity)
    # This imports actual generated gradients, not the isolated canonical-gradient fixture.
    products = ordinary_trajectory_apply(
        fixture.configuration,
        identity,
        fixture.initial,
        context.dispatcher,
    )
    incoming = merge(fixture.initial, reactant_canonical_lifecycle_state(products.applied))
    state = Kamerton._runner_train_step_state(fixture.configuration, incoming)
    candidate = (; parameter_registry = state.parameters, state_and_ledger = state.state)
    return merge(
        products,
        (;
            candidate,
            context.source,
            context.artifact_directory,
            transport = calibrated_optimizer_phase_input(fixture.selected, candidate),
        ),
    )
end

function ordinary_source_bound_adversary_train_step(fixture, identity)
    context = ordinary_trajectory_cli_context(
        identity;
        command_builder = ordinary_composed_observation_command,
    )
    published = context.dispatcher(
        fixture.configuration,
        "train-step",
        identity,
        fixture.initial;
        roles = Kamerton._RUNNER_TRAIN_STEP_OUTPUTS,
    )
    transports = ordinary_adversary_train_step_transports(published, fixture)
    observed = ordinary_composed_observation_read(
        context.artifact_directory,
        identity,
        published,
        context.source,
        fixture.configuration,
    )
    forward = calibrated_graph_fixture("1-adv", "apply01", "forward")
    forward_transport = calibrated_graph_phase_input(
        forward,
        calibrated_graph_observation(forward, (; records = observed)),
    )
    return (;
        published,
        context.source,
        context.artifact_directory,
        transports...,
        forward_transport,
        composed_records = observed,
    )
end

function ordinary_adversary_train_step_transports(published, fixture)
    incoming = merge(fixture.initial, reactant_canonical_lifecycle_state(published))
    state = Kamerton._runner_train_step_state(fixture.configuration, incoming)
    candidate = (; parameter_registry = state.parameters, state_and_ledger = state.state)
    backward = calibrated_graph_fixture("1-adv", "apply01", "backward")
    products = (;
        backward_records = ordinary_trajectory_pack(published.outputs["backward_output"]),
        gradient_records = ordinary_trajectory_pack(published.outputs["gradient_snapshot"]),
    )
    return (;
        candidate,
        backward_transport = calibrated_graph_phase_input(
            backward,
            calibrated_graph_observation(backward, products),
        ),
        optimizer_transport = calibrated_optimizer_phase_input(fixture.selected, candidate),
        forward_scope = ordinary_adversary_composed_forward_scope(fixture.selected),
    )
end

function ordinary_adversary_composed_forward_scope(selected)
    core = Kamerton
    # Authenticated composition aliases, not an inferred demand for every cache record.
    original = selected.source.artifacts["apply01_expected_forward"]
    composed = selected.source.artifacts["apply01_composed_forward"]
    all(original[field] == composed[field] for field in ("sha256", "byte_count")) ||
        error("composed forward reference differs from the original phase inventory")
    fixture = calibrated_graph_fixture("1-adv", "apply01", "forward")
    records = calibrated_graph_fixture_records(fixture)
    output_role = only(
        record.name for record in records if only(
            keys(
                core._runner_selftest_graph_store_records(
                    Dict(record.name => record),
                    "canonical_forward_v1",
                ),
            ),
        ) == "output_projection"
    )
    required_roles = Tuple(record.name for record in records)
    unpublished_roles = Tuple(name for name in required_roles if name != output_role)
    return (; required_roles, published_roles = (output_role,), unpublished_roles)
end

ordinary_train_step_publication_words(published) =
    Tuple(published.outputs[name].bytes for name in sort!(collect(keys(published.outputs))))
