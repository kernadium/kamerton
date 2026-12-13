# Chronological ordinary publication wiring only, not an alternate numerical executor.
isdefined(@__MODULE__, :calibrated_graph_judge) ||
    include("../../calibrated/calibrated_graph_test_support.jl")

const ORDINARY_TRAJECTORY_ROSTERS = ("2a", "2b", "3")

function ordinary_trajectory_fixture(roster)
    roster in ORDINARY_TRAJECTORY_ROSTERS || error("ordinary four-apply roster differs")
    core = Kamerton
    context, source, _ = calibrated_comparison_case(roster)
    roles = (
        "configuration",
        "apply01_starting_parameters",
        "apply01_starting_optimizer_state",
        "apply01_starting_optimizer_state_tensorpack",
        "apply01_starting_neuron_reset_ledger",
        "logical_input",
        "logical_target",
        "initialization_record",
        "neuron_reset_event",
        "after_apply02_unfreeze_selection",
        ("apply" * lpad(string(index), 2, '0') * "_freeze_selection" for index = 1:4)...,
    )
    golden = Dict(
        role => (
            core._runner_selftest_bytes(context.suite_root, source.artifacts[role]),
            source.artifacts[role],
        ) for role in roles
    )
    configuration = reactant_canonical_graph_configuration(golden)
    return (; golden, configuration, initial = reactant_canonical_lifecycle_inputs(golden))
end

function ordinary_trajectory_graph(configuration, identity, incoming, dispatcher)
    core = Kamerton
    forward_inputs = Dict(
        name => artifact for (name, artifact) in incoming if
        name in ("parameters", "input", "target", "parameter_state_report")
    )
    if haskey(incoming, "parameter_state_report") && haskey(incoming, "last_reset_event")
        report = Dict(
            core._parse_json(core._runner_bytes(incoming["parameter_state_report"].bytes)).members,
        )
        report["verb"] == "reset-neurons" &&
            (forward_inputs["last_reset_event"] = incoming["last_reset_event"])
    end
    forward = dispatcher(
        configuration,
        "forward",
        identity * "-forward",
        forward_inputs;
        roles = Tuple(
            name => core._RUNNER_TENSORPACK_IDENTITY for
            name in ("output", "loss", "activation_cache")
        ),
        report_role = "activation_cache_report",
    )
    backward_inputs = Dict(
        "activation_cache" => forward.outputs["activation_cache"],
        "activation_cache_report" => forward.report,
        "parameters" => incoming["parameters"],
        "target" => incoming["target"],
    )
    backward = dispatcher(
        configuration,
        "backward-from-cache",
        identity * "-backward",
        backward_inputs;
        roles = Tuple(
            name => core._RUNNER_TENSORPACK_IDENTITY for
            name in ("backward_output", "gradient_snapshot")
        ),
        report_role = "gradient_snapshot_report",
    )
    return (; forward, backward)
end

function ordinary_trajectory_apply(configuration, identity, incoming, dispatcher)
    graph = ordinary_trajectory_graph(configuration, identity, incoming, dispatcher)
    apply_inputs = Dict(
        name => artifact for (name, artifact) in incoming if name in (
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
            "initialization_record",
            "freeze_selection",
            "last_reset_event",
        )
    )
    apply_inputs["gradient_snapshot"] = graph.backward.outputs["gradient_snapshot"]
    apply_inputs["gradient_snapshot_report"] = graph.backward.report
    applied = dispatcher(
        configuration,
        "apply-optimizer",
        identity * "-apply",
        apply_inputs;
        roles = Kamerton._RUNNER_APPLY_OUTPUTS,
    )
    return (; graph..., applied)
end

function ordinary_trajectory_reset(configuration, golden, identity, incoming, dispatcher)
    reset_configuration = ConfigurationRecord(;
        contract_id = configuration.contract_id,
        model_configuration = configuration.model_configuration,
        workload_configuration = nothing,
        optimizer_configuration = configuration.optimizer_configuration,
        execution_configuration = configuration.execution_configuration,
    )
    inputs = Dict(
        name => artifact for
        (name, artifact) in incoming if name ∉ ("input", "target", "freeze_selection")
    )
    inputs["reset_selection"] =
        reactant_canonical_lifecycle_reset_selection(golden, identity)
    return dispatcher(reset_configuration, "reset-neurons", identity, inputs)
end

function ordinary_training_trajectory(
    fixture,
    identity;
    dispatcher = reactant_canonical_lifecycle_dispatch,
)
    golden, configuration, initial = fixture.golden, fixture.configuration, fixture.initial
    incoming = copy(initial)
    steps = NamedTuple[]
    reset = history = nothing
    for index = 1:4
        phase = "apply" * lpad(string(index), 2, '0')
        incoming["freeze_selection"] = reactant_canonical_payload(
            golden,
            phase * "_freeze_selection",
            "freeze_selection",
        )
        current = copy(incoming)
        products = ordinary_trajectory_apply(
            configuration,
            identity * "-" * phase,
            current,
            dispatcher,
        )
        push!(steps, (; index, incoming = current, products...))
        incoming =
            merge(initial, reactant_canonical_lifecycle_state(products.applied; history))
        if index == 2
            incoming["freeze_selection"] = reactant_canonical_payload(
                golden,
                "after_apply02_unfreeze_selection",
                "freeze_selection",
            )
            reset = ordinary_trajectory_reset(
                configuration,
                golden,
                identity * "-reset",
                incoming,
                dispatcher,
            )
            reset_state = reactant_canonical_lifecycle_state(reset)
            history = reset_state["last_reset_event"]
            incoming = merge(initial, reset_state)
        end
    end
    return (; steps = Tuple(steps), reset, final_inputs = incoming, configuration)
end
