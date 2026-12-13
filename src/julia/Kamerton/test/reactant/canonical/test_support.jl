# Canonical stored-answer assets and TOL-001 comparison primitives.
isdefined(@__MODULE__, :REACTANT_OPTIMIZER_TEST_BACKEND) || (
    const REACTANT_OPTIMIZER_TEST_BACKEND =
        get(ENV, "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND", "cpu")
)
const REACTANT_CANONICAL_CASE_IDS = (
    ("1a", "case1_benign_graph_v1"),
    ("1b", "case1_benign_graph_v1"),
    ("1-adv", "case1_adversarial_single_apply_v1"),
    ("2a", "adamw32_four_apply_v1"),
    ("2b", "adamw32_four_apply_v1"),
    ("3", "hybrid_q8_four_apply_v1"),
)

reactant_canonical_forward_prefix(roster) = roster in ("1a", "1b") ? "phase01" : "apply01"

"""The selected route's rosters: the CPU route refuses case 3's blockwise q8."""
reactant_backend_rosters(rosters) =
    REACTANT_OPTIMIZER_TEST_BACKEND == "cpu" ? Tuple(filter(!=("3"), collect(rosters))) :
    rosters

"""The Reactant executor whose native port runs the extension's products directly."""
reactant_native_products_executor() = KamertonReactantHost._RunnerReactantExecutor(
    (phase, admitted, sources) -> REACTANT_EXTENSION._reactant_runner_native_products(
        phase.verb,
        admitted,
        sources,
    ),
)

reactant_canonical_parameter_role(roster) =
    roster in ("1a", "1b") ? "initial_parameters" : "apply01_starting_parameters"

function reactant_canonical_case(roster)
    case_id = only(value[2] for value in REACTANT_CANONICAL_CASE_IDS if value[1] == roster)
    return initialization_golden_case(roster, case_id, "bf16")
end

# The joined developer lifecycle uses the shipping admission/dispatch path and
# existing in-memory artifact writer, not an alternate numerical executor.
isdefined(@__MODULE__, :RunnerTestSupport) ||
    include("../../runner/execution/runner_test_support.jl")
isdefined(@__MODULE__, :backward_source_environment) ||
    include("../../runner/backward/runner_backward_fixture_support.jl")
isdefined(@__MODULE__, :reactant_native_port) || include("../../../bin/reactant.jl")

function reactant_canonical_lifecycle_inputs(golden)
    roles = (
        ("parameters", "apply01_starting_parameters"),
        ("optimizer_state", "apply01_starting_optimizer_state"),
        ("optimizer_state_tensorpack", "apply01_starting_optimizer_state_tensorpack"),
        ("neuron_reset_ledger", "apply01_starting_neuron_reset_ledger"),
        ("input", "logical_input"),
        ("target", "logical_target"),
        ("freeze_selection", "apply01_freeze_selection"),
        ("initialization_record", "initialization_record"),
    )
    return Dict(
        name => reactant_canonical_payload(golden, role, name) for (name, role) in roles
    )
end

function reactant_canonical_lifecycle_train_inputs(initial, identity)
    inputs =
        Dict(name => artifact for (name, artifact) in initial if name ∉ ("input", "target"))
    for ordinal in ("00000000", "00000001"), role in ("input", "target")
        source = initial[role]
        reference = source.reference
        name = "step_$(ordinal)_$role"
        inputs[name] = RunnerArtifactPayload(
            RunnerArtifactReference(
                name,
                reference.contract_id,
                reference.media_type,
                "inputs/reactant-lifecycle/$identity/$name.tensorpack",
                reference.byte_count,
                reference.sha256,
            ),
            Kamerton._runner_bytes(source.bytes),
        )
    end
    return inputs
end

function reactant_canonical_lifecycle_reset_selection(golden, identity)
    core = Kamerton
    # Only coordinates come from the authenticated original event; current action,
    # parameter generation, ledger and reset material still bind in ordinary admission.
    event = core._decode_reset_event(golden["neuron_reset_event"][1])
    bytes = core._canonical_json(
        Dict(
            "selected_coordinates" => [
                Dict(
                    "block_number" => string(slice.block_number),
                    "intermediate_index" => string(slice.intermediate_index),
                ) for slice in event.selected_slices
            ],
        ),
    )
    return RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "reset_selection",
            core._RUNNER_PROTOCOL_CONTRACT_ID,
            "application/json",
            "$identity-reset-selection.json",
        ),
        bytes,
    )
end

include("canonical_lifecycle_test_support.jl")

function reactant_canonical_lifecycle_state(published; history = nothing)
    state = Dict{String,RunnerArtifactPayload}()
    for role in Kamerton._RUNNER_UPDATE_STATE_ROLES
        source = published.outputs["next_$role"]
        reference = source.reference
        state[role] = RunnerArtifactPayload(
            RunnerArtifactReference(
                role,
                reference.contract_id,
                reference.media_type,
                reference.path,
                reference.byte_count,
                reference.sha256,
            ),
            Kamerton._runner_bytes(source.bytes),
        )
    end
    state["parameter_state_report"] = published.report
    event = get(published.outputs, "neuron_reset_event", history)
    if event !== nothing
        reference = event.reference
        state["last_reset_event"] = RunnerArtifactPayload(
            RunnerArtifactReference(
                "last_reset_event",
                reference.contract_id,
                reference.media_type,
                reference.path,
                reference.byte_count,
                reference.sha256,
            ),
            Kamerton._runner_bytes(event.bytes),
        )
    end
    return state
end

# Compute the existing device sequence once; behavioural tests share these results.
function reactant_canonical_lifecycle_training(roster; backend = "rocm")
    core = Kamerton
    withenv(backward_source_environment()...) do
        core._runner_source_context()
    end
    golden = reactant_canonical_case(roster)
    configuration = reactant_canonical_graph_configuration(golden; backend)
    initial = reactant_canonical_lifecycle_inputs(golden)
    first = reactant_canonical_lifecycle_dispatch(
        configuration,
        "train-step",
        "$roster-first",
        initial,
    )
    continued_inputs = merge(initial, reactant_canonical_lifecycle_state(first))
    checkpoint_state = core._runner_train_step_state(configuration, continued_inputs)
    resumed = reactant_canonical_lifecycle_dispatch(
        configuration,
        "train-step",
        "$roster-resumed",
        continued_inputs,
    )
    train_inputs =
        reactant_canonical_lifecycle_train_inputs(initial, "$roster-uninterrupted")
    uninterrupted = reactant_canonical_lifecycle_dispatch(
        configuration,
        "train",
        "$roster-uninterrupted",
        train_inputs,
    )
    trained_inputs = merge(initial, reactant_canonical_lifecycle_state(resumed))
    trained = core._runner_train_step_state(configuration, trained_inputs)
    return (;
        golden,
        configuration,
        initial,
        first,
        continued_inputs,
        checkpoint_state,
        resumed,
        uninterrupted,
        trained_inputs,
        trained,
    )
end

function reactant_canonical_lifecycle_reset(training, roster)
    core = Kamerton
    configuration, initial = training.configuration, training.initial
    reset_configuration = reactant_graph_only_configuration(configuration)
    reset_inputs = Dict(
        name => artifact for (name, artifact) in training.trained_inputs if
        name ∉ ("input", "target", "freeze_selection")
    )
    reset_inputs["reset_selection"] =
        reactant_canonical_lifecycle_reset_selection(training.golden, roster)
    reset = reactant_canonical_lifecycle_dispatch(
        reset_configuration,
        "reset-neurons",
        "$roster-reset",
        reset_inputs,
    )
    reset_state = reactant_canonical_lifecycle_state(reset)
    reset_training_inputs = merge(initial, reset_state)
    admitted_reset = core._runner_train_step_state(configuration, reset_training_inputs)
    event =
        core._decode_reset_event(core._runner_bytes(reset_state["last_reset_event"].bytes))
    # The reset's values are judged against the golden reset state on golden inputs in
    # canonical_optimizer_tests.jl; a host reset of this state is another route.
    after_reset = reactant_canonical_lifecycle_dispatch(
        configuration,
        "train-step",
        "$roster-after-reset",
        reset_training_inputs,
    )
    final_inputs = merge(
        initial,
        reactant_canonical_lifecycle_state(
            after_reset;
            history = reset_state["last_reset_event"],
        ),
    )
    final = core._runner_train_step_state(configuration, final_inputs)
    return (;
        reset,
        reset_state,
        reset_training_inputs,
        admitted_reset,
        event,
        after_reset,
        final,
    )
end

function reactant_canonical_lifecycle_loss(published)
    payload = published.outputs["backward_output"]
    bytes = Kamerton._runner_bytes(payload.bytes)
    records = read_tensor_pack(
        bytes;
        expected_sha256 = payload.reference.sha256,
        resource_budget = TensorPackResourceBudget(
            maximum_file_byte_count = length(bytes),
            maximum_tensor_count = length(bytes) ÷ 64,
            maximum_total_payload_byte_count = length(bytes),
        ),
    )
    loss = only(record for record in records if record.name == "loss")
    return only(reinterpret(Float32, Vector{UInt8}(loss.payload_storage)))
end

function reactant_canonical_reset_storage(moment)
    if moment isa Kamerton.BlockwiseQ8MomentStorage
        return (q8_codes(moment), reinterpret(UInt32, q8_scales(moment)))
    end
    return reinterpret(UInt32, binary32_values(moment))
end

function reactant_canonical_payload(golden, role, name)
    bytes, artifact = golden[role]
    return RunnerArtifactPayload(
        RunnerArtifactReference(
            name,
            artifact["contract_id"],
            artifact["media_type"],
            artifact["path"],
            artifact["byte_count"],
            artifact["sha256"],
        ),
        bytes,
    )
end

function reactant_canonical_asset(golden, role)
    core = Kamerton
    wrapper =
        Dict(core._tolerance_json_numbers(initialization_json(golden[role][1])).members)
    wrapper["contract_id"] == "kamerton:tolerance:1.0" ||
        error("tolerance contract differs")
    asset = Dict(wrapper["payload"].members)
    core._runner_require_selftest_asset_generation(asset)
    return asset
end

function reactant_canonical_pack(golden, role)
    bytes, artifact = golden[role]
    return Dict(
        record.name => record for record in read_tensor_pack(
            bytes;
            expected_sha256 = artifact["sha256"],
            resource_budget = TensorPackResourceBudget(
                maximum_file_byte_count = length(bytes),
                maximum_tensor_count = length(bytes) ÷ 64,
                maximum_total_payload_byte_count = length(bytes),
            ),
        )
    )
end

function reactant_canonical_graph_configuration(golden; backend = "rocm")
    bytes, artifact = golden["configuration"]
    original = validate_configuration(
        parse_configuration(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = artifact["sha256"],
        ),
    )
    selected = KamertonReactantHost._reactant_backend_id(backend)
    routes = Kamerton._runner_declared_execution_routes("julia")
    row = only(
        filter(routes) do route
            route["backend_id"] == "reactant_xla" &&
                route["device_id"] == (selected == "cpu" ? "cpu" : "gfx1151")
        end,
    )
    execution =
        Kamerton._runner_execution(Kamerton._parse_json(Kamerton._canonical_json(row)))
    return ConfigurationRecord(
        contract_id = original.contract_id,
        model_configuration = original.model_configuration,
        workload_configuration = original.workload_configuration,
        optimizer_configuration = original.optimizer_configuration,
        execution_configuration = execution,
    )
end

function reactant_canonical_linear_diagnostic(row, expected, observed)
    core = Kamerton
    expected.dtype === observed.dtype === core.BF16 || error("linear role dtype differs")
    expected.shape == observed.shape == Tuple(UInt64.(row["shape"])) ||
        error("linear role shape differs")
    golden_values, golden_codes = core._tolerance_record_values(expected)
    candidate_values, candidate_codes = core._tolerance_record_values(observed)
    gate = Dict(row["bfloat16_discrete_gate"].members)
    return core._tolerance_numeric_diagnostic(
        row["comparison_id"],
        golden_values,
        candidate_values,
        row["concrete_absolute_floor"],
        row["relative_accumulation_limit"];
        golden_codes,
        candidate_codes,
        gate = (;
            permitted_count = Int(
                core._tolerance_count(gate["permitted_count"], "permitted count"),
            ),
            maximum_non_exempt_code_distance = Int(
                gate["maximum_non_exempt_code_distance"],
            ),
        ),
        exempt = Tuple(
            Int(core._tolerance_count(index, "exempt index")) for
            index in row["cancellation_exempt_flat_indices"]
        ),
    )
end
