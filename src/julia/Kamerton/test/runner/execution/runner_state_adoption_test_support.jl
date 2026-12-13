const APPLY_JSON = ("kamerton:engine_protocol:1.0", "application/json")
const APPLY_RECORD = ("kamerton:initialization:1.0", "application/json")
const APPLY_NEXT = (
    ("next_parameters", TRAIN_STEP_PACK),
    ("next_optimizer_state", TRAIN_STEP_STATE),
    ("next_optimizer_state_tensorpack", TRAIN_STEP_PACK),
    ("next_neuron_reset_ledger", TRAIN_STEP_STATE),
)
apply_file(name, identity) = "$name.$(train_step_extension(identity))"

"""One ordinary `verb` request over `inputs` ((name, identity, bytes)...) declaring `outputs`."""
function apply_request(verb, configuration, inputs, outputs)
    sources = Tuple(
        RunnerArtifactPayload(
            RunnerOutputDeclaration(name, identity..., apply_file(name, identity)),
            bytes,
        ) for (name, identity, bytes) in inputs
    )
    declarations = Tuple(
        RunnerOutputDeclaration(name, identity..., "out/" * apply_file(name, identity))
        for (name, identity) in outputs
    )
    document = request_document(
        verb = verb,
        request_id = "golden-$verb",
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(source.reference for source in sources),
        expected_outputs = declarations,
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    return parse_request(Kamerton._canonical_json(document)), sources
end

apply_execute(
    verb,
    configuration,
    inputs,
    outputs;
    environment = TRAIN_STEP_SOURCE,
    executor = Kamerton._RunnerForwardExecutor(),
) = mktempdir() do directory
    request, sources = apply_request(verb, configuration, inputs, outputs)
    train_step_run(request, sources, directory; environment, executor)
end

apply_graph_inputs(golden; parameters = golden["apply01_starting_parameters"]) = (
    ("parameters", TRAIN_STEP_PACK, parameters),
    ("input", TRAIN_STEP_PACK, golden["logical_input"]),
    ("target", TRAIN_STEP_PACK, golden["logical_target"]),
)

"""The ordinary host backward over the golden first-apply initial state: the gradient producer."""
apply_backward(golden, configuration; kwargs...) = apply_execute(
    "backward",
    configuration,
    apply_graph_inputs(golden; kwargs...),
    (("backward_output", TRAIN_STEP_PACK), ("gradient_snapshot", TRAIN_STEP_PACK)),
)

"""The apply-optimizer inputs for golden apply `apply`, fed by one producer's snapshot and report."""
function apply_inputs(
    golden,
    producer;
    apply = "apply01",
    replace = Dict{String,Vector{UInt8}}(),
)
    inputs = (
        ("parameters", TRAIN_STEP_PACK, golden["$(apply)_starting_parameters"]),
        ("optimizer_state", TRAIN_STEP_STATE, golden["$(apply)_starting_optimizer_state"]),
        (
            "optimizer_state_tensorpack",
            TRAIN_STEP_PACK,
            golden["$(apply)_starting_optimizer_state_tensorpack"],
        ),
        (
            "neuron_reset_ledger",
            TRAIN_STEP_STATE,
            golden["$(apply)_starting_neuron_reset_ledger"],
        ),
        ("initialization_record", APPLY_RECORD, golden["initialization_record"]),
        (
            "gradient_snapshot",
            TRAIN_STEP_PACK,
            producer.published["gradient_snapshot.tensorpack"],
        ),
        ("gradient_snapshot_report", APPLY_JSON, producer.published["report.json"]),
        ("freeze_selection", APPLY_JSON, golden["$(apply)_freeze_selection"]),
    )
    return Tuple(
        (name, identity, get(replace, name, bytes)) for (name, identity, bytes) in inputs
    )
end

apply_configuration(golden, roster_id, numeric_mode) =
    last(train_step_golden_request(golden, roster_id, numeric_mode))

"""A report whose canonical text has one value replaced; the bytes stay canonical RFC 8785 JSON."""
apply_rewrite(report, replacements...) =
    Vector{UInt8}(codeunits(foldl(replace, replacements; init = String(copy(report)))))

# Chains of ordinary verbs over the golden cells (backward adoption, apply-optimizer, reset-neurons).
const ADOPTION_ROSTERS = ("2a", "2b", "3")
const ADOPTION_CELLS = Tuple(
    (roster_id, numeric_mode) for roster_id in ADOPTION_ROSTERS for
    numeric_mode in ("bf16", "fp32")
)
const ADOPTION_BACKWARD =
    (("backward_output", TRAIN_STEP_PACK), ("gradient_snapshot", TRAIN_STEP_PACK))

"""Verify published backward_output stores match the expected record names, dtypes and shapes."""
function assert_backward_output_schema(observed::Dict, expected::Dict)
    @test sort(collect(keys(observed))) == ["input_gradient", "loss"]
    for name in ("input_gradient", "loss")
        @test observed[name].dtype === expected[name].dtype
        @test observed[name].shape == expected[name].shape
    end
    return nothing
end

adoption_report(bytes) = train_step_members(train_step_json(bytes))
adoption_snapshot(report_bytes) = train_step_members(
    only(train_step_members(adoption_report(report_bytes)["provenance"])["snapshots"]),
)

"""A backward over `parameters`, adopting `producer`'s report when one is given."""
function adoption_backward(
    golden,
    configuration,
    parameters;
    producer = nothing,
    extra = (),
    kwargs...,
)
    inputs = (
        apply_graph_inputs(golden; parameters)...,
        (
            producer === nothing ? () :
            (("parameter_state_report", APPLY_JSON, producer.published["report.json"]),)
        )...,
        extra...,
    )
    return apply_execute("backward", configuration, inputs, ADOPTION_BACKWARD; kwargs...)
end

"""Rewrite one member of a report at `path`; the result is again canonical RFC 8785 JSON."""
function adoption_rewrite_member(report_bytes, path, value)
    document = Kamerton._parse_json(Vector{UInt8}(report_bytes))
    node = document
    for key in path[1:(end-1)]
        node = only(member.second for member in node.members if member.first == key)
    end
    node.members[findfirst(member -> member.first == path[end], node.members)] =
        path[end] => value
    return Vector{UInt8}(Kamerton._canonical_json(document))
end

"""
Golden apply `apply_id` on the adopted snapshot: the producer's next state, that apply's golden freeze
selection, and, after a reset, its `last_reset_event`.
"""
function adoption_apply(
    golden,
    configuration,
    producer,
    adopted;
    apply_id = "apply02",
    event = nothing,
)
    next(name) = producer.published[name]
    state = Dict(
        "parameters" => next("next_parameters.tensorpack"),
        "optimizer_state" => next("next_optimizer_state.json"),
        "optimizer_state_tensorpack" =>
            next("next_optimizer_state_tensorpack.tensorpack"),
        "neuron_reset_ledger" => next("next_neuron_reset_ledger.json"),
        "freeze_selection" => golden["$(apply_id)_freeze_selection"],
    )
    extra = event === nothing ? () : (("last_reset_event", APPLY_JSON, event),)
    return apply_execute(
        "apply-optimizer",
        configuration,
        (apply_inputs(golden, adopted; replace = state)..., extra...),
        APPLY_NEXT,
    )
end

"""Apply 1 as one train-step from the golden initial state."""
adoption_train_step(golden, roster_id, numeric_mode) = mktempdir() do directory
    request, sources, _ = train_step_golden_request(golden, roster_id, numeric_mode)
    train_step_run(request, sources, directory)
end

const RESET_NEXT = (APPLY_NEXT..., ("neuron_reset_event", APPLY_JSON))

"""Train-step inputs over an actual producer, retaining its report and optional historical reset event."""
function continuation_inputs(
    golden,
    producer;
    freeze = golden["apply01_freeze_selection"],
    history = nothing,
    report = true,
    replace = Dict{String,Vector{UInt8}}(),
)
    state = Tuple(
        (role, identity, producer.published[apply_file("next_$role", identity)]) for
        (role, identity) in (
            ("parameters", TRAIN_STEP_PACK),
            ("optimizer_state", TRAIN_STEP_STATE),
            ("optimizer_state_tensorpack", TRAIN_STEP_PACK),
            ("neuron_reset_ledger", TRAIN_STEP_STATE),
        )
    )
    inputs = (
        state...,
        ("input", TRAIN_STEP_PACK, golden["logical_input"]),
        ("target", TRAIN_STEP_PACK, golden["logical_target"]),
        ("freeze_selection", APPLY_JSON, freeze),
        ("initialization_record", APPLY_RECORD, golden["initialization_record"]),
        (
            report ?
            (("parameter_state_report", APPLY_JSON, producer.published["report.json"]),) : ()
        )...,
        (history === nothing ? () : (("last_reset_event", APPLY_JSON, history),))...,
    )
    return Tuple(
        (name, identity, get(replace, name, bytes)) for (name, identity, bytes) in inputs
    )
end

"""The batchless reset configuration (NAMESPACE-001: a reset has no workload) of a training configuration."""
reset_configuration(configuration) = ConfigurationRecord(
    contract_id = configuration.contract_id,
    model_configuration = configuration.model_configuration,
    workload_configuration = nothing,
    optimizer_configuration = configuration.optimizer_configuration,
    execution_configuration = configuration.execution_configuration,
)

"""The golden reset's coordinates as a canonical reset_selection leaf."""
function reset_selection(golden)
    event = train_step_members(train_step_json(golden["neuron_reset_event"]))
    coordinates = [
        Dict{String,Any}(
            "block_number" => train_step_members(slice)["block_number"],
            "intermediate_index" => train_step_members(slice)["intermediate_index"],
        ) for slice in event["selected_slices"]
    ]
    return Vector{UInt8}(
        Kamerton._canonical_json(Dict{String,Any}("selected_coordinates" => coordinates)),
    )
end

"""reset-neurons on `producer`'s next state, adopted through its report, with `replace` substituting inputs."""
function reset_run(
    golden,
    configuration,
    producer;
    replace = Dict{String,Vector{UInt8}}(),
    extra = (),
    report = true,
    executor = Kamerton._RunnerForwardExecutor(),
)
    next(name) = producer.published[name]
    inputs = (
        ("parameters", TRAIN_STEP_PACK, next("next_parameters.tensorpack")),
        ("optimizer_state", TRAIN_STEP_STATE, next("next_optimizer_state.json")),
        (
            "optimizer_state_tensorpack",
            TRAIN_STEP_PACK,
            next("next_optimizer_state_tensorpack.tensorpack"),
        ),
        ("neuron_reset_ledger", TRAIN_STEP_STATE, next("next_neuron_reset_ledger.json")),
        ("initialization_record", APPLY_RECORD, golden["initialization_record"]),
        ("reset_selection", APPLY_JSON, reset_selection(golden)),
        (report ? (("parameter_state_report", APPLY_JSON, next("report.json")),) : ())...,
    )
    inputs = (
        Tuple(
            (name, identity, get(replace, name, bytes)) for
            (name, identity, bytes) in inputs
        )...,
        extra...,
    )
    return apply_execute("reset-neurons", configuration, inputs, RESET_NEXT; executor)
end

"""Applies 1 and 2 from the golden initial state through the verbs: train-step, adopting backward, apply-optimizer."""
function reset_prefix(golden, roster_id, numeric_mode)
    configuration = apply_configuration(golden, roster_id, numeric_mode)
    train = adoption_train_step(golden, roster_id, numeric_mode)
    adopted = adoption_backward(
        golden,
        configuration,
        train.published["next_parameters.tensorpack"];
        producer = train,
    )
    return configuration, adoption_apply(golden, configuration, train, adopted)
end

"""Applies 1 and 2, reset-neurons, and continued applies 3 and 4 from the golden initial state."""
function reset_continuation_chain(golden, roster_id, numeric_mode)
    configuration, applied2 = reset_prefix(golden, roster_id, numeric_mode)
    reset = reset_run(golden, reset_configuration(configuration), applied2)
    event = reset.published["neuron_reset_event.json"]
    adopted3 = adoption_backward(
        golden,
        configuration,
        reset.published["next_parameters.tensorpack"];
        producer = reset,
        extra = (("last_reset_event", APPLY_JSON, event),),
    )
    applied3 =
        adoption_apply(golden, configuration, reset, adopted3; apply_id = "apply03", event)
    adopted4 = adoption_backward(
        golden,
        configuration,
        applied3.published["next_parameters.tensorpack"];
        producer = applied3,
    )
    applied4 = adoption_apply(
        golden,
        configuration,
        applied3,
        adopted4;
        apply_id = "apply04",
        event,
    )
    return (; configuration, applied2, reset, event, adopted3, applied3, adopted4, applied4)
end
train_provenance(run) =
    train_step_members(adoption_report(run.published["report.json"])["provenance"])
train_update_side(run, side) =
    train_step_members(train_step_members(train_provenance(run)["update_evidence"])[side])

"""Shared initial or adopted state and repeated ordinary batch roles; no new sequence wire object."""
function train_inputs(
    golden;
    count = 2,
    producer = nothing,
    history = nothing,
    freeze = golden["apply01_freeze_selection"],
)
    shared =
        producer === nothing ?
        Tuple(
            (name, identity, name == "freeze_selection" ? freeze : golden[role]) for
            (name, role, identity) in TRAIN_STEP_INPUTS if name ∉ ("input", "target")
        ) :
        Tuple(
            item for item in continuation_inputs(golden, producer; history, freeze) if
            item[1] ∉ ("input", "target")
        )
    batches = Tuple(
        (
            "step_$(lpad(string(index), 8, '0'))_$role",
            TRAIN_STEP_PACK,
            golden["logical_$role"],
        ) for index = 0:(count-1) for role in ("input", "target")
    )
    return (shared..., batches...)
end
