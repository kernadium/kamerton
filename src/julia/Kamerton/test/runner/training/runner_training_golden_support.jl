# Shared helpers for the golden training-verb tests (train-step, apply-optimizer, backward adoption):
# authenticated golden cells, ordinary file-path requests and runs, tensor
# record access, ordered-integer distances printed as evidence, and the engine optimizer oracle.
const TRAIN_STEP_GOLDEN_ROOT = normpath(joinpath(@__DIR__, "../../../../../.."))
const TRAIN_STEP_PACK =
    ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")
const TRAIN_STEP_STATE = ("kamerton:optimizer_state:1.0", "application/json")
const TRAIN_STEP_CELLS = Tuple(
    (roster, mode) for roster in ("1-adv", "2a", "2b", "3") for mode in ("bf16", "fp32")
)
const TRAIN_STEP_SOURCE = (
    "KAMERTON_SOURCE_COMMIT" => "0123456789abcdef0123456789abcdef01234567",
    "KAMERTON_SOURCE_TREE" => "89abcdef0123456789abcdef0123456789abcdef",
)
# (role, golden role for the first apply, contract and media type), in PROTOCOL-001 order.
const TRAIN_STEP_INPUTS = (
    ("parameters", "apply01_starting_parameters", TRAIN_STEP_PACK),
    ("input", "logical_input", TRAIN_STEP_PACK),
    ("target", "logical_target", TRAIN_STEP_PACK),
    ("optimizer_state", "apply01_starting_optimizer_state", TRAIN_STEP_STATE),
    (
        "optimizer_state_tensorpack",
        "apply01_starting_optimizer_state_tensorpack",
        TRAIN_STEP_PACK,
    ),
    ("neuron_reset_ledger", "apply01_starting_neuron_reset_ledger", TRAIN_STEP_STATE),
    (
        "freeze_selection",
        "apply01_freeze_selection",
        ("kamerton:engine_protocol:1.0", "application/json"),
    ),
    (
        "initialization_record",
        "initialization_record",
        ("kamerton:initialization:1.0", "application/json"),
    ),
)
const TRAIN_STEP_OUTPUTS = (
    ("output", TRAIN_STEP_PACK),
    ("backward_output", TRAIN_STEP_PACK),
    ("gradient_snapshot", TRAIN_STEP_PACK),
    ("next_parameters", TRAIN_STEP_PACK),
    ("next_optimizer_state", TRAIN_STEP_STATE),
    ("next_optimizer_state_tensorpack", TRAIN_STEP_PACK),
    ("next_neuron_reset_ledger", TRAIN_STEP_STATE),
)

train_step_members(value) = Dict(value.members)
train_step_json(bytes) = Kamerton._parse_json(Vector{UInt8}(bytes))
train_step_sha(bytes) = bytes2hex(Kamerton.sha256(bytes))
train_step_extension(identity) = identity == TRAIN_STEP_PACK ? "tensorpack" : "json"

"""Role => bytes for one golden training cell, authenticated from the canonical status locator."""
train_step_golden_cell(roster_id, numeric_mode) =
    authenticated_golden_case_bytes(roster_id, numeric_mode)

function train_step_execution(roster_id, numeric_mode; backend = :host)
    backend in (:host, :reactant) || error("Unknown test backend: $backend")
    if backend === :host
        return cpu_blas_test_execution(
            "golden_train_step_$(roster_id)_$(numeric_mode)";
            compute_dtype = Symbol(numeric_mode),
        )
    end
    return ExecutionConfiguration(
        engine_id = "julia",
        backend_id = "reactant_xla",
        provider_id = "reactant_project_owned_optimizer",
        configuration_id = "native_resident_phase",
        target_id = "native",
        device_id = "gfx1151",
        master_dtype = :fp32,
        compute_dtype = :bf16,
        accumulation_dtype = :fp32,
        storage_dtype = :bf16,
        materialization_permission = "none",
    )
end

"""One golden first apply as a train-step request; `replace` substitutes role bytes."""
function train_step_golden_request(
    golden,
    roster_id,
    numeric_mode;
    replace = Dict{String,Vector{UInt8}}(),
    extra_inputs = (),
    backend = :host,
)
    bytes = golden["configuration"]
    record = validate_configuration(
        parse_configuration(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = configuration_sha256(bytes),
        ),
    )
    configuration = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = record.model_configuration,
        workload_configuration = record.workload_configuration,
        optimizer_configuration = record.optimizer_configuration,
        execution_configuration = train_step_execution(roster_id, numeric_mode; backend),
    )
    sources = (
        Tuple(
            RunnerArtifactPayload(
                RunnerOutputDeclaration(
                    name,
                    identity...,
                    "$name.$(train_step_extension(identity))",
                ),
                get(replace, name, golden[role]),
            ) for (name, role, identity) in TRAIN_STEP_INPUTS
        )...,
        extra_inputs...,
    )
    outputs = Tuple(
        RunnerOutputDeclaration(
            name,
            identity...,
            "out/$name.$(train_step_extension(identity))",
        ) for (name, identity) in TRAIN_STEP_OUTPUTS
    )
    document = request_document(
        verb = "train-step",
        request_id = "golden-train-step-$(roster_id)-$(numeric_mode)",
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(source.reference for source in sources),
        expected_outputs = outputs,
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    return parse_request(Kamerton._canonical_json(document)), sources, configuration
end

"""Run the ordinary file path in `directory`; return the exit code and every published file."""
function train_step_run(
    request,
    sources,
    directory;
    environment = TRAIN_STEP_SOURCE,
    executor = Kamerton._RunnerForwardExecutor(),
)
    mkpath(joinpath(directory, "out"))
    write(joinpath(directory, "request.json"), request.canonical_json)
    for source in sources
        write(joinpath(directory, source.reference.path), source.bytes)
    end
    exit_code = withenv(environment...) do
        Kamerton._runner_ordinary_process(request, directory, "out/report.json"; executor)
    end
    published = Dict(
        name => read(joinpath(directory, "out", name)) for
        name in readdir(joinpath(directory, "out"))
    )
    return (; exit_code, published)
end

function train_step_records(bytes)
    payload = Vector{UInt8}(bytes)
    records = read_tensor_pack(
        payload;
        expected_sha256 = train_step_sha(payload),
        resource_budget = TensorPackResourceBudget(
            maximum_file_byte_count = length(payload),
            maximum_tensor_count = 4096,
            maximum_total_payload_byte_count = length(payload),
        ),
    )
    return Dict(record.name => record for record in records)
end

train_step_payload(record) = Vector{UInt8}(record.payload_storage)

"""Ordered-integer distance between equal-width IEEE patterns; 0 means bit-identical."""
function train_step_distances(observed, expected)
    width = observed.dtype === Kamerton.BF16 ? 16 : 32
    words(record) =
        width == 16 ? Int64.(reinterpret(Int16, train_step_payload(record))) :
        Int64.(reinterpret(Int32, train_step_payload(record)))
    ordered(word) = word < 0 ? -(word & ((Int64(1) << (width - 1)) - 1)) : word
    return [
        abs(ordered(left) - ordered(right)) for
        (left, right) in zip(words(observed), words(expected))
    ]
end

function train_step_evidence(label, observed::Dict, expected::Dict)
    for name in sort(collect(keys(observed)))
        distances = train_step_distances(observed[name], expected[name])
        all(iszero, distances) && continue
        println(
            "GOLDEN_TRAIN_STEP $label $name elements=",
            length(distances),
            " exact=",
            count(iszero, distances),
            " max_distance=",
            maximum(distances),
        )
    end
end

function train_step_oracle_gradient_views(parameters, gradient_bytes)
    gradients = train_step_records(gradient_bytes)
    views = Dict{String,TensorView}()
    for entry in parameters
        name = entry.descriptor.name.canonical_name
        values = collect(reinterpret(Float32, train_step_payload(gradients[name])))
        shape = entry.descriptor.shape.dimensions
        views[name] = canonical_tensor_view(values, shape)
    end
    return views
end

"""
The engine optimizer applied once to `gradient_bytes` from the golden starting state of `apply`
under the freeze selection `freeze` (default: that apply's golden selection).
"""
function train_step_update_oracle(
    configuration,
    golden,
    gradient_bytes;
    apply = "apply01",
    freeze = golden["$(apply)_freeze_selection"],
)
    model = configuration.model_configuration
    descriptor_bytes = golden["$(apply)_starting_optimizer_state"]
    descriptor = Kamerton._decode_optimizer_descriptor(descriptor_bytes)
    parameter_bytes = golden["$(apply)_starting_parameters"]
    parameters = Kamerton._registry_from_state_records(
        model,
        read_tensor_pack(
            parameter_bytes;
            expected_sha256 = train_step_sha(parameter_bytes),
            resource_budget = Kamerton._engine_state_resource_budget(
                plan_parameter_shapes(model),
            ),
        ),
        descriptor.generation,
    )
    artifact = Kamerton.OptimizerStateArtifact(
        UInt64(length(descriptor_bytes)),
        train_step_sha(descriptor_bytes),
        descriptor.configuration_sha,
        descriptor.variant,
        descriptor.generation,
        descriptor.state_identity,
        descriptor.ledger_identity,
    )
    state = load_state(
        OptimizerStateBindings(configuration, parameters),
        OptimizerStateDump(
            String(copy(descriptor_bytes)),
            String(copy(golden["$(apply)_starting_optimizer_state_tensorpack"])),
            String(copy(golden["$(apply)_starting_neuron_reset_ledger"])),
            artifact,
        ),
    )
    views = train_step_oracle_gradient_views(parameters, gradient_bytes)
    ordinals = [
        parse(UInt64, value) for
        value in train_step_members(train_step_json(freeze))["frozen_cohort_ordinals"]
    ]
    candidate = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        model,
        configuration.optimizer_configuration,
        Kamerton.OptimizerStepRequest(
            parameters,
            Kamerton.GradientRegistry(parameters, views, Val(:owned)),
            state.optimizer_state,
            OptimizerFreezeSelection(model, ordinals),
            Kamerton._OptimizerOnlyContext(),
        ),
    )
    return (
        parameters = write_tensor_pack(
            Kamerton._engine_state_records(candidate.parameter_registry),
        ),
        state = write_tensor_pack(
            Kamerton._optimizer_state_records(candidate.optimizer_state, model),
        ),
        candidate,
        ledger = state.neuron_reset_generation_ledger,
    )
end

include("../execution/runner_state_adoption_test_support.jl")

function assert_golden_apply_continuation(
    configuration,
    golden,
    producer,
    adopted,
    applied;
    apply_id::String,
)
    produced = merge(
        golden,
        Dict(
            "$(apply_id)_starting_$(name)" =>
                producer.published[apply_file("next_$name", identity)] for
            (name, identity) in (
                ("parameters", TRAIN_STEP_PACK),
                ("optimizer_state", TRAIN_STEP_STATE),
                ("optimizer_state_tensorpack", TRAIN_STEP_PACK),
                ("neuron_reset_ledger", TRAIN_STEP_STATE),
            )
        ),
    )
    oracle = train_step_update_oracle(
        configuration,
        produced,
        adopted.published["gradient_snapshot.tensorpack"];
        apply = apply_id,
    )
    @test applied.published["next_parameters.tensorpack"] == oracle.parameters
    @test applied.published["next_optimizer_state_tensorpack.tensorpack"] == oracle.state
    return oracle
end

function cyclic_train_control_bytes(step_count)
    return Vector{UInt8}(
        Kamerton._canonical_json(
            Dict{String,Any}(
                "schema" => "kamerton.train-sequence-control/v1",
                "step_count" => step_count,
            ),
        ),
    )
end

function distinct_train_inputs(golden)
    base = train_inputs(golden; count = 2)
    record = only(values(train_step_records(golden["logical_input"])))
    values_copy = copy(reinterpret(Float32, train_step_payload(record)))
    values_copy[1] = Float32(values_copy[1] + 0.125f0)
    second_input = write_tensor_pack((
        TensorRecord(
            name = record.name,
            dtype = record.dtype,
            shape = record.shape,
            payload = collect(reinterpret(UInt8, values_copy)),
        ),
    ))
    return Tuple(
        (name, identity, name == "step_00000001_input" ? second_input : bytes) for
        (name, identity, bytes) in base
    )
end

function cyclic_distinct_train_inputs(golden; step_count = 5)
    return (
        distinct_train_inputs(golden)...,
        ("train_sequence_control", APPLY_JSON, cyclic_train_control_bytes(step_count)),
    )
end
