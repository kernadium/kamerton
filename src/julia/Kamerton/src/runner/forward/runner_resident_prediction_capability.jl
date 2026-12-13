"""Finite support rows; implemented is recorded only after the library probe completes."""
function _runner_resident_forward_rows(engine::String; observed_provider = nothing)
    return Any[
        Dict{String,Any}(
            "resolved_execution" => row["resolved_execution"],
            "status" =>
                row["resolved_execution"]["provider_id"] == observed_provider ?
                "implemented" : "not_started",
        ) for row in _runner_training_state_residency(engine)
    ]
end

"""Bind an executed loaded-model probe into the existing retained evidence assessment."""
function _runner_bind_resident_forward_evidence(
    document,
    engine,
    provider;
    observed_rows = _runner_resident_forward_rows(engine; observed_provider = provider),
)
    bound = copy(document)
    bound["resident_forward_sequence"] = observed_rows
    delete!(bound, "assessment_identity")
    bound["assessment_identity"] = bytes2hex(sha256(_canonical_json(bound)))
    return bound
end

function _runner_resident_forward_evidence_fields(document)
    return any(member -> member.first == "resident_forward_sequence", document.members) ?
           ("resident_forward_sequence",) : ()
end

function _runner_validate_resident_forward_assessment(root, document, engine)
    haskey(root, "resident_forward_sequence") || return nothing
    _runner_validate_resident_forward_rows(root["resident_forward_sequence"], engine)
    _runner_device_assessment_identity(document) == root["assessment_identity"] || throw(
        RunnerError(:invalid_result, "loaded forward support is not bound by assessment"),
    )
    return nothing
end

function _runner_validate_resident_forward_rows(value, engine)
    rows = _runner_array(value, "resident_forward_sequence")
    expected = _runner_resident_forward_rows(engine)
    length(rows) == length(expected) ||
        throw(RunnerError(:invalid_result, "resident forward route denominator differs"))
    for (value, declaration) in zip(rows, expected)
        row = _runner_closed_object(
            value,
            ("resolved_execution", "status"),
            "resident forward row",
        )
        _canonical_json(row["resolved_execution"]) ==
        _canonical_json(declaration["resolved_execution"]) &&
        row["status"] in ("implemented", "not_started") ||
            throw(RunnerError(:invalid_result, "resident forward route or status differs"))
    end
    return nothing
end

function _runner_add_resident_forward_capability!(result, evidence)
    haskey(evidence.root, "resident_forward_sequence") &&
        (result["resident_forward_sequence"] = evidence.root["resident_forward_sequence"])
    return result
end

function _runner_require_resident_forward_evidence(result, evidence)
    haskey(evidence.root, "resident_forward_sequence") || return nothing
    _canonical_json(result["resident_forward_sequence"]) ==
    _canonical_json(evidence.root["resident_forward_sequence"]) || throw(
        RunnerError(
            :invalid_result,
            "resident forward support differs from executed evidence",
        ),
    )
    return nothing
end

function _runner_prediction_support_fixture(execution)
    # Independent exact oracle: nonsymmetric projections, nonzero feed-forward,
    # and nonidentity normalization. Each selected RMS denominator is exactly 2;
    # SiLU(64/128) rounds to its input because 1+exp(-64) rounds to 1.
    # First: normalized (4,0), gate (64,128), up (1/64,1/32), product (1,4),
    # down (-2,2), residual (0,2), final (0,4), output (12,28).
    # Second: normalized (0,-4), gate (128,64), up (-1/64,0), product (-2,0),
    # down (2,2), residual (2,0), final (2,0), output (4,10).
    # This support-only fixture is not accuracy/scale/matrix-unit qualification.
    model = ModelConfiguration(
        input_width = 2,
        model_width = 2,
        intermediate_width = 2,
        block_count = 1,
        output_width = 2,
        output_bias = false,
        rms_epsilon = 2.0,
    )
    configuration = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = nothing,
        ),
        optimizer_configuration = nothing,
        execution_configuration = execution,
    )
    parameters = _initialize_parameters(model, _runner_prediction_support_parameter)
    inputs = [
        native_tensor_view(
            reshape(Float32[values...], 1, 2);
            transform = NormalizedLayoutTransform(
                (UInt8(0), UInt8(1)),
                (UInt64(1), UInt64(1)),
            ),
        ) for values in ((0.0f0, 1.0f0), (-2.0f0, 0.0f0))
    ]
    return (;
        configuration,
        parameters,
        inputs,
        expected = ((12.0f0, 28.0f0), (4.0f0, 10.0f0)),
        expected_bf16 = (
            (UInt16(0x4140), UInt16(0x41e0)),
            (UInt16(0x4080), UInt16(0x4120)),
        ),
        expected_fp32 = (
            (UInt32(0x41400000), UInt32(0x41e00000)),
            (UInt32(0x40800000), UInt32(0x41200000)),
        ),
    )
end

function _runner_prediction_support_parameter(
    model::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
    index::UInt64,
)
    name = descriptor.name.canonical_name
    name == "input_projection.weight" && return (0.0f0, 2.0f0, 1.0f0, 0.0f0)[index+1]
    name == "output_projection.weight" && return (2.0f0, 3.0f0, 5.0f0, 7.0f0)[index+1]
    name == "final_normalization.normalization_scale" && return (2.0f0, 4.0f0)[index+1]
    endswith(name, "normalization_scale") && return 4.0f0
    endswith(name, "gate_projection.weight") &&
        return (16.0f0, -32.0f0, 32.0f0, -16.0f0)[index+1]
    endswith(name, "up_projection.weight") &&
        return (1.0f0 / 256, 1.0f0 / 256, 2.0f0 / 256, 0.0f0)[index+1]
    return (-1.0f0, -1.0f0 / 4, -1.0f0, 3.0f0 / 4)[index+1]
end

_runner_prediction_matches(output, fixture, index) =
    Tuple(compute_cast(Float32, vec(Array(output)))) == fixture.expected[index]
_runner_prediction_matches(output::TensorView{BFloat16}, fixture, index) =
    Tuple(destination_bits(value) for value in output) == fixture.expected_bf16[index]

function _runner_resident_prediction_probe(fixture)
    owner = load_prediction(fixture.configuration, fixture.parameters)
    return _runner_resident_prediction_probe(owner, fixture)
end

"""Every loaded route must execute; only an explicit absent-route refusal is not_started."""
function _runner_observe_resident_forward_rows(
    engine;
    probe = _runner_resident_prediction_probe,
)
    rows = _runner_resident_forward_rows(engine)
    for row in rows
        execution =
            _execution_from_json(_parse_json(_canonical_json(row["resolved_execution"])))
        try
            probe(_runner_prediction_support_fixture(execution))
            row["status"] = "implemented"
        catch error
            error isa CapabilityRefused &&
                error.message in (
                    "resident_prediction_route_not_implemented",
                    "reactant_resident_prediction_route_not_implemented",
                ) &&
                continue
            throw(error)
        end
    end
    return rows
end

"""Probe all loaded routes after the ordinary target gate, not only the requested provider."""
function _runner_probe_resident_forward(observation, fixture)
    fixture === nothing && return observation
    prepared = fixture()
    execution = prepared.configuration.execution_configuration
    return merge(
        observation,
        (;
            resident_forward_sequence = _runner_observe_resident_forward_rows(
                execution.engine_id,
            )
        ),
    )
end

"""Two cycles must produce fresh objects and independently known, input-dependent values."""
function _runner_resident_prediction_probe(owner, fixture)
    prepared = _prediction_prepared_identity(owner)
    observed_outputs = Any[]
    function observe(result, index)
        output = result
        _prediction_prepared_identity(owner) === prepared || throw(
            EngineError(
                :prediction_execution_failed,
                "resident prediction replaced prepared weights",
            ),
        )
        any(previous -> output === previous, observed_outputs) && throw(
            EngineError(
                :prediction_execution_failed,
                "resident prediction returned a cached output",
            ),
        )
        _runner_prediction_matches(output, fixture, index) || throw(
            EngineError(
                :prediction_execution_failed,
                "resident prediction differs from fixed support oracle",
            ),
        )
        push!(observed_outputs, output)
    end
    _runner_predict_sequence!(owner, fixture.inputs, 2 * length(fixture.inputs); observe)
    return nothing
end
