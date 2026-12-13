function _runner_selftest_native_forward_request(executor, configuration, inputs)
    forward_request = _runner_selftest_phase_request(
        "forward",
        configuration;
        inputs,
        outputs = ("output", "loss", "activation_cache"),
    )
    _runner_admit_forward(executor, forward_request, configuration)
    return forward_request
end

_runner_admit_selftest_execution(::AbstractRunnerExecutor, execution) =
    _runner_forward_not_implemented("selftest executor is not an admitted ordinary route")






"""Private ordinary phase request; no report, process output or new public verb is invented."""
function _runner_selftest_phase_request(verb, configuration; inputs = (), outputs = ())
    document = Dict(_parse_json(serialize_configuration(configuration)).members)
    root = Dict{String,Any}(
        "contract_id" => _RUNNER_PROTOCOL_CONTRACT_ID,
        "request_id" => "selftest-" * verb,
        "verb" => verb,
        "output_directory" => "selftest-private",
        "requested_execution" => document["execution_configuration"],
        "allow_substitution" => false,
        "configuration" => document,
        "inputs" =>
            [_runner_forward_artifact_document(value.reference) for value in inputs],
        "expected_outputs" => [
            Dict(
                "name" => name,
                "contract_id" => "kamerton:tensorpack:1.0",
                "media_type" => "application/vnd.kamerton.tensorpack.v1",
                "path" => "selftest-private/" * name * ".tensorpack",
            ) for name in outputs
        ],
    )
    return parse_request(_canonical_json(root))
end

"""Run the selected native cached-forward and backward products, never host graph math."""

function _runner_selftest_graph_fixture(context, row, execution)
    payload = Dict(
        _runner_selftest_json(_runner_selftest_shared_bytes(context, row["input_sha256"])).members,
    )
    source = _runner_selftest_case(context, only(payload["source_case_manifests"]))
    configuration = _runner_selftest_configuration(context, source, execution)
    inputs = Tuple(
        _runner_selftest_payload(context, source.artifacts[role], name) for
        (role, name) in (
            ("initial_parameters", "parameters"),
            ("logical_input", "input"),
            ("logical_target", "target"),
        )
    )
    return (; source, configuration, inputs)
end

function _runner_native_selftest_graph_products(
    executor::AbstractRunnerExecutor,
    context,
    row,
    execution,
)
    (; source, configuration, inputs) =
        _runner_selftest_graph_fixture(context, row, execution)
    sources = _runner_graph_sources(configuration, inputs)
    forward_request =
        _runner_selftest_native_forward_request(executor, configuration, inputs)
    forward = _runner_native_training_products(
        executor,
        forward_request,
        configuration,
        merge(sources, (; retain_cache = true)),
    )
    _runner_cache_tensor_views(
        configuration,
        forward.records;
        expected = _runner_device_cache_plan(configuration),
    )
    forward_records = Tuple(
        TensorRecord(
            name = record.name == "output" ? "output_projection" : record.name,
            dtype = record.dtype,
            shape = record.shape,
            payload = _payload_bytes(record),
        ) for record in forward.records if
        record.name == "output" || endswith(record.name, ".next_residual_stream")
    )
    backward_request = _runner_selftest_phase_request(
        "backward",
        configuration;
        inputs,
        outputs = ("backward_output", "gradient_snapshot"),
    )
    _runner_admit_backward(executor, backward_request, configuration)
    backward =
        _runner_native_training_products(executor, backward_request, configuration, sources)
    _runner_require_backward_products(configuration, backward)
    backward.source_parameter_generation_id ==
    sources.parameters.parameter_generation_id.value || throw(
        RunnerError(
            :snapshot_binding_failed,
            "native selftest backward generation differs",
        ),
    )
    backward_records = _runner_selftest_backward_records(backward)
    return (; configuration, source, forward_records, backward_records)
end

"""Project the same authenticated native backward products, including their scalar loss."""
function _runner_selftest_backward_records(backward)
    projected = _runner_selftest_graph_store_records(
        Dict(
            record.name => record for
            record in (backward.backward_records..., backward.gradient_records...)
        ),
        "canonical_backward_v1",
    )
    return Tuple(
        TensorRecord(;
            name,
            dtype = record.dtype,
            shape = record.shape,
            payload = _payload_bytes(record),
        ) for (name, record) in sort!(collect(projected); by = first)
    )
end

"""Reuse the same imported-gradient native optimizer path as ordinary apply-optimizer."""

function _runner_native_selftest_apply_candidate(
    executor::AbstractRunnerExecutor,
    configuration;
    parameters,
    gradients,
    input_sha256,
    target_sha256,
    state,
    initialization,
    freeze,
    last_reset_event = nothing,
)
    request = _runner_selftest_phase_request("apply-optimizer", configuration)
    _runner_admit_apply_execution(executor, configuration.execution_configuration)
    authority = (; parameters, input_sha256, target_sha256)
    admitted = (; state, initialization, freeze, history = last_reset_event)
    return _runner_apply_execution_candidate(
        executor,
        request,
        configuration,
        authority,
        admitted,
        gradients,
    )
end
