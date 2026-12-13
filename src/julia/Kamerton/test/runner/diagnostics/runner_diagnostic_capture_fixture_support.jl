function _capture_authority_host_inputs(cached)
    forward_request, configuration, _, inputs = runner_forward_fixture(
        loss = :mean_squared_error,
        extra_outputs = (backward_declaration("activation_cache", "out/cache.tensorpack"),),
    )
    forward = runner_backward_execute(forward_request, inputs)
    cache = only(
        output for output in forward.outputs if output.reference.name == "activation_cache"
    )
    cache_report = cache_report_artifact(forward)
    backward_inputs = cached ? (inputs[1], inputs[3], cache, cache_report) : inputs
    request = cache_request(
        cached ? "backward-from-cache" : "backward",
        configuration,
        backward_inputs,
        (
            backward_declaration("backward_output", "out/backward.tensorpack"),
            backward_declaration("gradient_snapshot", "out/gradient.tensorpack"),
        ),
    )
    result = runner_backward_execute(request, backward_inputs)
    result.exit_code == 0 || error("ordinary host fixture failed")
    gradient = only(
        output for output in result.outputs if output.reference.name == "gradient_snapshot"
    )
    report = backward_report(result)
    provenance = backward_members(report["provenance"])
    original = backward_members(only(provenance["snapshots"]))
    return configuration,
    inputs,
    cache,
    cache_report,
    backward_inputs,
    request,
    gradient,
    report,
    provenance,
    original
end

function _capture_authority_synthetic_payloads(
    core,
    configuration,
    cache,
    original,
    report,
    wrong_batch,
    wrong_selection,
)
    groups = core._RUNNER_CAPTURE_GROUPS
    metadata = core._runner_cache_decode(cache).metadata
    anchor = (
        batch_identity = wrong_batch ? "another_invocation" : metadata["batch_identity"],
        cache_integrity_digest = metadata["integrity_digest"],
        parameter_generation_id = original["parameter_generation_id"],
        capture_numeric_trace = false,
    )
    capture = RunnerArtifactPayload(
        backward_declaration("diagnostic_capture", "out/capture.tensorpack"),
        core._runner_capture_pack(
            configuration,
            groups,
            capture_test_records(configuration, groups),
            anchor,
        ),
    )
    selection = RunnerArtifactPayload(
        backward_declaration(
            "diagnostic_capture_selection",
            "selection.json",
            BACKWARD_PROTOCOL_JSON,
        ),
        core._canonical_json(
            Dict(
                "signal_groups" =>
                    wrong_selection ? ["output_gradient"] : collect(groups),
            ),
        ),
    )
    snapshot = core._runner_graph_snapshot_record(
        execution = report["requested_execution"],
        configuration_digest = configuration_sha256(serialize_configuration(configuration)),
        model = configuration.model_configuration,
        generation_id = anchor.parameter_generation_id,
        fingerprint = original["parameter_fingerprint_sha256"],
        input_identity = only(original["input_artifact_identities"]),
        target_identity = original["target_artifact_identity"],
        producer = original["producer_identity"],
        producer_verb = report["verb"],
        payload_inventory = core._runner_payload_inventory(
            capture;
            activation_cache = true,
        ),
        versions = core._runner_consumed_versions(),
        phase = "backward",
        snapshot_type = "diagnostic_capture_v1",
        payload_name = "diagnostic_capture",
    )
    return groups, anchor, capture, selection, snapshot
end

function _capture_authority_evidence(
    core,
    configuration,
    inputs,
    cache,
    cache_report,
    gradient,
    report,
    provenance,
    capture,
    selection,
    snapshot,
)
    provenance["snapshots"] = Any[provenance["snapshots"]..., snapshot]
    report["provenance"] = provenance
    report["inputs"] = Any[
        report["inputs"]...,
        core._runner_forward_artifact_document(selection.reference),
    ]
    report["outputs"] =
        Any[report["outputs"]..., core._runner_forward_artifact_document(capture.reference)]
    bytes = core._canonical_json(report)
    capture_report = RunnerArtifactPayload(
        backward_declaration(
            "diagnostic_capture_report",
            "capture-report.json",
            BACKWARD_PROTOCOL_JSON,
        ),
        bytes,
    )
    gradient_report = RunnerArtifactPayload(
        backward_declaration(
            "gradient_snapshot_report",
            "gradient-report.json",
            BACKWARD_PROTOCOL_JSON,
        ),
        bytes,
    )
    evidence =
        (inputs[1], cache, cache_report, gradient, gradient_report, capture, capture_report)
    return configuration, evidence
end

# Synthetic codec/port controls only; these are not numerical or native-route evidence.
function capture_test_records(configuration, groups)
    core = Kamerton
    return Tuple(
        begin
            count = prod(shape)
            payload =
                dtype === core.FP32 ? optimizer_test_payload(fill(0.25f0, Int(count))) :
                reduce(vcat, (UInt8[0x80, 0x3e] for _ = 1:Int(count)); init = UInt8[])
            TensorRecord(; name, dtype, shape, payload)
        end for (name, dtype, shape) in core._runner_capture_plan(configuration, groups)
    )
end

# Synthetic authority controls compose mock capture stores with an ordinary
# host report. The rebound reports are test fixtures, never retained engine
# execution evidence or a native route claim.
function capture_authority_fixture(;
    cached = false,
    wrong_batch = false,
    wrong_selection = false,
    prepared_producer = false,
    producer_mutation = identity -> nothing,
)
    core = Kamerton
    configuration,
    inputs,
    cache,
    cache_report,
    backward_inputs,
    request,
    gradient,
    report,
    provenance,
    original = _capture_authority_host_inputs(cached)
    groups, anchor, capture, selection, snapshot = _capture_authority_synthetic_payloads(
        core,
        configuration,
        cache,
        original,
        report,
        wrong_batch,
        wrong_selection,
    )
    if prepared_producer
        prepared_request = cache_request(
            request.verb,
            configuration,
            (backward_inputs..., selection),
            (
                request.expected_outputs...,
                backward_declaration("diagnostic_capture", "out/capture.tensorpack"),
            ),
        )
        gradient_binding = copy(original)
        gradient_binding["snapshot_identity"] =
            backward_members(original["snapshot_identity"])
        producer_mutation(gradient_binding)
        produced, producer_snapshot = core._runner_capture_publication(
            prepared_request,
            configuration,
            core._runner_bytes(capture.bytes),
            gradient_binding,
        )
        @test produced.bytes == capture.bytes
        @test core._canonical_json(producer_snapshot) == core._canonical_json(snapshot)
        snapshot = producer_snapshot
        report["request_id"] = prepared_request.request_id
        report["request_sha256"] = prepared_request.sha256
    end
    return _capture_authority_evidence(
        core,
        configuration,
        inputs,
        cache,
        cache_report,
        gradient,
        report,
        provenance,
        capture,
        selection,
        snapshot,
    )
end
