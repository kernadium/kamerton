function _runner_capture_publication_admission(request)
    request.verb in ("backward", "backward-from-cache", "train-step") || throw(
        RunnerError(
            :operation_not_implemented,
            "capture preparation requires a graph reverse",
        ),
    )
    references = Dict(reference.name => reference for reference in request.inputs)
    declarations = Dict(output.name => output for output in request.expected_outputs)
    haskey(references, "diagnostic_capture_selection") &&
    haskey(declarations, "diagnostic_capture") || throw(
        ConfigurationError("capture preparation requires paired selection and output"),
    )
    selection = references["diagnostic_capture_selection"]
    _runner_require_protocol_json(selection; operation = "diagnostic capture")
    _runner_require_identity(
        declarations["diagnostic_capture"],
        _RUNNER_TENSORPACK_IDENTITY,
        "diagnostic capture output",
    )
    return selection, declarations
end

function _runner_capture_report_binding(executor, artifacts, report_artifact, payload)
    report = _runner_decode_producer_report(report_artifact, "diagnostic capture report")
    report.verb in ("backward", "backward-from-cache", "train-step") ||
        throw(_runner_producer_mismatch("report verb cannot produce a diagnostic capture"))
    isempty(report.provenance["train_steps"]) &&
    report.provenance["selftest"] === nothing || throw(
        _runner_producer_mismatch(
            "diagnostic capture producer carries unrelated provenance",
        ),
    )
    _runner_same_content(
        _runner_producer_artifact(report.inputs, "parameters", "input"),
        artifacts["parameters"].reference,
    ) && _runner_same_content(
        _runner_producer_artifact(report.outputs, "diagnostic_capture", "output"),
        payload.reference,
    ) || throw(
        _runner_producer_mismatch(
            "diagnostic capture payload or parameter identity differs",
        ),
    )
    snapshots = filter(report.provenance["snapshots"]) do value
        value isa _JsonObject &&
            get(Dict(value.members), "snapshot_identity", nothing) isa _JsonObject &&
            get(Dict(Dict(value.members)["snapshot_identity"].members), "type", nothing) == "diagnostic_capture_v1"
    end
    length(snapshots) == 1 ||
        throw(_runner_producer_mismatch("report must bind exactly one diagnostic capture"))
    snapshot = Dict(only(snapshots).members)
    _runner_inspect_producer(executor, snapshot["producer_identity"])
    return report, snapshots, snapshot
end

function _runner_capture_original_input(report, snapshot)
    input_identity = if report.verb == "backward-from-cache"
        rows = _runner_array(snapshot["input_artifact_identities"], "capture original input")
        length(rows) == 1 || throw(
            _runner_producer_mismatch("cache capture must bind one original input"),
        )
        _runner_closed_object(
            only(rows),
            ("name", "contract_id", "media_type", "byte_count", "sha256"),
            "capture original input",
        )
    else
        _runner_content_identity(_runner_producer_artifact(report.inputs, "input", "input"))
    end
    input_identity["name"] == "input" &&
    input_identity["contract_id"] == _RUNNER_TENSORPACK_IDENTITY[1] &&
    input_identity["media_type"] == _RUNNER_TENSORPACK_IDENTITY[2] ||
        throw(_runner_producer_mismatch("capture original input contract differs"))
    _runner_byte_count(input_identity["byte_count"], "capture original input byte count")
    _runner_sha256(input_identity["sha256"], "capture original input digest")
    return input_identity
end

function _runner_capture_cache_binding(cache, report, artifacts, decoded, snapshot)
    if cache !== nothing
        all(
            name -> cache.metadata[name] == decoded.metadata[name],
            ("batch_identity", "parameter_generation_id"),
        ) &&
        cache.metadata["integrity_digest"] == decoded.metadata["cache_integrity_digest"] &&
        _canonical_json(cache.producer) == _canonical_json(snapshot["producer_identity"]) ||
            throw(
                _runner_producer_mismatch(
                    "capture does not belong to the supplied activation cache",
                ),
            )
        report.verb == "backward-from-cache" &&
            !_runner_same_content(
                _runner_producer_artifact(report.inputs, "activation_cache", "input"),
                artifacts["activation_cache"].reference,
            ) &&
            throw(_runner_producer_mismatch("capture consumed another activation cache"))
    end
end

function _runner_capture_update_binding(report, generation)
    if report.verb == "train-step"
        _runner_complete_update_evidence(report)
        before = _runner_closed_object(
            Dict(report.provenance["update_evidence"].members)["before"],
            _RUNNER_UPDATE_SIDE_FIELDS,
            "capture update before",
        )
        before["parameter_generation_id"] == generation || throw(
            _runner_producer_mismatch(
                "capture generation differs from the incoming update generation",
            ),
        )
    else
        report.provenance["update_evidence"] ===
        report.provenance["source_state_configuration_sha256"] ===
        nothing || throw(
            _runner_producer_mismatch("graph-only capture carries optimizer provenance"),
        )
    end
end

function _runner_require_capture_selection_groups(
    selection,
    groups,
    mismatch_message::String,
)
    _runner_require_protocol_json(selection; operation = "diagnostic capture")
    selection_bytes = _canonical_json(Dict("signal_groups" => collect(groups)))
    selection.byte_count == length(selection_bytes) &&
    selection.sha256 == bytes2hex(sha256(selection_bytes)) ||
        throw(_runner_producer_mismatch(mismatch_message))
    return nothing
end

"""Inactive producer join, reusing the same graph record as its authenticated reader."""
function _runner_capture_publication(
    request,
    configuration,
    capture_bytes,
    gradient_snapshot,
)
    selection, declarations = _runner_capture_publication_admission(request)
    payload = RunnerArtifactPayload(declarations["diagnostic_capture"], capture_bytes)
    decoded = _runner_capture_decode(configuration, payload)
    _runner_require_capture_selection_groups(
        selection,
        decoded.groups,
        "retained capture differs from its selected groups",
    )
    identity = gradient_snapshot["snapshot_identity"]
    identity["type"] == "gradient_snapshot_v1" &&
    identity["producer_verb"] == request.verb &&
    identity["phase"] == "backward" &&
    gradient_snapshot["parameter_generation_id"] ==
    decoded.metadata["parameter_generation_id"] || throw(
        _runner_producer_mismatch("capture and parameter gradients have different owners"),
    )
    foreach(_runner_capture_finite, decoded.records)
    snapshot = _runner_graph_snapshot_record(;
        execution = _runner_request_execution_object(request),
        configuration_digest = _runner_request_configuration_digest(request),
        model = configuration.model_configuration,
        generation_id = gradient_snapshot["parameter_generation_id"],
        fingerprint = gradient_snapshot["parameter_fingerprint_sha256"],
        input_identity = only(gradient_snapshot["input_artifact_identities"]),
        target_identity = gradient_snapshot["target_artifact_identity"],
        producer = gradient_snapshot["producer_identity"],
        producer_verb = request.verb,
        payload_inventory = _runner_payload_inventory(payload; activation_cache = true),
        versions = _runner_consumed_versions(),
        phase = "backward",
        snapshot_type = "diagnostic_capture_v1",
        payload_name = "diagnostic_capture",
    )
    # The payload inventory and snapshot type differ; every other graph binding
    # must be exactly the same as the parameter-gradient record from this run.
    for name in keys(snapshot)
        name in ("snapshot_identity", "payload_inventory_identity") && continue
        _canonical_json(snapshot[name]) == _canonical_json(gradient_snapshot[name]) ||
            throw(_runner_producer_mismatch("capture graph binding differs: " * name))
    end
    return payload, snapshot
end

"""Inactive capture reader: join report/selection/graph identities before reading values."""
function _runner_capture_authority(
    executor,
    request,
    configuration,
    artifacts;
    cache = nothing,
)
    report_artifact = artifacts["diagnostic_capture_report"]
    payload = artifacts["diagnostic_capture"]
    report, snapshots, snapshot =
        _runner_capture_report_binding(executor, artifacts, report_artifact, payload)
    decoded = _runner_capture_decode(configuration, payload)
    generation = decoded.metadata["parameter_generation_id"]
    parameters =
        _runner_forward_parameters(configuration, artifacts["parameters"]; generation)
    selection =
        _runner_producer_artifact(report.inputs, "diagnostic_capture_selection", "input")
    _runner_require_capture_selection_groups(
        selection,
        decoded.groups,
        "capture inventory does not equal its authenticated selection",
    )
    input_identity = _runner_capture_original_input(report, snapshot)
    execution = _runner_request_execution_object(request)
    expected = _runner_graph_snapshot_record(;
        execution,
        configuration_digest = _runner_request_configuration_digest(request),
        model = configuration.model_configuration,
        generation_id = generation,
        fingerprint = _parameter_generation_id(parameters.entries).value,
        input_identity,
        target_identity = _runner_content_identity(
            _runner_producer_artifact(report.inputs, "target", "input"),
        ),
        producer = snapshot["producer_identity"],
        producer_verb = report.verb,
        # Reuse the mixed-dtype physical inventory projection. The activation_cache
        # keyword selects dtype handling only, not cache identity or authority.
        payload_inventory = _runner_payload_inventory(payload; activation_cache = true),
        versions = _runner_consumed_versions(),
        phase = "backward",
        snapshot_type = "diagnostic_capture_v1",
        payload_name = "diagnostic_capture",
    )
    _canonical_json(expected) == _canonical_json(only(snapshots)) &&
    _canonical_json(report.execution) == _canonical_json(execution) ||
        throw(_runner_producer_mismatch("diagnostic capture graph bindings differ"))
    if haskey(artifacts, "gradient_snapshot_report")
        gradient_report = artifacts["gradient_snapshot_report"].reference
        gradient_report.sha256 == report_artifact.reference.sha256 &&
        gradient_report.byte_count == report_artifact.reference.byte_count || throw(
            _runner_producer_mismatch(
                "capture and parameter gradients came from different invocations",
            ),
        )
    end
    _runner_capture_cache_binding(cache, report, artifacts, decoded, snapshot)
    _runner_capture_update_binding(report, generation)
    # Values become diagnostic inputs only after the complete authority join.
    foreach(_runner_capture_finite, decoded.records)
    return merge(decoded, (; parameters, snapshot = only(snapshots), report))
end
