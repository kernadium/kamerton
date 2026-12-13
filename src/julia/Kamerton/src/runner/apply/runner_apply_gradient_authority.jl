function _runner_gradient_report_snapshot(report)
    report.verb in _RUNNER_GRADIENT_PRODUCERS ||
        throw(_runner_producer_mismatch("a $(report.verb) report cannot bind gradients"))
    provenance = report.provenance
    isempty(provenance["train_steps"]) && provenance["selftest"] === nothing || throw(
        _runner_producer_mismatch(
            "gradient producer provenance carries train or selftest records",
        ),
    )
    report.verb in ("backward", "backward-from-cache") &&
        (
            provenance["update_evidence"] !== nothing ||
            provenance["source_state_configuration_sha256"] !== nothing
        ) &&
        throw(_runner_producer_mismatch("a graph producer carries optimizer provenance"))
    snapshots = filter(provenance["snapshots"]) do snapshot
        snapshot isa _JsonObject &&
            get(Dict(snapshot.members), "snapshot_identity", nothing) isa _JsonObject &&
            get(
                Dict(Dict(snapshot.members)["snapshot_identity"].members),
                "type",
                nothing,
            ) == "gradient_snapshot_v1"
    end
    length(snapshots) == 1 ||
        throw(_runner_producer_mismatch("producer must bind exactly one gradient snapshot"))
    snapshot = Dict(only(snapshots).members)
    _runner_require_snapshot_versions(snapshot)
    _runner_validate_snapshot_producer(get(snapshot, "producer_identity", nothing))
    generation = get(snapshot, "parameter_generation_id", nothing)
    generation isa String && _is_sha256(generation) || throw(
        _runner_producer_mismatch("gradient snapshot generation is not a SHA-256 identity"),
    )
    return snapshots, snapshot, generation
end

function _runner_gradient_original_input(report, snapshot, capture_preparation)
    input_identity = if report.verb == "backward-from-cache"
        expected_roles =
            Set(("parameters", "target", "activation_cache", "activation_cache_report"))
        # Only the inactive inspection preparation may join the proposed capture
        # selection; ordinary optimizer admission keeps its installed role set.
        capture_preparation && push!(expected_roles, "diagnostic_capture_selection")
        Set(keys(report.inputs)) == expected_roles || throw(
            _runner_producer_mismatch(
                "cache gradient producer lacks its exact cache input roles",
            ),
        )
        rows = get(snapshot, "input_artifact_identities", nothing)
        rows isa Vector && length(rows) == 1 || throw(
            _runner_producer_mismatch(
                "cache gradient must bind exactly one original input",
            ),
        )
        row = _runner_closed_object(
            only(rows),
            ("name", "contract_id", "media_type", "byte_count", "sha256"),
            "cache gradient original input",
        )
        row["name"] == "input" &&
        row["contract_id"] == _RUNNER_TENSORPACK_IDENTITY[1] &&
        row["media_type"] == _RUNNER_TENSORPACK_IDENTITY[2] || throw(
            _runner_producer_mismatch("cache gradient original input identity is invalid"),
        )
        _runner_byte_count(row["byte_count"], "original input byte count")
        _runner_sha256(row["sha256"], "original input digest")
        row
    else
        _runner_content_identity(_runner_producer_artifact(report.inputs, "input", "input"))
    end
    return input_identity
end

"""
The consumed gradients' authority (PROTOCOL-001 phase_isolation.apply_optimizer, snapshot_identity, freshness,
snapshot_consumers). The producer report binds exactly one gradient_snapshot_v1 whose every
bound identity equals this request, whose payload is this request's gradient_snapshot, and whose
parameters are this request's parameters; its generation is returned as the adopted authority.
"""
function _runner_gradient_authority(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    artifacts::Dict,
    versions;
    capture_preparation::Bool = false,
)
    report = _runner_decode_producer_report(
        artifacts["gradient_snapshot_report"],
        "gradient snapshot report",
    )
    snapshots, snapshot, generation = _runner_gradient_report_snapshot(report)
    # The gradients came from exactly these parameters and this payload (relocation only may differ).
    _runner_same_content(
        _runner_producer_artifact(report.inputs, "parameters", "input"),
        artifacts["parameters"].reference,
    ) || throw(_runner_producer_mismatch("gradients were produced from other parameters"))
    _runner_same_content(
        _runner_producer_artifact(report.outputs, "gradient_snapshot", "output"),
        artifacts["gradient_snapshot"].reference,
    ) || throw(
        _runner_producer_mismatch(
            "the consumed gradient snapshot is not the producer's output",
        ),
    )
    input_identity = _runner_gradient_original_input(report, snapshot, capture_preparation)
    target = _runner_producer_artifact(report.inputs, "target", "input")
    parameters =
        _runner_forward_parameters(configuration, artifacts["parameters"]; generation)
    inventory = try
        _runner_payload_inventory(artifacts["gradient_snapshot"])
    catch error
        error isa RunnerError && error.code === :snapshot_binding_failed || rethrow()
        throw(RunnerError(:invalid_input_encoding, "gradient snapshot: " * error.message))
    end
    expected = _runner_gradient_snapshot_record(;
        execution = _runner_request_execution_object(request),
        configuration_digest = _runner_request_configuration_digest(request),
        model = configuration.model_configuration,
        parameters,
        generation_id = generation,
        input_identity,
        target_identity = _runner_content_identity(target),
        producer = get(snapshot, "producer_identity", nothing),
        producer_verb = report.verb,
        payload_inventory = inventory,
        versions,
    )
    _canonical_json(expected) == _canonical_json(only(snapshots)) || throw(
        _runner_producer_mismatch(
            "the gradient snapshot does not bind this request's configuration, execution, parameters and payload",
        ),
    )
    return (;
        parameters,
        generation,
        input_sha256 = input_identity["sha256"],
        target_sha256 = target.sha256,
    )
end
