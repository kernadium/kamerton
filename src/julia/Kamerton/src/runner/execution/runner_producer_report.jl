"""
A producer report consumed as authority (PROTOCOL-001 `parameter_generation_authority.producer_report`,
`snapshot_identity`, `phase_isolation.freshness`): the exact authenticated bytes of one current closed
successful EngineReport. Bytes that are not that report are an unreadable artifact (exit 4); a
well-formed report that does not bind the consuming request is an identity mismatch (exit 2).
"""

# Contract: the closed EngineReport and provenance members this runner itself publishes.
const _RUNNER_REPORT_FIELDS = (
    "contract_id",
    "request_id",
    "request_sha256",
    "verb",
    "status",
    "exit_code",
    "requested_execution",
    "resolved_execution",
    "inputs",
    "outputs",
    "refusal",
    "error",
    "capabilities",
    "provenance",
)
const _RUNNER_PROVENANCE_FIELDS = (
    "snapshots",
    "train_steps",
    "selftest",
    "update_evidence",
    "source_state_configuration_sha256",
)

struct _RunnerProducerReport
    verb::String
    request_sha256::String
    execution::Any
    inputs::Dict{String,RunnerArtifactReference}
    outputs::Dict{String,RunnerArtifactReference}
    provenance::Dict{String,Any}
end

_runner_producer_malformed(message::String) = RunnerError(:invalid_producer_report, message)
_runner_producer_mismatch(message::String) =
    RunnerError(:producer_binding_mismatch, message)

function _runner_report_artifacts(value, role::String)
    artifacts = Dict{String,RunnerArtifactReference}()
    for item in _runner_array(value, role)
        reference = _runner_report_artifact(item, role)
        haskey(artifacts, reference.name) &&
            throw(_runner_producer_malformed("$role binds one role twice"))
        artifacts[reference.name] = reference
    end
    return artifacts
end

"""Decode one authenticated producer report; anything but the closed successful report is exit 4."""
function _runner_decode_producer_report(artifact::RunnerArtifactPayload, role::String)
    bytes = _runner_bytes(artifact.bytes)
    try
        _check_runner_json_depth(bytes)
        document = _parse_json(bytes)
        _canonical_json(document) == bytes ||
            throw(_runner_producer_malformed("$role bytes are not canonical RFC 8785 JSON"))
        _validate_runner_json_domain(document)
        root = _runner_closed_object(document, _RUNNER_REPORT_FIELDS, role)
        root["contract_id"] == _RUNNER_PROTOCOL_CONTRACT_ID ||
            throw(_runner_producer_malformed("$role has another protocol contract"))
        _runner_string(root["request_id"], "$role request_id")
        request_sha256 = _runner_sha256(root["request_sha256"], "$role request_sha256")
        verb = _runner_string(root["verb"], "$role verb")
        _runner_require_closed_producer_success(root, role)
        _runner_require_resolved_producer_execution(root, role)
        provenance = _runner_closed_object(
            root["provenance"],
            _RUNNER_PROVENANCE_FIELDS,
            "$role provenance",
        )
        _runner_array(provenance["snapshots"], "$role snapshots")
        _runner_array(provenance["train_steps"], "$role train_steps")
        return _RunnerProducerReport(
            verb,
            request_sha256,
            root["requested_execution"],
            _runner_report_artifacts(root["inputs"], "$role inputs"),
            _runner_report_artifacts(root["outputs"], "$role outputs"),
            provenance,
        )
    catch error
        error isa RunnerError && error.code === :invalid_producer_report && rethrow()
        error isa Union{RunnerError,ConfigurationError} || rethrow()
        throw(
            _runner_producer_malformed(
                "$role is not a closed EngineReport: " * sprint(showerror, error),
            ),
        )
    end
end

function _runner_producer_artifact(
    artifacts::Dict{String,RunnerArtifactReference},
    role::String,
    side::String,
)
    haskey(artifacts, role) ||
        throw(_runner_producer_mismatch("producer report binds no $side $role"))
    return artifacts[role]
end

_runner_same_content(left::RunnerArtifactReference, right::RunnerArtifactReference) =
    _runner_content_identity(left) == _runner_content_identity(right)

# Contract: PROTOCOL-001 parameter_generation_authority.producer_report allowed optimizer-update producers.
const _RUNNER_STATE_PRODUCERS = ("apply-optimizer", "train-step", "train")
const _RUNNER_RESET_PRODUCER = "reset-neurons"
const _RUNNER_UPDATE_STATE_ROLES =
    ("parameters", "optimizer_state_tensorpack", "optimizer_state", "neuron_reset_ledger")
const _RUNNER_UPDATE_SIDE_FIELDS =
    (_RUNNER_UPDATE_STATE_ROLES..., "parameter_generation_id", "update_count")

function _runner_evidence_update_count(value, role::String)
    value isa String && occursin(r"^(?:0|[1-9][0-9]*)\z", value) || throw(
        _runner_producer_malformed(
            "$role update_count is not a canonical unsigned decimal",
        ),
    )
    count = tryparse(UInt64, value)
    count === nothing &&
        throw(_runner_producer_malformed("$role update_count overflows uint64"))
    return count
end

"""
The optimizer update's complete update evidence, validated against the report's own artifacts (PROTOCOL-001
update_evidence): closed before/after sides whose state identities are the report's inputs and
next_ outputs, one update of its own freeze selection, and a generation that advances. Returns `after`.
"""
function _runner_complete_update_evidence(report::_RunnerProducerReport)
    provenance = report.provenance
    source = provenance["source_state_configuration_sha256"]
    source isa String && _is_sha256(source) || throw(
        _runner_producer_malformed(
            "the optimizer update does not record its source state configuration",
        ),
    )
    evidence, before, after = try
        evidence = _runner_closed_object(
            provenance["update_evidence"],
            ("before", "after", "freeze_selection_artifact_identity"),
            "update evidence",
        )
        evidence,
        _runner_closed_object(
            evidence["before"],
            _RUNNER_UPDATE_SIDE_FIELDS,
            "update evidence before",
        ),
        _runner_closed_object(
            evidence["after"],
            _RUNNER_UPDATE_SIDE_FIELDS,
            "update evidence after",
        )
    catch error
        error isa RunnerError || rethrow()
        throw(
            _runner_producer_malformed(
                "the update evidence is not the closed PROTOCOL-001 object",
            ),
        )
    end
    identity(value) = value isa _JsonObject ? Dict{String,Any}(value.members) : nothing
    _runner_require_update_side_identities(report, before, after, identity)
    freeze = get(report.inputs, "freeze_selection", nothing)
    freeze !== nothing &&
    identity(evidence["freeze_selection_artifact_identity"]) ==
    _runner_content_identity(freeze) || throw(
        _runner_producer_malformed(
            "the update evidence does not bind the report's freeze selection",
        ),
    )
    before_count = _runner_evidence_update_count(before["update_count"], "before")
    count = _runner_producer_step_count(report, before, after)
    before_count <= typemax(UInt64) - count &&
    _runner_evidence_update_count(after["update_count"], "after") == before_count + count &&
    before["parameter_generation_id"] != after["parameter_generation_id"] || throw(
        _runner_producer_malformed(
            "the update evidence does not record its step count and a new generation",
        ),
    )
    return after
end

"""The authenticated `last_reset_event` input as native reset history, or `nothing` when absent."""
function _runner_last_reset_event(artifacts::Dict)
    haskey(artifacts, "last_reset_event") || return nothing
    artifact = artifacts["last_reset_event"]
    bytes = _runner_bytes(artifact.bytes)
    return _NativeResetHistory(
        _decode_reset_event(bytes),
        String(copy(bytes)),
        artifact.reference.sha256,
    )
end

"""
The generation a reset-neurons producer report yields (PROTOCOL-001 reset_producer): the already produced event,
supplied as `last_reset_event`, is exactly the report's neuron_reset_event output; it binds the report's
action, initialization lineage and next ledger, advances the generation, and yields its post generation.
The report carries no update evidence.
"""
function _runner_reset_producer_generation(report::_RunnerProducerReport, artifacts::Dict)
    report.provenance["update_evidence"] === nothing || throw(
        _runner_producer_malformed(
            "a reset-neurons report carries optimizer update evidence",
        ),
    )
    haskey(artifacts, "last_reset_event") || throw(
        _runner_producer_mismatch(
            "a reset-neurons parameter state report requires its produced event as last_reset_event",
        ),
    )
    produced = _runner_producer_artifact(report.outputs, "neuron_reset_event", "output")
    supplied = artifacts["last_reset_event"].reference
    (produced.contract_id, produced.media_type, produced.byte_count, produced.sha256) ==
    (supplied.contract_id, supplied.media_type, supplied.byte_count, supplied.sha256) ||
        throw(
            _runner_producer_mismatch(
                "last_reset_event is not the report's neuron_reset_event",
            ),
        )
    event = try
        _runner_last_reset_event(artifacts).event
    catch error
        error isa OptimizerError && error.code === :invalid_persisted_state || rethrow()
        throw(_runner_producer_malformed(sprint(showerror, error)))
    end
    _runner_require_reset_producer_transition(report, event)
    return event.post_parameter_generation_id
end

"""
The generation a consumer adopts from its `parameter_state_report` (PROTOCOL-001 graph_consumers, state_consumers,
producer_report, reset_producer), or `nothing` without one. The report is the closed successful
EngineReport of an optimizer update or a reset whose next_ outputs are, by content, this request's
parameters (a graph consumer) or its whole state (a state consumer: parameters, optimizer state and
payload, and ledger). An optimizer update yields only after.parameter_generation_id from complete update
evidence; a reset yields its event's post generation. Nothing is inferred from names or bytes, and an
invalid or stale report is refused, never taken as a bare capture.
"""
function _runner_state_producer_generation(artifacts::Dict; consumer::Symbol)
    haskey(artifacts, "parameter_state_report") || return nothing
    report = _runner_decode_producer_report(
        artifacts["parameter_state_report"],
        "parameter state report",
    )
    report.verb in (_RUNNER_STATE_PRODUCERS..., _RUNNER_RESET_PRODUCER) || throw(
        _runner_producer_mismatch(
            "a $(report.verb) report names no parameter state producer",
        ),
    )
    roles = consumer === :state ? _RUNNER_UPDATE_STATE_ROLES : ("parameters",)
    for role in roles
        produced = _runner_producer_artifact(report.outputs, "next_$role", "output")
        current = artifacts[role].reference
        (produced.contract_id, produced.media_type, produced.byte_count, produced.sha256) ==
        (current.contract_id, current.media_type, current.byte_count, current.sha256) ||
            throw(
                _runner_producer_mismatch(
                    "the $role differ from the producer's next_$role",
                ),
            )
    end
    report.verb == _RUNNER_RESET_PRODUCER &&
        return _runner_reset_producer_generation(report, artifacts)
    haskey(artifacts, "last_reset_event") &&
        consumer === :graph &&
        throw(
            _runner_producer_mismatch(
                "last_reset_event accompanies only a reset-neurons parameter state report",
            ),
        )
    return String(_runner_complete_update_evidence(report)["parameter_generation_id"])
end

function _runner_require_closed_producer_success(root, role)
    exit_code = root["exit_code"]
    root["status"] == "success" &&
    exit_code isa Integer &&
    !(exit_code isa Bool) &&
    exit_code == 0 &&
    root["refusal"] === nothing &&
    root["error"] === nothing &&
    root["capabilities"] === nothing ||
        throw(_runner_producer_malformed("$role is not one closed successful report"))
    return nothing
end

function _runner_require_resolved_producer_execution(root, role)
    requested = _runner_execution(root["requested_execution"])
    _same_runner_execution(requested, _runner_execution(root["resolved_execution"])) &&
    _canonical_json(root["requested_execution"]) ==
    _canonical_json(root["resolved_execution"]) || throw(
        _runner_producer_malformed("$role resolved another execution than it requested"),
    )
    return nothing
end

function _runner_require_update_side_identities(report, before, after, identity)
    for (side, artifacts, prefix) in
        ((before, report.inputs, ""), (after, report.outputs, "next_"))
        for role in _RUNNER_UPDATE_STATE_ROLES
            artifact = get(artifacts, prefix * role, nothing)
            artifact !== nothing &&
            identity(side[role]) == _runner_content_identity(artifact) || throw(
                _runner_producer_malformed(
                    "the update evidence does not bind the report's $(prefix)$role",
                ),
            )
        end
        side["parameter_generation_id"] isa String &&
        _is_sha256(side["parameter_generation_id"]) || throw(
            _runner_producer_malformed(
                "an update evidence generation is not a SHA-256 identity",
            ),
        )
    end
    return nothing
end

function _runner_require_reset_producer_transition(report, event)
    ledger = _runner_producer_artifact(report.outputs, "next_neuron_reset_ledger", "output")
    record = _runner_producer_artifact(report.inputs, "initialization_record", "input")
    event.post_generation_ledger_sha256 == ledger.sha256 &&
    event.initialization_event_identity_sha256 == record.sha256 &&
    event.action_identity_sha256 == report.request_sha256 &&
    event.pre_parameter_generation_id != event.post_parameter_generation_id || throw(
        _runner_producer_mismatch(
            "the reset event does not bind the report's action, lineage, next ledger and generation advance",
        ),
    )
    return nothing
end
