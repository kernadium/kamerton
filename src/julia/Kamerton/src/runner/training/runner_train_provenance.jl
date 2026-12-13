# Contract: PROTOCOL-001 train_step_provenance.record_fields and transition_join.
const _RUNNER_TRAIN_STEP_FIELDS = (
    "step_ordinal",
    "input_artifact_identity",
    "target_artifact_identity",
    "loss",
    "incoming_parameter_generation_id",
    "outgoing_parameter_generation_id",
)

"""
Authenticate a train producer's step provenance against its exact input references and outer
update evidence: a complete contiguous inline chain for non-cyclic train, or the single final
step record aligned with `(after.update_count - before.update_count - 1) mod K` for cyclic
train (`train_sequence_control`). A non-train optimizer producer must carry no inline train
rows and still advances exactly once.
"""
function _runner_producer_step_count(report::_RunnerProducerReport, before, after)
    steps = report.provenance["train_steps"]
    if report.verb != "train"
        isempty(steps) ||
            throw(_runner_producer_malformed("a non-train report contains train steps"))
        return UInt64(1)
    end
    try
        cyclic = haskey(report.inputs, _RUNNER_TRAIN_CONTROL_ROLE)
        ordinals = _runner_require_train_provenance_inventory(report, steps, cyclic)
        return cyclic ?
               _runner_cyclic_producer_step_count(report, ordinals, steps, before, after) :
               _runner_contiguous_producer_step_count(
            report,
            ordinals,
            steps,
            before,
            after,
        )
    catch error
        error isa RunnerError && error.code === :invalid_producer_report && rethrow()
        error isa Union{RunnerError,ConfigurationError} || rethrow()
        throw(
            _runner_producer_malformed(
                "the train chain is not a closed authentic sequence: " *
                sprint(showerror, error),
            ),
        )
    end
end

function _runner_contiguous_producer_step_count(report, ordinals, steps, before, after)
    incoming = before["parameter_generation_id"]
    for (ordinal, value) in zip(ordinals, steps)
        step = _runner_closed_object(value, _RUNNER_TRAIN_STEP_FIELDS, "train step")
        step["step_ordinal"] == ordinal ||
            throw(_runner_producer_malformed("train step ordinals are not contiguous"))
        _runner_require_train_step_artifacts(report, step, ordinal)
        _runner_require_train_step_loss(step)
        incoming = _runner_require_train_step_generation(step, incoming)
    end
    incoming == after["parameter_generation_id"] || throw(
        _runner_producer_malformed(
            "the train chain does not end at its outgoing generation",
        ),
    )
    return UInt64(length(steps))
end

function _runner_require_cyclic_step_generations(step, before, after, executed::UInt64)
    incoming = step["incoming_parameter_generation_id"]
    outgoing = step["outgoing_parameter_generation_id"]
    incoming isa String &&
    _is_sha256(incoming) &&
    outgoing isa String &&
    _is_sha256(outgoing) &&
    outgoing == after["parameter_generation_id"] &&
    outgoing != incoming || throw(
        _runner_producer_malformed("cyclic train step generation transition is invalid"),
    )
    before_generation = before["parameter_generation_id"]
    matches_initial =
        executed == UInt64(1) ? incoming == before_generation :
        incoming != before_generation
    matches_initial || throw(
        _runner_producer_malformed(
            "cyclic train incoming generation disagrees with executed step count",
        ),
    )
    return nothing
end

function _runner_cyclic_producer_step_count(report, ordinals, steps, before, after)
    before_count = _runner_evidence_update_count(before["update_count"], "before")
    after_count = _runner_evidence_update_count(after["update_count"], "after")
    after_count > before_count ||
        throw(_runner_producer_malformed("cyclic train update_count must advance"))
    executed = after_count - before_count
    1 <= executed <= UInt64(_RUNNER_MAXIMUM_SESSION_SEQUENCE_COUNT) || throw(
        _runner_producer_malformed("cyclic train executed step count is out of bounds"),
    )
    expected_ordinal = ordinals[Int((executed-UInt64(1))%UInt64(length(ordinals)))+1]
    step = _runner_closed_object(only(steps), _RUNNER_TRAIN_STEP_FIELDS, "train step")
    step["step_ordinal"] == expected_ordinal || throw(
        _runner_producer_malformed(
            "cyclic train step_ordinal disagrees with executed update_count delta",
        ),
    )
    _runner_require_train_step_artifacts(report, step, expected_ordinal)
    _runner_require_train_step_loss(step)
    _runner_require_cyclic_step_generations(step, before, after, executed)
    return executed
end

function _runner_require_train_provenance_inventory(report, steps, cyclic::Bool)
    isempty(report.provenance["snapshots"]) && report.provenance["selftest"] === nothing ||
        throw(_runner_producer_malformed("a train report publishes non-train provenance"))
    ordinals = _runner_train_roles(values(report.inputs); session = cyclic)
    outputs = Dict(_RUNNER_TRAIN_OUTPUTS)
    Set(keys(report.outputs)) == Set(keys(outputs)) || throw(
        _runner_producer_malformed(
            "a train report must publish only four final-state artifacts",
        ),
    )
    for (name, reference) in report.outputs
        _runner_require_identity(reference, outputs[name], "train output $name")
    end
    expected_rows = cyclic ? 1 : length(ordinals)
    length(steps) == expected_rows || throw(
        _runner_producer_malformed("the train step count differs from its input pairs"),
    )
    return ordinals
end

function _runner_require_train_step_artifacts(report, step, ordinal)
    for role in ("input", "target")
        actual = _runner_closed_object(
            step["$(role)_artifact_identity"],
            ("name", "contract_id", "media_type", "byte_count", "sha256"),
            "train $role identity",
        )
        actual == _runner_content_identity(report.inputs["step_$(ordinal)_$role"]) || throw(
            _runner_producer_malformed("a train step does not bind its $role artifact"),
        )
    end
    return nothing
end

function _runner_require_train_step_loss(step)
    loss = step["loss"]
    loss isa Real &&
    !(loss isa Bool) &&
    isfinite(loss) &&
    Float64(Float32(loss)) == Float64(loss) || throw(
        _runner_producer_malformed("a train step loss is not a finite stored fp32 scalar"),
    )
    return nothing
end

function _runner_require_train_step_generation(step, incoming)
    outgoing = step["outgoing_parameter_generation_id"]
    step["incoming_parameter_generation_id"] == incoming &&
    outgoing isa String &&
    _is_sha256(outgoing) &&
    outgoing != incoming || throw(
        _runner_producer_malformed("a train step generation transition is discontinuous"),
    )
    return outgoing
end
