"""Authenticated parameter producer admission."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    ModelConfiguration,
)
from kamerton_mojo.engine import (
    InitializedEngine,
)
from kamerton_mojo.engine.state import (
    EngineStateArtifact,
    load_state,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
    _is_null,
    _parse_canonical_report,
)
from kamerton_mojo.runner.reset.reset_event_admission import (
    admit_reset_event,
    require_direct_reset_material,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.request.request_semantics import _same_execution
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    closed,
    digest,
    equal,
    field,
)
from kamerton_mojo.runner.tensor_artifacts import (
    _payload,
    _payload_reference,
)
from kamerton_mojo.runner.types import ArtifactReference
from kamerton_mojo.runner.parameter.parameter_producer_content import (
    reference_at,
    require_mapped_state_identity,
    content,
    _side,
    _validate_artifacts,
)
from kamerton_mojo.runner.parameter.parameter_producer_train_chain import (
    _train_step_count,
)


@fieldwise_init
struct AuthenticatedParameterProducer(Movable):
    var report: _ParsedReport
    var generation: String
    var update_count: Optional[UInt64]


def _admit_reset_parameter_producer(
    var report: _ParsedReport, inputs: List[RunnerInputPayload]
) raises OperationFailure -> AuthenticatedParameterProducer:
    if (
        not _is_null(field(report.provenance, "update_evidence"))
        or len(array(field(report.provenance, "snapshots"))) != 0
    ):
        raise _usage(
            "reset_parameter_producer_requires_null_update_and_empty_snapshots"
        )
    var event_payload = _payload(inputs, "last_reset_event")
    var current = event_payload.reference()
    var produced = reference_at(report.outputs, "neuron_reset_event")
    if (
        current.contract_id() != produced.contract_id()
        or current.media_type() != produced.media_type()
        or current.byte_count() != produced.byte_count()
        or current.sha256() != produced.sha256()
    ):
        raise _usage(
            "retained_reset_event_differs_from_parameter_producer_output"
        )
    var event = admit_reset_event(event_payload)
    if (
        event.action_identity_sha256() != report.request_sha256
        or event.initialization_event_identity_sha256()
        != reference_at(report.inputs, "initialization_record").sha256()
        or event.post_generation_ledger_sha256()
        != reference_at(report.outputs, "next_neuron_reset_ledger").sha256()
        or event.pre_parameter_generation_id()
        == event.post_parameter_generation_id()
    ):
        raise _usage(
            "reset_parameter_producer_does_not_bind_action_lineage_ledger_and_advance"
        )
    require_mapped_state_identity(
        _payload_reference(inputs, "parameters"),
        reference_at(report.outputs, "next_parameters"),
    )
    return AuthenticatedParameterProducer(
        report^, event.post_parameter_generation_id(), Optional[UInt64]()
    )


def _admit_updated_parameter_producer(
    var report: _ParsedReport, inputs: List[RunnerInputPayload]
) raises OperationFailure -> AuthenticatedParameterProducer:
    var update = field(report.provenance, "update_evidence")
    closed(update, ["before", "after", "freeze_selection_artifact_identity"])
    var before = field(update, "before")
    var after = field(update, "after")
    var before_count = _side(before, report.inputs, False)
    var after_count = _side(after, report.outputs, True)
    var before_generation = digest(field(before, "parameter_generation_id"))
    var after_generation = digest(field(after, "parameter_generation_id"))
    equal(
        field(update, "freeze_selection_artifact_identity"),
        content(reference_at(report.inputs, "freeze_selection")),
        "producer_freeze_authority",
    )
    var count = UInt64(1)
    if report.verb == "train":
        count = _train_step_count(
            report,
            before=before_generation,
            after=after_generation,
            before_count=before_count,
            after_count=after_count,
        )
    if (
        before_count > UInt64.MAX - count
        or after_count != before_count + count
        or after_generation == before_generation
    ):
        raise _usage(
            "invalid_parameter_producer_generation_or_count_transition"
        )
    require_mapped_state_identity(
        _payload_reference(inputs, "parameters"),
        reference_at(report.outputs, "next_parameters"),
    )
    return AuthenticatedParameterProducer(
        report^, after_generation, Optional[UInt64](after_count)
    )


def _reject_non_train_cyclic_control(
    verb: String, inputs: List[ArtifactReference]
) raises OperationFailure:
    if verb == "train":
        return
    for artifact in inputs:
        if artifact.name() == "train_sequence_control":
            raise _usage("train_sequence_control_requires_train_producer")


def admit_parameter_producer(
    inputs: List[RunnerInputPayload],
) raises OperationFailure -> AuthenticatedParameterProducer:
    """Caller authenticates every exact declared input before this current closed report decoder."""
    var payload = _payload(inputs, "parameter_state_report")
    var reference = payload.reference()
    if (
        reference.contract_id() != "kamerton:engine_protocol:1.0"
        or reference.media_type() != "application/json"
    ):
        raise _usage("invalid_parameter_producer_report_format")
    var report: _ParsedReport
    try:
        report = _parse_canonical_report(payload.bytes())
    except _:
        raise _io("invalid_current_parameter_producer_report")
    if (
        report.contract_id != "kamerton:engine_protocol:1.0"
        or not _is_lowercase_sha256(report.request_sha256)
    ):
        raise _io("invalid_parameter_producer_protocol_or_request_identity")
    if (
        report.exit_code != 0
        or report.status != "success"
        or not _is_null(report.refusal)
        or not _is_null(report.protocol_error)
        or not _is_null(report.capabilities)
    ):
        raise _usage(
            "parameter_authority_requires_successful_numerical_producer"
        )
    if not _same_execution(
        report.requested_execution, report.resolved_execution
    ):
        raise _usage("state_producer_execution_resolution_mismatch")
    if (
        report.verb != "apply-optimizer"
        and report.verb != "train-step"
        and report.verb != "train"
        and report.verb != "reset-neurons"
    ):
        raise _usage("unsupported_parameter_state_producer_verb")
    _validate_artifacts(report.inputs)
    _validate_artifacts(report.outputs)
    closed(
        report.provenance,
        [
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        ],
    )
    _ = array(field(report.provenance, "snapshots"))
    _ = digest(field(report.provenance, "source_state_configuration_sha256"))
    if (
        report.verb != "train"
        and len(array(field(report.provenance, "train_steps"))) != 0
    ) or not _is_null(field(report.provenance, "selftest")):
        raise _usage("invalid_single_update_producer_provenance")
    _reject_non_train_cyclic_control(report.verb, report.inputs)
    if report.verb == "reset-neurons":
        return _admit_reset_parameter_producer(report^, inputs)
    return _admit_updated_parameter_producer(report^, inputs)


def require_graph_reset_authority(
    authority: AuthenticatedParameterProducer,
    inputs: List[RunnerInputPayload],
    model: ModelConfiguration,
    engine: InitializedEngine,
) raises OperationFailure:
    var has_reset = False
    for index in range(len(inputs)):
        has_reset = (
            has_reset or inputs[index].reference().name() == "last_reset_event"
        )
    if (authority.report.verb == "reset-neurons") != has_reset:
        raise _usage(
            "graph_last_reset_event_required_exactly_for_reset_parameter_producer"
        )
    if has_reset:
        var event = admit_reset_event(_payload(inputs, "last_reset_event"))
        require_direct_reset_material(model, event, engine)


def adopt_parameter_generation(
    mut engine: InitializedEngine,
    parameters: RunnerInputPayload,
    generation: String,
) raises OperationFailure:
    """The independent current byte fingerprint stays separate from authoritative freshness metadata."""
    var reference = parameters.reference()
    var count: UInt64
    try:
        count = _positive_byte_count(reference.byte_count())
    except _:
        raise _io("invalid_parameter_generation_adoption_extent")
    try:
        var artifact = EngineStateArtifact(
            count,
            reference.sha256(),
            generation,
            engine.parameter_fingerprint_sha256(),
        )
        load_state(engine, parameters.bytes(), artifact)
    except _:
        raise _io("parameter_generation_adoption_failed")
