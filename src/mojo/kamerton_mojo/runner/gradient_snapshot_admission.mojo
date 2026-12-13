"""Actual existing gradient-report authority and full FP32 payload admission without graph execution."""

from std.collections import List
from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.runner.graph.graph_snapshot_admission import (
    _snapshot_shape,
)
from kamerton_mojo.runner.activation_cache.activation_cache_identity import (
    _same_content,
    _count,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_preparation import _capture
from kamerton_mojo.runner.graph.graph_snapshot import (
    encode_graph_snapshot,
    _json_value,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.parameter.parameter_producer_admission import (
    adopt_parameter_generation,
)
from kamerton_mojo.runner.parameter.parameter_producer_content import (
    content,
    reference_at,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
    _is_null,
    _parse_canonical_report,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.request.request_semantics import (
    _authenticate_inputs,
    _same_execution,
    _validate_generic_request,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    closed,
    digest,
    equal,
    field,
    single,
    text,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.tensor_artifacts import (
    _payload,
    _payload_bytes,
    _payload_reference,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    read_tensor_pack,
)


@fieldwise_init
struct AuthenticatedOptimizerGradients(Movable):
    var records: List[TensorRecord]
    var input: ArtifactReference
    var target: ArtifactReference
    var gradient_sha256: String
    var generation: String


def _require_gradient_producer_report(
    request: EngineRequest, report: _ParsedReport
) raises OperationFailure:
    if (
        report.contract_id != "kamerton:engine_protocol:1.0"
        or not _is_lowercase_sha256(report.request_sha256)
    ):
        raise _io("invalid_gradient_producer_protocol_or_request_digest")
    if (
        report.exit_code != 0
        or report.status != "success"
        or not _is_null(report.refusal)
        or not _is_null(report.protocol_error)
        or not _is_null(report.capabilities)
    ):
        raise _usage(
            "gradient_authority_requires_successful_numerical_producer"
        )
    if (
        report.verb != "backward"
        and report.verb != "backward-from-cache"
        and report.verb != "train-step"
    ):
        raise _usage("gradient_requires_backward_phase_producer")
    if not _same_execution(
        report.requested_execution, report.resolved_execution
    ) or not _same_execution(
        report.requested_execution, request.requested_execution()
    ):
        raise _usage("gradient_producer_execution_mismatch")


def _gradient_producer_snapshot(
    report: _ParsedReport, producer: MojoSnapshotProducerIdentity
) raises OperationFailure -> RunnerJsonValue:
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
    if report.verb != "train-step":
        for name in [
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        ]:
            if not _is_null(field(report.provenance, name)):
                raise _usage("ordinary_gradient_requires_graph_only_provenance")
        if len(array(field(report.provenance, "train_steps"))) != 0:
            raise _usage("ordinary_gradient_requires_empty_train_steps")
    var snapshot = single(field(report.provenance, "snapshots"))
    _snapshot_shape(snapshot)
    equal(
        field(snapshot, "producer_identity"),
        _json_value(producer.bytes()),
        "gradient_actual_producer",
    )
    return snapshot^


def _gradient_original_input(
    report: _ParsedReport, snapshot: RunnerJsonValue
) raises OperationFailure -> ArtifactReference:
    var input: ArtifactReference
    if report.verb == "backward-from-cache":
        # This existing snapshot carries the authenticated original input; no ambient original file is required.
        var original = single(field(snapshot, "input_artifact_identities"))
        closed(
            original,
            ["name", "contract_id", "media_type", "byte_count", "sha256"],
        )
        input = ArtifactReference(
            text(field(original, "name")),
            text(field(original, "contract_id")),
            text(field(original, "media_type")),
            "",
            text(field(original, "byte_count")),
            digest(field(original, "sha256")),
        )
    else:
        input = reference_at(report.inputs, "input")
    return input


@fieldwise_init
struct _GradientParameterAdmission(Movable):
    var engine: InitializedEngine
    var generation: String


def _gradient_parameter_admission(
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    snapshot: RunnerJsonValue,
) raises OperationFailure -> _GradientParameterAdmission:
    var engine = _capture(
        configuration.model_configuration(), _payload(inputs, "parameters")
    )
    var generation = digest(field(snapshot, "parameter_generation_id"))
    if engine.parameter_fingerprint_sha256() != digest(
        field(snapshot, "parameter_fingerprint_sha256")
    ):
        raise _usage("gradient_parameter_fingerprint_mismatch")
    adopt_parameter_generation(
        engine, _payload(inputs, "parameters"), generation
    )
    return _GradientParameterAdmission(engine^, generation)


def _gradient_producer_request(
    request: EngineRequest, report: _ParsedReport
) raises OperationFailure -> EngineRequest:
    var declarations = List[OutputDeclaration]()
    for artifact in report.outputs:
        declarations.append(
            OutputDeclaration(
                artifact.name(),
                artifact.contract_id(),
                artifact.media_type(),
                artifact.path(),
            )
        )
    var producer_request = EngineRequest(
        report.contract_id,
        report.request_id,
        report.verb,
        request.output_directory(),
        report.requested_execution,
        False,
        request.configuration(),
        report.inputs.copy(),
        declarations^,
        List[UInt8](),
    )
    return producer_request^


def _admit_gradient_records(
    bytes: List[UInt8],
    expected_sha256: String,
    budget: ResourceBudget,
) raises OperationFailure -> List[TensorRecord]:
    # Typed TensorPack failures remain I/O; numerical finiteness is checked separately before constructing the port.
    var admitted_records: List[TensorRecord]
    try:
        admitted_records = read_tensor_pack(
            bytes, expected_sha256, budget
        ).records()
    except _:
        raise _io("invalid_imported_gradient_tensorpack")
    for record_index in range(len(admitted_records)):
        var words = admitted_records[record_index].payload()
        for word in range(len(words) // 4):
            var bits = UInt32(0)
            for byte in range(4):
                bits |= UInt32(words[4 * word + byte]) << UInt32(8 * byte)
            if (bits & UInt32(0x7F800000)) == UInt32(0x7F800000):
                raise OperationFailure(3, False, "non_finite_imported_gradient")
    return admitted_records^


def admit_optimizer_gradients(
    request: EngineRequest,
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> AuthenticatedOptimizerGradients:
    try:
        _ = _authenticate_request_identity(request)
        _validate_generic_request(request)
    except _:
        raise _usage("invalid_optimizer_gradient_request")
    try:
        _authenticate_inputs(request, inputs)
    except _:
        raise _io("invalid_optimizer_gradient_input_snapshot")
    var report: _ParsedReport
    var report_bytes = _payload_bytes(inputs, "gradient_snapshot_report")
    try:
        report = _parse_canonical_report(report_bytes)
    except _:
        raise _io("invalid_current_gradient_producer_report")
    _require_gradient_producer_report(request, report)
    var snapshot = _gradient_producer_snapshot(report, producer)
    var payload = _payload(inputs, "gradient_snapshot")
    var reference = payload.reference()
    var produced = reference_at(report.outputs, "gradient_snapshot")
    if not _same_content(reference, produced) or not _same_content(
        _payload_reference(inputs, "parameters"),
        reference_at(report.inputs, "parameters"),
    ):
        raise _usage("gradient_producer_payload_or_parameter_content_differs")
    var input = _gradient_original_input(report, snapshot)
    var target = reference_at(report.inputs, "target")
    var parameters = _gradient_parameter_admission(
        configuration, inputs, snapshot
    )
    var producer_request = _gradient_producer_request(request, report)
    var bytes = payload.bytes()
    var budget = ResourceBudget(
        _count(reference),
        UInt32(parameters.engine.parameter_count()),
        _count(reference),
    )
    var expected = encode_graph_snapshot(
        producer_request,
        parameters.engine,
        False,
        input,
        Optional(target),
        produced,
        bytes,
        budget,
        producer,
        decisions,
    )
    equal(snapshot, expected, "gradient_snapshot_v1")
    var admitted_records = _admit_gradient_records(
        bytes, reference.sha256(), budget
    )
    return AuthenticatedOptimizerGradients(
        admitted_records^,
        input,
        target,
        reference.sha256(),
        parameters.generation,
    )
