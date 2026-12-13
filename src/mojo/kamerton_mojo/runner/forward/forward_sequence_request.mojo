"""Bounded, distinct, contiguous weights-only forward-sequence inputs."""

from std.collections import Dict, List
from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.types import EngineRequest, ArtifactReference
from kamerton_mojo.runner.train.train_request import (
    MAXIMUM_CYCLIC_TRAIN_PAIRS,
    ordinal_text,
    require_protocol_json_artifact,
    step_ordinal,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.tensor_artifacts import _payload_bytes
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_json import (
    closed,
    field,
    text,
    canonical,
)
from kamerton_mojo.runner.request.request_parsing import _TokenCursor


# contract: PROTOCOL-001 bounds total completed passes; changing this ceiling
# changes ordinary admission, not any graph operation or rounding rule.
comptime _MAXIMUM_FORWARD_COUNT = 4096
# contract: protocol safety bound on cyclic session work count, never an allocation size.
comptime MAXIMUM_SEQUENCE_SESSION_COUNT = 2147483647
# derived: retain the existing ordinary input-list bound (4096-6)/2, as
# shared by the protocol's ordered train-pair grammar and forward-list grammar.
comptime _MAXIMUM_FORWARD_INPUTS = MAXIMUM_CYCLIC_TRAIN_PAIRS


@fieldwise_init
struct ForwardSequenceBound(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """Closed upper-bound domain on forward-sequence counts: one-shot vs session."""

    var _value: UInt8
    comptime one_shot = Self(0)
    comptime session = Self(1)

    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value

    def maximum(self) -> UInt64:
        if self == Self.session:
            return UInt64(MAXIMUM_SEQUENCE_SESSION_COUNT)
        return UInt64(_MAXIMUM_FORWARD_COUNT)


def is_forward_sequence(request: EngineRequest) -> Bool:
    for artifact in request.inputs():
        if (
            artifact.name() == "forward_sequence_control"
            or artifact.name().startswith("step_")
        ):
            return True
    return False


def forward_sequence_role(ordinal: Int) -> String:
    return "step_" + ordinal_text(ordinal) + "_input"


def forward_sequence_pass_identity(ordinal: Int) -> String:
    # One owner per invocation; request identity stays in the authenticated report.
    var digits = String(ordinal)
    if len(digits.as_bytes()) < 8:
        digits = String("0") * (8 - len(digits.as_bytes())) + digits
    return "forward_sequence_" + digits


def _sequence_tensor(reference: ArtifactReference) raises OperationFailure:
    if (
        reference.contract_id() != "kamerton:tensorpack:1.0"
        or reference.media_type() != "application/vnd.kamerton.tensorpack.v1"
    ):
        raise _usage("forward_sequence_tensor_contract_or_media_mismatch")


def _content_key(reference: ArtifactReference) -> String:
    # Length-prefixed: distinct (digest, byte count) pairs never share a key.
    var digest = reference.sha256()
    return String(digest.byte_length()) + ":" + digest + reference.byte_count()


def _append_sequence_input(
    mut identities: List[ArtifactReference],
    mut contents: Dict[String, Bool],
    reference: ArtifactReference,
) raises OperationFailure:
    var role = reference.name()
    if len(role.as_bytes()) != 19 or String(role[byte=14:]) != "input":
        raise _usage("invalid_forward_sequence_input_role")
    _ = step_ordinal(role)
    _sequence_tensor(reference)
    var content = _content_key(reference)
    if content in contents:
        raise _usage("forward_sequence_inputs_must_be_distinct")
    contents[content] = True
    identities.append(reference)


def _require_sequence_output(
    request: EngineRequest, configuration: ConfigurationRecord
) raises OperationFailure:
    if (
        configuration.has_optimizer_configuration()
        or configuration._workload.value().has_loss_identity()
        or len(request.expected_outputs()) != 1
        or request.expected_outputs()[0].name() != "output"
    ):
        raise _usage("forward_sequence_requires_weights_only_output")
    var output = request.expected_outputs()[0]
    if (
        output.contract_id() != "kamerton:tensorpack:1.0"
        or output.media_type() != "application/vnd.kamerton.tensorpack.v1"
    ):
        raise _usage("forward_sequence_output_format_mismatch")


def admit_forward_sequence(
    request: EngineRequest, configuration: ConfigurationRecord
) raises OperationFailure -> Int:
    var count = 0
    var parameters = False
    var control = False
    var producer = False
    var reset = False
    var identities = List[ArtifactReference]()
    var contents = Dict[String, Bool]()
    for reference in request.inputs():
        var role = reference.name()
        if role == "parameters":
            _sequence_tensor(reference)
            parameters = True
        elif (
            role == "forward_sequence_control"
            or role == "parameter_state_report"
            or role == "last_reset_event"
        ):
            require_protocol_json_artifact(
                reference, refusal="forward_sequence_authority_format_mismatch"
            )
            control = control or role == "forward_sequence_control"
            producer = producer or role == "parameter_state_report"
            reset = reset or role == "last_reset_event"
        else:
            _append_sequence_input(identities, contents, reference)
            count += 1
    # Contract: forward sequences share the 4096-artifact input budget; the
    # shared train-pair ceiling (4096-6)/2 also bounds the forward input list.
    if (
        not parameters
        or not control
        or count < 1
        or count > _MAXIMUM_FORWARD_INPUTS
        or reset
        and not producer
    ):
        raise _usage("forward_sequence_input_closure_mismatch")
    var roles = Dict[String, Bool]()
    for reference in identities:
        roles[reference.name()] = True
    for ordinal in range(count):
        if forward_sequence_role(ordinal) not in roles:
            raise _usage(
                "forward_sequence_ordinals_must_be_contiguous_from_zero"
            )
    _require_sequence_output(request, configuration)
    return count


def _parse_bounded_decimal(
    spelling: String,
    *,
    minimum: Int,
    maximum: Int,
    refusal_prefix: String,
) raises OperationFailure -> Int:
    if len(spelling.as_bytes()) == 0:
        raise _usage(refusal_prefix + "_count_invalid")
    var count = 0
    for byte in spelling.as_bytes():
        if byte < UInt8(ord("0")) or byte > UInt8(ord("9")):
            raise _usage(refusal_prefix + "_count_invalid")
        var digit = Int(byte - UInt8(ord("0")))
        if digit > maximum or count > (maximum - digit) // 10:
            raise _usage(refusal_prefix + "_count_outside_bounds")
        count = 10 * count + digit
    if count < minimum or count > maximum:
        raise _usage(refusal_prefix + "_count_outside_bounds")
    return count


def parse_sequence_control_count(
    bytes: List[UInt8],
    *,
    expected_schema: String,
    count_field: String,
    minimum: Int,
    maximum: Int,
    refusal_prefix: String,
) raises OperationFailure -> Int:
    """Parse one closed two-field canonical RFC 8785 sequence-control count."""
    try:
        var document = _json_value(bytes)
        closed(document, [String("schema"), count_field])
        if canonical(document) != bytes:
            raise _usage(refusal_prefix + "_not_canonical")
        if text(field(document, "schema")) != expected_schema:
            raise _usage(refusal_prefix + "_schema_mismatch")
        var cursor = _TokenCursor(field(document, count_field).tokens())
        var spelling: String
        try:
            spelling = cursor.take_number()
        except _:
            raise _usage(refusal_prefix + "_count_must_be_integer")
        if not cursor.at_end():
            raise _usage(refusal_prefix + "_count_outside_bounds")
        return _parse_bounded_decimal(
            spelling,
            minimum=minimum,
            maximum=maximum,
            refusal_prefix=refusal_prefix,
        )
    except error:
        if error.exit_code() == 2:
            raise error
        raise _usage("invalid_" + refusal_prefix)


def forward_sequence_count(
    inputs: List[RunnerInputPayload],
    length: Int,
    work_bound: ForwardSequenceBound,
) raises OperationFailure -> Int:
    var maximum = Int(work_bound.maximum())
    var bytes = _payload_bytes(inputs, "forward_sequence_control")
    try:
        return parse_sequence_control_count(
            bytes,
            expected_schema="kamerton.forward-sequence-control/v1",
            count_field="forward_count",
            minimum=length,
            maximum=maximum,
            refusal_prefix="forward_sequence_control",
        )
    except _:
        raise _usage("invalid_forward_sequence_control")
