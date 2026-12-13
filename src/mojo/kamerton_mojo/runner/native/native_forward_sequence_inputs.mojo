"""Authenticate/parse the bounded control before any other artifact or device."""

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_sequence_request import (
    ForwardSequenceBound,
    forward_sequence_count,
    is_forward_sequence,
)
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.native.native_paths import absolute_path
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.train.train_request import (
    require_protocol_json_artifact,
)
from kamerton_mojo.runner.train.train_sequence_control import (
    train_sequence_step_count,
    verify_train_session_allowance,
)
from kamerton_mojo.runner.types import ArtifactReference, EngineRequest


# derived: 4 KiB comfortably holds canonical JSON control objects while capping pre-admission file reads.
comptime _MAXIMUM_CONTROL_ARTIFACT_BYTES = UInt64(4096)


struct CapturedTrainSequenceControl(Movable):
    """Authenticated train_sequence_control payload paired with its parsed step_count."""

    var payload: RunnerInputPayload
    var step_count: Int

    def __init__(out self, var payload: RunnerInputPayload, step_count: Int):
        self.payload = payload^
        self.step_count = step_count

    def into_payload(deinit self) -> RunnerInputPayload:
        return self.payload^


def authenticate_control_artifact(
    reference: ArtifactReference,
    directory: String,
) raises OperationFailure -> RunnerInputPayload:
    """Read and authenticate one format-checked JSON control artifact before tensor or GPU I/O."""
    var count: UInt64
    try:
        count = _positive_byte_count(reference.byte_count())
    except _:
        raise _usage("invalid_native_input_byte_count")
    if count > _MAXIMUM_CONTROL_ARTIFACT_BYTES:
        raise _usage("sequence_control_byte_count_exceeds_bound")
    var bytes = read_file(absolute_path(directory, reference.path()), count)
    var digest: String
    try:
        digest = _sha256_hex(bytes)
    except _:
        raise _io("input_digest_mismatch")
    if UInt64(len(bytes)) != count or digest != reference.sha256():
        raise _io("input_digest_mismatch")
    return RunnerInputPayload(reference, bytes^)


def capture_forward_sequence_control(
    request: EngineRequest,
    directory: String,
    work_bound: ForwardSequenceBound,
) raises OperationFailure -> Optional[RunnerInputPayload]:
    if request.verb() != "forward" or not is_forward_sequence(request):
        return None
    var references = request.inputs()
    var declared_inputs = 0
    var controls = 0
    for reference in references:
        declared_inputs += Int(reference.name().startswith("step_"))
        controls += Int(reference.name() == "forward_sequence_control")
    if controls != 1 or declared_inputs < 1:
        raise _usage("forward_sequence_input_closure_mismatch")
    for reference in references:
        if reference.name() != "forward_sequence_control":
            continue
        require_protocol_json_artifact(
            reference, refusal="forward_sequence_authority_format_mismatch"
        )
        var control = authenticate_control_artifact(reference, directory)
        var inputs = List[RunnerInputPayload]()
        inputs.append(control.copy())
        # This pre-read content check is not the later complete role/config
        # admission. K is only a conservative declared count at this boundary.
        _ = forward_sequence_count(inputs, declared_inputs, work_bound)
        return Optional(control^)
    raise _usage("forward_sequence_input_closure_mismatch")


def capture_train_sequence_control(
    *,
    reference: ArtifactReference,
    directory: String,
    pair_count: Int,
    expected_work_limit: Int,
) raises OperationFailure -> CapturedTrainSequenceControl:
    """Authenticate and validate one admitted train_sequence_control before tensor or GPU I/O."""
    var control = authenticate_control_artifact(reference, directory)
    var inputs = List[RunnerInputPayload]()
    inputs.append(control.copy())
    var step_count = train_sequence_step_count(
        inputs=inputs, pair_count=pair_count
    )
    verify_train_session_allowance(
        step_count=step_count, work_limit=expected_work_limit
    )
    return CapturedTrainSequenceControl(control^, step_count)
