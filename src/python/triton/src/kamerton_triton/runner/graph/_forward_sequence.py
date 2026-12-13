"""One ordinary forward request, one resident weights owner, and actual ordered work."""

from dataclasses import replace
from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.graph.forward_sequence import (
    FORWARD_CONTROL_SCHEMA,
    MAXIMUM_FORWARD_COUNT,
    ForwardExecutionCallbacks,
    PreparedForwardRanges,
    normalized_forward_sequence_request,
    parse_forward_count,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime
from kamerton_triton.data_type import TensorView
from kamerton_triton.tensorpack import TensorRecord

from .._ordinary_admission import (
    FORWARD_CONTROL_ROLE,
    ForwardAdmission,
    forward_sequence_sources,
)
from .._ordinary_artifacts import (
    read_artifact,
    read_authenticated_artifact,
    source_record,
    validate_artifact_extent,
)
from .._ordinary_errors import invalid
from .._ordinary_execution import _authenticate_inputs, _bind_record

__all__ = [
    "FORWARD_CONTROL_SCHEMA",
    "MAXIMUM_FORWARD_COUNT",
    "execute_forward_sequence",
    "forward_count",
]


def forward_count(
    request: ParsedRequest, directory: Path, length: int, *, session: bool = False
) -> int:
    """Authenticate and admit the closed control before reading any model/data bytes."""
    reference = next(source for source in request.inputs if source.name == FORWARD_CONTROL_ROLE)
    payload = read_authenticated_artifact(reference, directory, PROTOCOL_FORMAT)
    try:
        return parse_forward_count(payload, length, session=session)
    except (ValueError, TypeError, UnicodeError, OverflowError) as error:
        message = (
            str(error)
            if session
            else "forward control requires its schema and integer K <= N <= 4096"
        )
        raise invalid(message) from error


def _prepare_forward_sequence(
    request: ParsedRequest, admission: ForwardAdmission, directory: Path, *, session: bool = False
) -> tuple[int, engine.ResidentPredictionOwner, tuple[TensorView, ...]]:
    """Authenticate and load once; no target/loss or optimizer is loaded."""
    sources = forward_sequence_sources(request)
    count = forward_count(request, directory, len(sources), session=session)
    # The declared K inputs and weights are known ordinary host transport
    # extents before any numerical artifact is read; authentication is not skipped.
    declared_bytes = sum(
        validate_artifact_extent(
            replace(source, name="input") if source.name.startswith("step_") else source,
            directory,
            admission.configuration,
        )
        for source in request.inputs
        if source.name == "parameters" or source.name.startswith("step_")
    )
    engine.require_known_capacity(
        declared_bytes, engine.query_host_limit(), "ordinary forward input files"
    )
    normalized = normalized_forward_sequence_request(request, sources)
    authenticated = _authenticate_inputs(normalized, admission, directory)
    batches: list[TensorRecord] = [authenticated.input_tensor]
    for source in sources[1:]:
        normalized_source = replace(source, name="input")
        payload = read_artifact(normalized_source, directory, configuration=admission.configuration)
        batches.append(source_record(admission.configuration, normalized_source, payload))

    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    parameters = engine.load_state(
        admission.configuration, authenticated.parameters, authenticated.parameter_artifact, device
    ).parameters
    owner = engine.ResidentPredictionOwner(admission.configuration, parameters)
    prepared_inputs = tuple(_bind_record(anchor, batch) for batch in batches)
    return count, owner, prepared_inputs


class PreparedForwardSequence(PreparedForwardRanges[TensorView, engine.PredictionResult]):
    """Prepare Triton-owned tensors and delegate only backend-free range controls."""

    def __init__(
        self,
        request: ParsedRequest,
        admission: ForwardAdmission,
        directory: Path,
        *,
        session: bool = False,
    ) -> None:
        count, owner, inputs = _prepare_forward_sequence(
            request, admission, directory, session=session
        )
        super().__init__(
            inputs,
            count,
            ForwardExecutionCallbacks(
                lambda batch, ordinal: owner.predict(
                    batch, batch_identity=f"forward_{request.request_sha256}_{ordinal}"
                ),
                lambda: owner.completed_forward_count,
                # Torch/Triton owns no explicit close handle here. Releasing the callbacks and
                # input tuple drops the loaded tensors, as the ordinary one-shot path did.
                lambda: None,
            ),
            session=session,
        )


def execute_forward_sequence(
    request: ParsedRequest, admission: ForwardAdmission, directory: Path
) -> engine.PredictionResult:
    """Use the same prepared owner for the complete ordinary one-request prefix."""
    with PreparedForwardSequence(request, admission, directory) as prepared:
        prepared.run(prepared.work_limit)
        return prepared.finish()
