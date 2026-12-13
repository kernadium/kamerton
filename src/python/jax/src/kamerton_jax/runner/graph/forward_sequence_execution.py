"""Authenticated sequence execution through the product's resident prediction owner."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.graph.forward_sequence import (
    FORWARD_CONTROL_ROLE,
    ForwardExecutionCallbacks,
    PreparedForwardRanges,
    normalized_forward_sequence_request,
    parse_forward_count,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT, TENSORPACK_FORMAT

from kamerton_jax import engine
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.data_type import TensorView

from .._artifact_budgets import parameter_budget
from .._ordinary_admission import OrdinaryAdmission
from .._ordinary_artifacts import read_artifact, require_input_capacity
from .._ordinary_errors import invalid
from .._ordinary_graph import authenticate_graph_inputs, bind_record, source_record
from .forward_sequence import admit_forward_sequence


def _prepare_forward_sequence(
    request: ParsedRequest, admission: OrdinaryAdmission, directory: Path, *, session: bool = False
) -> tuple[int, engine.ResidentPredictionOwner, tuple[TensorView, ...]]:
    """Authenticate all sources, load once and bind inputs inside the prediction lifetime."""
    sources = admit_forward_sequence(request, admission.configuration)
    require_input_capacity(request, admission.configuration)
    control = next(source for source in request.inputs if source.name == FORWARD_CONTROL_ROLE)
    payload = read_artifact(control, directory, PROTOCOL_FORMAT)
    try:
        count = parse_forward_count(payload, len(sources), session=session)
    except (ValueError, TypeError, UnicodeError, OverflowError) as error:
        raise invalid(str(error)) from error
    normalized = normalized_forward_sequence_request(request, sources)
    inputs = authenticate_graph_inputs(normalized, admission, directory)
    batches = [inputs.input_tensor]
    for source in sources[1:]:
        reference = replace(source, name="input")
        batches.append(
            source_record(
                admission.configuration,
                reference,
                read_artifact(
                    reference, directory, TENSORPACK_FORMAT, configuration=admission.configuration
                ),
            )
        )
    anchor = ordinary_runtime.create_device_anchor()
    parameters = engine.load_state(
        admission.configuration,
        BytesIO(inputs.parameters),
        inputs.parameter_artifact,
        anchor,
        resource_budget=parameter_budget(admission.configuration),
    ).parameters
    owner = engine.ResidentPredictionOwner(admission.configuration, parameters)
    try:
        owner.__enter__()
        prepared_inputs = tuple(bind_record(anchor, batch) for batch in batches)
    except BaseException:
        owner.close()
        raise
    return count, owner, prepared_inputs


class PreparedForwardSequence(PreparedForwardRanges[TensorView, TensorView]):
    """Prepare JAX-owned tensors and delegate only backend-free range controls."""

    def __init__(
        self,
        request: ParsedRequest,
        admission: OrdinaryAdmission,
        directory: Path,
        *,
        session: bool = False,
    ) -> None:
        count, self._owner, inputs = _prepare_forward_sequence(
            request, admission, directory, session=session
        )
        super().__init__(
            inputs,
            count,
            ForwardExecutionCallbacks(
                lambda batch, _ordinal: self._owner.predict(batch),
                lambda: self._owner.completed_forward_count,
                self._owner.close,
            ),
            session=session,
        )


def execute_forward_sequence(
    request: ParsedRequest, admission: OrdinaryAdmission, directory: Path
) -> TensorView:
    """Load once, cycle from input zero, finish every call, and retain only the final output."""
    with PreparedForwardSequence(request, admission, directory) as prepared:
        prepared.run(prepared.work_limit)
        return prepared.finish()
