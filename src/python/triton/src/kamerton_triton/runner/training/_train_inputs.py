"""Complete initial or producer-authorized training state and reset history before device work."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
)
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.optimizer.state_persistence.state_artifact import OptimizerStateArtifact
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT

from kamerton_triton import engine
from kamerton_triton.optimizer import FreezeSelection, OptimizerStateArtifactPayloads
from kamerton_triton.tensorpack import TensorRecord

from .._ordinary_artifacts import read_authenticated_artifact, source_record
from .._ordinary_errors import ForwardRequestError, invalid
from .._state_inputs import (
    adopt_state,
    decode_initial_state,
)
from .._transaction_identity import source_transaction_identity
from ._train_admission import TRAIN_INPUT_FORMATS, TrainingAdmission


@dataclass(frozen=True, slots=True)
class TrainingInputs:
    """Original authenticated bytes and their exact initial-state authority, before upload."""

    payloads: Mapping[str, bytes]
    parameters: engine.EngineStateArtifact
    descriptor: OptimizerStateArtifact
    optimizer_payloads: OptimizerStateArtifactPayloads
    initialization: InitializationRecord
    ledger: NeuronResetGenerationLedger
    freeze_selection: FreezeSelection
    input_tensor: TensorRecord
    target: TensorRecord
    batch_identity: str
    update_count: int = 0


def authenticate_training_inputs(
    request: ParsedRequest, admission: TrainingAdmission, directory: Path
) -> TrainingInputs:
    """Authenticate every supplied original artifact and required join before device work."""

    references = {reference.name: reference for reference in request.inputs}
    formats = {
        **TRAIN_INPUT_FORMATS,
        **dict.fromkeys(("parameter_state_report", "last_reset_event"), PROTOCOL_FORMAT),
    }
    payloads = {
        name: read_authenticated_artifact(
            reference, directory, formats[name], configuration=admission.configuration
        )
        for name, reference in references.items()
    }
    return authenticate_training_material(
        request, admission, directory, payloads, (references["input"], references["target"])
    )


def authenticate_training_material(
    request: ParsedRequest,
    admission: TrainingAdmission,
    directory: Path,
    payloads: Mapping[str, bytes],
    source: tuple[RequestArtifactReference, RequestArtifactReference],
) -> TrainingInputs:
    """Join already-authenticated artifacts and one source pair before any native work.

    Train callers authenticate every pair first; only the private logical source roles are
    projected here. The original request/report references and their request hash stay unchanged.
    """

    references = {reference.name: reference for reference in request.inputs}
    configuration = admission.configuration
    input_reference, target_reference = (
        replace(reference, name=role)
        for reference, role in zip(source, ("input", "target"), strict=True)
    )
    input_tensor = source_record(configuration, input_reference, payloads[source[0].name])
    target = source_record(configuration, target_reference, payloads[source[1].name])
    state = decode_initial_state(request, configuration, payloads)
    state, count = adopt_state(request, configuration, directory, state, payloads)
    try:
        freeze = decode_freeze_selection_json(
            state.canonical.model_configuration,
            payloads["freeze_selection"],
            expected_byte_count=len(payloads["freeze_selection"]),
            expected_sha256=references["freeze_selection"].sha256,
        )
    except OptimizerError as error:
        raise invalid(str(error)) from error
    except CanonicalReferenceError as error:
        raise ForwardRequestError("io_or_format_error", 4, str(error)) from error
    return TrainingInputs(
        MappingProxyType(dict(payloads)),
        state.parameters,
        state.descriptor,
        state.optimizer_payloads,
        state.initialization,
        state.ledger,
        freeze,
        input_tensor,
        target,
        source_transaction_identity(input_reference, target_reference),
        count,
    )
