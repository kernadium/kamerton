"""Artifact authentication, output serialization and report/error projection for graph routes."""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Protocol

from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ProtocolError,
    freeze_protocol_json_object,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.runner.record_projection import payload_output_reference
from kamerton_python_shared.runner.report_projection import ordinary_operation_report
from kamerton_python_shared.training.state_inputs import GraphInputReader

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationError,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine import (
    EngineStateLoadError,
    EngineStateLoadErrorCode,
)
from kamerton_triton.kernels import KernelError, KernelErrorCode
from kamerton_triton.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.tensorpack import TensorPackFormatError, TensorRecord, encode

from ._artifact_budgets import artifact_budget
from ._ordinary_admission import (
    ForwardAdmission,
    resolved_execution,
)
from ._ordinary_artifacts import (
    read_artifact,
    source_record,
)
from ._ordinary_errors import ForwardRequestError, invalid
from ._parameter_authority import parameter_authority


@dataclass(frozen=True, slots=True)
class _ForwardInputs:
    parameters: bytes
    parameter_artifact: engine.EngineStateArtifact
    input_tensor: TensorRecord
    target: TensorRecord | None


def _authenticate_inputs(
    request: ParsedRequest, admission: ForwardAdmission, directory: Path
) -> _ForwardInputs:
    reader = GraphInputReader[
        AdmittedConfiguration, engine.EngineStateArtifact, TensorRecord, _ForwardInputs
    ](
        partial(read_artifact, configuration=admission.configuration),
        source_record,
        engine.authenticate_graph_parameters,
        parameter_authority,
        _ForwardInputs,
    )
    return reader.read(request, admission.configuration, directory)


def _bind_record(anchor: TensorView, record: TensorRecord) -> TensorView:
    return forward_runtime.bind_source_record(
        anchor, record.shape, record.element_data_type, record.payload
    )


def output_record(
    name: str, view: TensorView, expected: tuple[tuple[int, ...], ElementDataType]
) -> TensorRecord:
    if type(view) is not TensorView:
        raise ValueError("native forward did not return a tensor")
    torch_backend.reauthenticate_view(view)
    descriptor = view.descriptor
    if (descriptor.shape_dimensions, descriptor.element_dtype) != expected:
        raise ValueError("native forward output does not match the requested record")
    epoch = torch_backend.mutation_version(view)
    dtype = descriptor.element_dtype
    mask = 0x7F80_0000 if dtype is ElementDataType.FP32 else 0x7F80
    payload = bytearray()
    for bits in torch_backend.iter_tensor_payload_bits(view):
        if bits & mask == mask:
            raise ForwardRequestError("non_finite", 3, "native output contains NaN or infinity")
        payload.extend(bits.to_bytes(dtype.byte_count, "little"))
    torch_backend.reauthenticate_view(view)
    if torch_backend.mutation_version(view) != epoch:
        raise RuntimeError("native output changed during artifact capture")
    return TensorRecord(name, dtype, descriptor.shape_dimensions, bytes(payload))


class BackwardRecords(Protocol):
    """The loss, input gradient and parameter gradients of one native graph backward."""

    @property
    def loss(self) -> TensorView: ...

    @property
    def input_gradient(self) -> TensorView: ...

    @property
    def gradient_registry(self) -> engine.GradientRegistry: ...


def backward_payloads(
    configuration: AdmittedConfiguration,
    result: BackwardRecords,
    source_generation: str,
    batch_identity: str,
) -> dict[str, bytes]:
    """Encode backward_output and gradient_snapshot for one bound graph transaction."""

    workload = configuration.require_workload(loss_required=True)
    model = configuration.model_configuration
    dtype = ElementDataType(configuration.execution_configuration.storage_data_type.value)
    gradients = result.gradient_registry
    plan = plan_parameter_shapes(model)
    if (
        gradients.configuration_sha256 != configuration.configuration_sha256
        or gradients.source_parameter_generation_id != source_generation
        or gradients.batch_identity != batch_identity
        or tuple(entry.name.canonical_name for entry in gradients)
        != tuple(entry.name.canonical_name for entry in plan)
    ):
        raise RuntimeError("native gradients are not bound to the incoming graph transaction")
    return {
        "backward_output": encode(
            (
                output_record("loss", result.loss, ((), ElementDataType.FP32)),
                output_record(
                    "input_gradient",
                    result.input_gradient,
                    ((workload.batch_size, model.input_width), dtype),
                ),
            ),
            artifact_budget(configuration, "backward_output"),
        ),
        "gradient_snapshot": encode(
            tuple(
                output_record(
                    expected.name.canonical_name,
                    actual.tensor_view,
                    (expected.shape.dimensions, ElementDataType.FP32),
                )
                for expected, actual in zip(plan, gradients, strict=True)
            ),
            artifact_budget(configuration, "gradient_snapshot"),
        ),
    }


def _report(
    request: ParsedRequest,
    outputs: tuple[RequestArtifactReference, ...],
    failure: ForwardRequestError | None,
) -> EngineReport:
    report = ordinary_operation_report(
        request, outputs, failure, PROTOCOL_CONTRACT, resolved_execution
    )
    if failure is not None and failure.reason_code is not None:
        return replace(
            report, error=ProtocolError(reason_code=failure.reason_code, message=str(failure))
        )
    return report


def _phase_snapshot_report(
    request: ParsedRequest,
    outputs: tuple[RequestArtifactReference, ...],
    snapshot: dict[str, object],
) -> EngineReport:
    """Report one completed graph phase whose provenance is that phase's single snapshot."""

    return replace(
        _report(request, outputs, None),
        provenance=freeze_protocol_json_object(
            {
                "snapshots": [snapshot],
                "train_steps": [],
                "selftest": None,
                "update_evidence": None,
                "source_state_configuration_sha256": None,
            }
        ),
    )


def classify_training_failure(error: Exception) -> ForwardRequestError:
    if (
        isinstance(error, engine.EngineStateDumpError)
        and error.code is engine.EngineStateDumpErrorCode.NONFINITE_VALUE
    ):
        return ForwardRequestError("non_finite", 3, str(error))
    if isinstance(error, OptimizerStateError):
        if error.code is OptimizerStateErrorCode.NONFINITE_VALUE:
            return ForwardRequestError("non_finite", 3, str(error))
        if error.code is OptimizerStateErrorCode.INVALID_ARTIFACT:
            return ForwardRequestError("io_or_format_error", 4, str(error))
        if error.code in (
            OptimizerStateErrorCode.INVALID_CONFIGURATION,
            OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED,
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            OptimizerStateErrorCode.INVALID_FREEZE_SELECTION,
            OptimizerStateErrorCode.UPDATE_COUNT_OVERFLOW,
        ):
            return invalid(str(error))
    return _classify(error)


def _classify(error: Exception) -> ForwardRequestError:
    if isinstance(error, ForwardRequestError):
        return error
    if (isinstance(error, engine.MaterializationCapacityError)) or (
        isinstance(error, EngineStateLoadError)
        and isinstance(error.__cause__, engine.MaterializationCapacityError)
    ):
        return ForwardRequestError("failed", 1, str(error), reason_code="allocation_failed")
    if isinstance(error, ConfigurationError):
        return invalid(str(error))
    if isinstance(error, KernelError) and error.code is KernelErrorCode.NONFINITE:
        return ForwardRequestError("non_finite", 3, str(error))
    if isinstance(error, EngineStateLoadError):
        return _state_failure(error)
    if isinstance(error, (OSError, TensorPackFormatError)):
        failure = ForwardRequestError("io_or_format_error", 4, str(error))
    else:
        failure = ForwardRequestError("failed", 1, str(error) or type(error).__name__)
    return failure


def _state_failure(error: EngineStateLoadError) -> ForwardRequestError:
    if error.code is EngineStateLoadErrorCode.NONFINITE_VALUE:
        return ForwardRequestError("non_finite", 3, str(error))
    if error.code is EngineStateLoadErrorCode.INVENTORY_MISMATCH:
        return invalid(str(error))
    if error.code in (
        EngineStateLoadErrorCode.INVALID_ARTIFACT,
        EngineStateLoadErrorCode.TENSORPACK_AUTHENTICATION_FAILED,
        EngineStateLoadErrorCode.PARAMETER_FINGERPRINT_MISMATCH,
    ):
        return ForwardRequestError("io_or_format_error", 4, str(error))
    return ForwardRequestError("failed", 1, str(error))


class OutputDestinations(Protocol):
    """An admission that pinned one destination per declared output, in declaration order."""

    @property
    def destinations(self) -> tuple[Path, ...]: ...


def _declared_artifacts(
    request: ParsedRequest, admission: OutputDestinations, payloads: dict[str, bytes]
) -> tuple[dict[Path, bytes], tuple[RequestArtifactReference, ...]]:
    """Bind each declared output's exact payload to its destination and output reference."""

    artifacts: dict[Path, bytes] = {}
    references: list[RequestArtifactReference] = []
    for declaration, destination in zip(
        request.expected_outputs, admission.destinations, strict=True
    ):
        payload = payloads[declaration.name]
        artifacts[destination] = payload
        references.append(payload_output_reference(declaration, payload, RequestArtifactReference))
    return artifacts, tuple(references)
