"""Publish the native output and its ordinary protocol report together."""

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path

import torch
from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.record_identity import output_reference
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ProtocolError,
    ReportExitCode,
    ReportStatus,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorRecord,
    encode_tensor_records,
)
from kamerton_python_shared.data_type.artifact_budgets import record_budget

from .artifacts import request_relative
from .training_session import TrainingCapture


def open_publication(root: str, directory: Path, report_path: Path) -> OrdinaryArtifactTransaction:
    request_relative(root)
    return OrdinaryArtifactTransaction(root, directory, report_path)


def make_report(
    request: ParsedRequest,
    execution: RequestedExecution,
    outputs: tuple[RequestArtifactReference, ...] = (),
    error: Exception | None = None,
    *,
    steps: list[dict[str, object]] | None = None,
) -> EngineReport:
    status: ReportStatus
    code: ReportExitCode
    if error is None:
        status, code = "success", 0
    elif isinstance(error, FloatingPointError):
        status, code = "non_finite", 3
    elif isinstance(error, (OSError, TensorPackFormatError)):
        status, code = "io_or_format_error", 4
    elif isinstance(error, ValueError):
        status, code = "usage_or_configuration_error", 2
    else:
        status, code = "failed", 1
    return EngineReport(
        contract_id=request.contract_id,
        request_id=request.request_id,
        request_sha256=request.request_sha256,
        verb=request.verb,
        status=status,
        exit_code=code,
        requested_execution=request.requested_execution,
        resolved_execution=execution,
        inputs=request.inputs,
        outputs=outputs,
        refusal=None,
        error=None
        if error is None
        else ProtocolError(reason_code=status, message=str(error) or type(error).__name__),
        capabilities=None,
        provenance=freeze_protocol_json_object(
            {
                "snapshots": [],
                "train_steps": [] if steps is None else steps,
                "selftest": None,
                "update_evidence": None,
                "source_state_configuration_sha256": None,
            }
        ),
    )


def publish_forward(
    request: ParsedRequest,
    selected: RequestedExecution,
    directory: Path,
    transaction: OrdinaryArtifactTransaction,
    output: torch.Tensor,
) -> EngineReport:
    host = output.detach().cpu().contiguous()
    dtype = TensorDType.FP32 if selected.storage_dtype == "fp32" else TensorDType.BF16
    if host.dtype != (torch.float32 if dtype is TensorDType.FP32 else torch.bfloat16):
        raise RuntimeError("native output dtype differs from the selected storage dtype")
    if not torch.isfinite(host).all().item():
        raise FloatingPointError("native output contains non-finite values")
    shape = tuple(host.shape)
    budget = record_budget((("output", host.element_size(), shape),))
    record = TensorRecord(
        name="output", dtype=dtype, shape=shape, payload=host.view(torch.uint8).numpy().tobytes()
    )
    payload = encode_tensor_records((record,), budget)
    return publish_payloads(
        request,
        directory,
        transaction,
        {"output": payload},
        partial(make_report, request, selected),
    )


def publish_training(
    request: ParsedRequest,
    selected: RequestedExecution,
    directory: Path,
    transaction: OrdinaryArtifactTransaction,
    result: TrainingCapture,
) -> EngineReport:
    budget = record_budget(
        (item.name, item.dtype.byte_count, item.shape) for item in result.masters
    )
    payload = encode_tensor_records(result.masters, budget)
    return publish_payloads(
        request,
        directory,
        transaction,
        {"next_parameters": payload},
        partial(make_report, request, selected, steps=result.steps),
    )


def publish_payloads(
    request: ParsedRequest,
    directory: Path,
    transaction: OrdinaryArtifactTransaction,
    payloads: Mapping[str, bytes],
    report_for_outputs: Callable[[tuple[RequestArtifactReference, ...]], EngineReport],
) -> EngineReport:
    names = [item.name for item in request.expected_outputs]
    if set(names) != payloads.keys() or len(names) != len(payloads):
        raise ValueError("output roles differ from the declared artifacts")
    artifacts: dict[Path, bytes] = {}
    for item in request.expected_outputs:
        request_relative(item.path)
        destination = transaction.destination(item.path, directory)
        if destination in artifacts:
            raise ValueError("output artifacts must have distinct destinations")
        artifacts[destination] = payloads[item.name]
    report = report_for_outputs(
        tuple(output_reference(request, name, payloads[name]) for name in names)
    )
    transaction.publish(artifacts, serialize_report(report))
    return report
