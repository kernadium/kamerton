"""Bounded authenticated host artifacts for the ordinary no-cache forward route."""

import os
import re
import stat
import struct
from pathlib import Path

from kamerton_canonical.runner.protocol.protocol_records import read_authenticated_file
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT

from kamerton_triton import engine
from kamerton_triton.configuration import AdmittedConfiguration, LossIdentity
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import ResourceBudget, TensorRecord, read_tensor_pack

from ._artifact_budgets import ORDINARY_MAXIMUM_TENSOR_COUNT, artifact_budget, parameter_budget
from ._ordinary_errors import ForwardRequestError, invalid

# Implementation ceilings, not format or tolerance changes. Each artifact is bounded before read.
FORWARD_RESOURCE_BUDGET = ResourceBudget(
    64 * 1024 * 1024, ORDINARY_MAXIMUM_TENSOR_COUNT, 64 * 1024 * 1024
)
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)\Z", re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_FP32_EXPONENT_MASK = 0x7F80_0000


def require_source_extent(reference: RequestArtifactReference, expected: int) -> None:
    """Keep declaration/budget errors distinct from bounded artifact extent errors."""
    maximum = str(expected)
    declared = reference.byte_count
    if _DECIMAL.fullmatch(declared) is None or len(declared) > len(maximum):
        raise invalid("source declaration exceeds its model-derived resource budget")
    count = int(declared)
    if not 0 < count <= expected:
        raise invalid("source declaration exceeds its model-derived resource budget")
    if count != expected:
        raise ForwardRequestError(
            "io_or_format_error", 4, "source extent differs from its model-derived resource budget"
        )


def read_artifact(
    reference: RequestArtifactReference,
    request_directory: Path,
    *,
    budget: ResourceBudget = FORWARD_RESOURCE_BUDGET,
    configuration: AdmittedConfiguration | None = None,
) -> bytes:
    """Authenticate exact original bytes before any engine or source conversion call."""

    return read_authenticated_artifact(
        reference,
        request_directory,
        TENSORPACK_FORMAT,
        budget=budget,
        configuration=configuration,
    )


def read_authenticated_artifact(
    reference: RequestArtifactReference,
    request_directory: Path,
    expected: tuple[str, str],
    *,
    budget: ResourceBudget = FORWARD_RESOURCE_BUDGET,
    configuration: AdmittedConfiguration | None = None,
) -> bytes:
    """Read one explicitly selected existing artifact format with bounded exact authentication."""

    # JSON/report/ledger limits are independent of model tensor extents.
    if expected == TENSORPACK_FORMAT:
        selected = (
            budget if configuration is None else artifact_budget(configuration, reference.name)
        )
    else:
        selected = FORWARD_RESOURCE_BUDGET
    count = require_artifact_declaration(reference, expected, selected.maximum_file_bytes)
    if configuration is not None and reference.name in {
        "parameters",
        "optimizer_state_tensorpack",
        "gradient_snapshot",
    }:
        # The exact role/configuration, never the declared byte count, owns allocation.
        engine.require_known_capacity(
            selected.maximum_total_payload_bytes,
            engine.query_host_limit(),
            f"{reference.name} artifact transport",
        )
    try:
        return read_authenticated_file(request_directory / reference.path, count, reference.sha256)
    except OSError as error:
        raise ForwardRequestError("io_or_format_error", 4, str(error)) from error


def require_artifact_declaration(
    reference: RequestArtifactReference, expected: tuple[str, str], limit: int
) -> int:
    """Reuse canonical identity/decimal admission before any sum or payload read."""
    if (
        (reference.contract_id, reference.media_type) != expected
        or not reference.path
        or _DECIMAL.fullmatch(reference.byte_count) is None
        or _SHA256.fullmatch(reference.sha256) is None
    ):
        raise invalid("input artifact declaration is invalid")
    maximum = str(limit)
    if len(reference.byte_count) > len(maximum):
        raise invalid("forward input exceeds its implementation resource budget")
    count = int(reference.byte_count)
    if not 0 < count <= limit:
        raise invalid("forward input exceeds its implementation resource budget")
    return count


def validate_artifact_extent(
    reference: RequestArtifactReference,
    request_directory: Path,
    configuration: AdmittedConfiguration,
) -> int:
    """Metadata-only preflight; later bounded payload/SHA authentication stays mandatory."""
    budget = artifact_budget(configuration, reference.name)
    count = require_artifact_declaration(reference, TENSORPACK_FORMAT, budget.maximum_file_bytes)
    try:
        descriptor = os.open(
            request_directory / reference.path,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
        )
        with os.fdopen(descriptor, "rb") as source:
            metadata = os.fstat(source.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != count:
                raise OSError("input is not the declared regular file extent")
    except OSError as error:
        raise ForwardRequestError("io_or_format_error", 4, str(error)) from error
    return count


def source_record(
    configuration: AdmittedConfiguration, reference: RequestArtifactReference, payload: bytes
) -> TensorRecord:
    """Check the sole source record, its exact dtype/shape and finite/index domain."""

    records = read_tensor_pack(
        payload, reference.sha256, artifact_budget(configuration, reference.name)
    ).records
    workload = configuration.require_workload()
    model = configuration.model_configuration
    shape: tuple[int, ...] = (workload.batch_size, model.input_width)
    dtype = ElementDataType.FP32
    if reference.name == "target":
        if workload.loss_identity is LossIdentity.SOFTMAX_CROSS_ENTROPY:
            shape, dtype = (workload.batch_size,), ElementDataType.UINT32
        else:
            shape = (workload.batch_size, model.output_width)
    if len(records) != 1:
        raise invalid("forward source must contain exactly its named tensor")
    record = records[0]
    if (
        record.name != reference.name
        or record.shape != shape
        or record.element_data_type is not dtype
    ):
        raise invalid("forward source name, shape or dtype differs from its configured role")
    for (bits,) in struct.iter_unpack("<I", record.payload):
        if dtype is ElementDataType.FP32 and bits & _FP32_EXPONENT_MASK == _FP32_EXPONENT_MASK:
            raise ForwardRequestError("non_finite", 3, "source tensor contains NaN or infinity")
        if dtype is ElementDataType.UINT32 and bits >= model.output_width:
            raise invalid("class target exceeds output width")
    return record


def require_parameter_plan_budget(configuration: AdmittedConfiguration) -> None:
    """Bound parameter planning before descriptor/device allocation for a batch-free state verb."""

    parameter_budget(configuration)


def require_parameter_budget(configuration: AdmittedConfiguration) -> None:
    """Bound parameter planning and each graph tensor before descriptor/device allocation."""

    parameter_budget(configuration)
