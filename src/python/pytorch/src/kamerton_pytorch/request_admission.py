"""Shared request and artifact admission for native PyTorch operations."""

import hashlib
from collections.abc import Callable
from dataclasses import asdict
from io import BytesIO
from typing import Literal

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    parse_configuration,
    validate_configuration,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
)
from kamerton_canonical.tensorpack import (
    TensorPackResourceBudget,
    TensorRecord,
    read_tensorpack_stream,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT, TENSORPACK_FORMAT

type ReadSource = Callable[[RequestArtifactReference, int], bytes]


def read_pack(
    source: RequestArtifactReference, budget: TensorPackResourceBudget, read: ReadSource
) -> tuple[TensorRecord, ...]:
    if (source.contract_id, source.media_type) != TENSORPACK_FORMAT:
        raise ValueError(f"{source.name} must be a TensorPack")
    if source.byte_count != str(budget.maximum_file_byte_count):
        raise ValueError(f"{source.name} does not match the configured pack extent")
    extent = budget.maximum_file_byte_count
    with BytesIO(read(source, extent)) as stream:
        return read_tensorpack_stream(
            stream,
            expected_file_byte_count=extent,
            expected_sha256=source.sha256,
            resource_budget=budget,
        )


def admit_configuration(
    request: ParsedRequest, selected: RequestedExecution, verb: Literal["init", "forward", "train"]
) -> tuple[ConfigurationRecord, Literal["bf16", "fp32"]]:
    if (
        request.contract_id != PROTOCOL_CONTRACT
        or not request.request_id
        or request.verb != verb
        or request.allow_substitution
        or request.requested_execution != selected
        or not request.configuration_is_object
    ):
        raise ValueError(f"an exact {verb} request for the selected PyTorch route is required")
    config = validate_configuration(
        parse_configuration(
            request.configuration_json,
            expected_byte_count=len(request.configuration_json),
            expected_sha256=hashlib.sha256(request.configuration_json).hexdigest(),
        )
    )
    if asdict(config.execution_configuration) != asdict(selected):
        raise ValueError("configured and requested executions differ")
    mode: Literal["bf16", "fp32"]
    if selected.compute_dtype == "bf16":
        mode = "bf16"
    elif selected.compute_dtype == "fp32":
        mode = "fp32"
    else:
        raise ValueError("PyTorch requires FP32 or BF16 compute")
    if (
        selected.storage_dtype != mode
        or selected.master_dtype != "fp32"
        or selected.accumulation_dtype != "fp32"
    ):
        raise ValueError("PyTorch requires FP32 master weights and FP32 or BF16 compute")
    return config, mode
