"""Host-only request, artifact, budget, and TensorPack codec helpers for python_iree runner."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from kamerton_canonical.runner.protocol.protocol_records import (
    ArtifactTransactionError,
    read_authenticated_file,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
    parse_request,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
    read_tensorpack_stream,
)
from kamerton_python_shared.data_type.artifact_budgets import (
    graph_record_layout,
    record_budget,
    require_parameter_extent,
)
from kamerton_python_shared.graph.forward_sequence import (
    FORWARD_CONTROL_ROLE,
    forward_sequence_sources,
)
from kamerton_python_shared.host_capacity import query_host_limit, require_host_capacity
from kamerton_python_shared.optimizer.state.inventory import eligible_blockwise_q8
from kamerton_python_shared.optimizer.state.persisted_values import cohort_product_count
from kamerton_python_shared.runner.artifact_formats import (
    INITIALIZATION_FORMAT,
    OPTIMIZER_STATE_FORMAT,
    PROTOCOL_CONTRACT,
    PROTOCOL_FORMAT,
    TENSORPACK_FORMAT,
)
from kamerton_python_shared.training.train_sequence import (
    FINAL_STATE_OUTPUTS,
    SHARED_TRAIN_INPUTS,
    TRAIN_CONTROL_ROLE,
    TrainSequenceRoles,
    admit_train_sequence_control,
    has_train_sequence_control,
    train_sequence_roles,
)
from numpy.typing import NDArray

from ..configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    parse_configuration,
    plan_parameter_shapes,
    validate_configuration,
)
from ..engine.execution_profiles import private_execution_profile, require_native_graph_profile
from .ordinary_report import GraphSourceFormatError, GraphSourceNonFiniteError
from .ordinary_route import GraphAdmissionError

_MAXIMUM_COHORT_COUNT = 1 << 30

_DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_BYTE_COUNT = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
_JSON_FORMATS: dict[str, tuple[str, str]] = {
    "initialization_input": PROTOCOL_FORMAT,
    "initialization_record": INITIALIZATION_FORMAT,
    "optimizer_state": OPTIMIZER_STATE_FORMAT,
    "initial_optimizer_state": OPTIMIZER_STATE_FORMAT,
    "next_optimizer_state": OPTIMIZER_STATE_FORMAT,
    "neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
    "initial_neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
    "next_neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
    "freeze_selection": PROTOCOL_FORMAT,
    "activation_cache_report": PROTOCOL_FORMAT,
    "parameter_state_report": PROTOCOL_FORMAT,
    "last_reset_event": PROTOCOL_FORMAT,
    "gradient_snapshot_report": PROTOCOL_FORMAT,
    "capability_evidence": PROTOCOL_FORMAT,
    FORWARD_CONTROL_ROLE: PROTOCOL_FORMAT,
    TRAIN_CONTROL_ROLE: PROTOCOL_FORMAT,
}


@dataclass(frozen=True, slots=True)
class AuthenticatedSource:
    """Verified input bytes bound to their exact protocol reference."""

    reference: RequestArtifactReference
    payload: bytes


@dataclass(frozen=True, slots=True)
class AdmittedRequest:
    """Validated protocol envelope and configuration before filesystem or runtime execution."""

    request: ParsedRequest
    configuration: ConfigurationRecord
    configuration_sha256: str


def _canonical_path(value: str, role: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or "\x00" in value
        or "\\" in value
        or path.is_absolute()
        or str(path) != value
        or any(part in (".", "..") for part in path.parts)
        or value == "."
    ):
        raise GraphAdmissionError(f"{role} must be a canonical request-relative path")
    return path


def _to_requested_execution(value: ExecutionConfiguration) -> RequestedExecution:
    return RequestedExecution(
        engine_id=value.engine_id,
        backend_id=value.backend_id,
        provider_id=value.provider_id,
        configuration_id=value.configuration_id,
        target_id=value.target_id,
        device_id=value.device_id,
        master_dtype=value.master_dtype,
        compute_dtype=value.compute_dtype,
        accumulation_dtype=value.accumulation_dtype,
        storage_dtype=value.storage_dtype,
        materialization_permission=value.materialization_permission,
    )


def _check_numeric_profile(value: ExecutionConfiguration) -> None:
    profile = private_execution_profile(value.compute_dtype)
    if (
        profile is None
        or value.master_dtype != "fp32"
        or value.accumulation_dtype != "fp32"
        or value.compute_dtype not in ("fp32", "bf16")
        or value.storage_dtype != value.compute_dtype
    ):
        raise GraphAdmissionError(
            "ordinary request differs from the private python_iree precision profile"
        )
    require_native_graph_profile(value.compute_dtype)


def admit_configuration(
    payload: bytes, verb: str, expected_execution: ExecutionConfiguration
) -> AdmittedRequest:
    """Join request envelope, configuration, and admitted private route."""
    request = parse_request(payload)
    if (
        request.contract_id != PROTOCOL_CONTRACT
        or request.verb != verb
        or not request.request_id
        or not request.configuration_is_object
        or request.allow_substitution
    ):
        raise GraphAdmissionError("request envelope differs from exact private execution")
    config_sha256 = hashlib.sha256(request.configuration_json).hexdigest()
    configuration = validate_configuration(
        parse_configuration(
            request.configuration_json,
            expected_byte_count=len(request.configuration_json),
            expected_sha256=config_sha256,
        )
    )
    execution = configuration.execution_configuration
    if request.requested_execution != _to_requested_execution(
        execution
    ) or request.requested_execution != _to_requested_execution(expected_execution):
        raise GraphAdmissionError("request, configuration, and private route expectation differ")
    _check_numeric_profile(execution)
    if hashlib.sha256(request.canonical_json).hexdigest() != request.request_sha256:
        raise GraphAdmissionError("parsed request identity changed")
    return AdmittedRequest(request, configuration, config_sha256)


def validate_artifact_declarations(request: ParsedRequest) -> None:
    """Verify relative paths, non-aliasing, and contract/media types for all IO declarations."""
    root = _canonical_path(request.output_directory, "output directory")
    input_names = [item.name for item in request.inputs]
    output_names = [item.name for item in request.expected_outputs]
    if len(set(input_names)) != len(input_names) or len(set(output_names)) != len(output_names):
        raise GraphAdmissionError("artifact role names must be unique")
    input_paths: set[PurePosixPath] = set()
    for reference in request.inputs:
        path = _canonical_path(reference.path, "input artifact")
        input_paths.add(path)
        if (
            _BYTE_COUNT.fullmatch(reference.byte_count) is None
            or _DIGEST.fullmatch(reference.sha256) is None
        ):
            raise GraphAdmissionError("input declaration has invalid byte_count or sha256")
        expected_fmt = _JSON_FORMATS.get(reference.name, TENSORPACK_FORMAT)
        if (reference.contract_id, reference.media_type) != expected_fmt:
            raise GraphAdmissionError(f"input artifact {reference.name!r} has wrong contract/type")
    output_paths: set[PurePosixPath] = set()
    for declaration in request.expected_outputs:
        path = _canonical_path(declaration.path, "output artifact")
        expected_out_fmt = _JSON_FORMATS.get(declaration.name, TENSORPACK_FORMAT)
        if (declaration.contract_id, declaration.media_type) != expected_out_fmt:
            raise GraphAdmissionError(
                f"output artifact {declaration.name!r} has wrong contract/type"
            )
        if (
            path == root
            or not path.is_relative_to(root)
            or path in output_paths
            or path in input_paths
        ):
            raise GraphAdmissionError("output declaration escapes or aliases another artifact path")
        output_paths.add(path)


def parameter_budget(configuration: ConfigurationRecord) -> TensorPackResourceBudget:
    """Bounded parameter TensorPack budget derived from the model parameter plan."""
    require_parameter_extent(configuration.model_configuration)
    return record_budget(
        (item.name.canonical_name, 4, item.shape.dimensions)
        for item in plan_parameter_shapes(configuration.model_configuration)
    )


def optimizer_state_budget(configuration: ConfigurationRecord) -> TensorPackResourceBudget:
    """Bounded optimizer-state TensorPack budget derived from model and optimizer layout."""
    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        raise GraphAdmissionError("optimizer state requires an explicit optimizer configuration")
    model = configuration.model_configuration
    require_parameter_extent(model)
    plan = plan_parameter_shapes(model)
    cohorts = cohort_product_count(model, _MAXIMUM_COHORT_COUNT)
    q8_enabled = optimizer.optimizer_variant == "hybrid_blockwise_adamw8bit"
    layout: list[tuple[str, int, tuple[int, ...]]] = [
        ("optimizer_state.update_count", 8, ()),
        ("optimizer_state.first_beta_product", 4, (cohorts,)),
        ("optimizer_state.second_beta_product", 4, (cohorts,)),
    ]
    for descriptor in plan:
        name = descriptor.name.canonical_name
        dims = descriptor.shape.dimensions
        if eligible_blockwise_q8(q8_enabled, descriptor):
            blocks = (descriptor.shape.checked_element_count + 255) // 256
            layout.extend(
                (
                    (f"{name}.first_moment.moment_code", 1, dims),
                    (f"{name}.first_moment.moment_scale", 4, (blocks,)),
                    (f"{name}.second_moment.moment_code", 1, dims),
                    (f"{name}.second_moment.moment_scale", 4, (blocks,)),
                )
            )
        else:
            layout.extend(
                (
                    (f"{name}.first_moment", 4, dims),
                    (f"{name}.second_moment", 4, dims),
                )
            )
    return record_budget(layout)


def activation_cache_budget(configuration: ConfigurationRecord) -> TensorPackResourceBudget:
    """Bounded activation-cache TensorPack budget derived from model, workload, and dtype."""
    workload = configuration.workload_configuration
    if workload is None:
        raise GraphAdmissionError("activation_cache requires an explicit workload")
    model = configuration.model_configuration
    batch = workload.batch_size
    byte_count = 2 if configuration.execution_configuration.storage_dtype == "bf16" else 4
    model_shape = (batch, model.model_width)
    intermediate_shape = (batch, model.intermediate_width)
    layout: list[tuple[str, int, tuple[int, ...]]] = [
        ("activation_cache.input", byte_count, (batch, model.input_width)),
        ("activation_cache.output_projection", byte_count, (batch, model.output_width)),
    ]
    for block_index in range(model.block_count):
        residual_name = (
            "activation_cache.residual_stream"
            if block_index == 0
            else f"activation_cache.blocks.{block_index - 1:08d}.next_residual_stream"
        )
        prefix = f"activation_cache.blocks.{block_index:08d}."
        layout.extend(
            (
                (residual_name, byte_count, model_shape),
                (prefix + "mean_square", 4, (batch,)),
                (prefix + "inverse_root_mean_square", 4, (batch,)),
                (prefix + "normalized", byte_count, model_shape),
                (prefix + "up_projection", byte_count, intermediate_shape),
                (prefix + "gate_projection", byte_count, intermediate_shape),
                (prefix + "gated_activation", byte_count, intermediate_shape),
            )
        )
    layout.extend(
        (
            (
                f"activation_cache.blocks.{model.block_count - 1:08d}.next_residual_stream",
                byte_count,
                model_shape,
            ),
            ("activation_cache.final_normalization.mean_square", 4, (batch,)),
            ("activation_cache.final_normalization.inverse_root_mean_square", 4, (batch,)),
            ("activation_cache.final_normalization", byte_count, model_shape),
        )
    )
    return record_budget(layout)


def artifact_budget(configuration: ConfigurationRecord, role: str) -> TensorPackResourceBudget:
    """Bounded TensorPack budget for one protocol artifact role."""
    normalized = role.removeprefix("initial_").removeprefix("next_")
    if normalized in {"parameters", "gradient_snapshot"}:
        return parameter_budget(configuration)
    if normalized == "optimizer_state_tensorpack":
        return optimizer_state_budget(configuration)
    if normalized == "activation_cache":
        return activation_cache_budget(configuration)
    workload = configuration.workload_configuration
    if workload is None:
        raise GraphAdmissionError("graph artifact requires an explicit workload")
    byte_count = 2 if configuration.execution_configuration.storage_dtype == "bf16" else 4
    return record_budget(
        graph_record_layout(
            configuration.model_configuration,
            workload.batch_size,
            workload.loss_identity,
            byte_count,
            normalized,
        )
    )


def read_authenticated_input(
    reference: RequestArtifactReference, directory: Path
) -> AuthenticatedSource:
    """Read and SHA-256-verify one declared input artifact under request directory."""
    try:
        payload = read_authenticated_file(
            directory / reference.path, int(reference.byte_count), reference.sha256
        )
    except (ArtifactTransactionError, OSError, ValueError) as error:
        raise GraphSourceFormatError(
            f"failed to authenticate input {reference.name!r}: {error}"
        ) from error
    return AuthenticatedSource(reference, payload)


def read_authenticated_artifacts(
    request: ParsedRequest,
    directory: Path,
    *,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, AuthenticatedSource]:
    """Read and SHA-256-verify declared input artifacts under request directory."""
    return {
        reference.name: read_authenticated_input(reference, directory)
        for reference in request.inputs
        if reference.name not in exclude
    }


def require_admitted_host_capacity(configuration: ConfigurationRecord) -> None:
    """Refuse models whose parameter payload exceeds the process host capacity bound."""
    try:
        budget = parameter_budget(configuration)
    except ValueError as error:
        raise GraphAdmissionError(str(error)) from error
    require_host_capacity(
        budget.maximum_total_payload_byte_count, "ordinary parameter plan", query_host_limit
    )


def admit_forward_sequence_request(
    request: ParsedRequest, configuration: ConfigurationRecord
) -> None:
    """Check forward_sequence_control preconditions matching PROTOCOL-001."""
    workload = configuration.workload_configuration
    if workload is None or workload.loss_identity is not None:
        raise GraphAdmissionError("forward sequence requires workload with null loss_identity")
    if configuration.optimizer_configuration is not None:
        raise GraphAdmissionError("forward sequence may not load an optimizer")
    if request.requested_execution.compute_dtype != "bf16":
        raise GraphAdmissionError("resident IREE forward sequence requires physical BF16")
    if {item.name for item in request.expected_outputs} != {"output"}:
        raise GraphAdmissionError("forward sequence requires expected_outputs == ('output',)")
    try:
        forward_sequence_sources(request)
    except ValueError as error:
        raise GraphAdmissionError(str(error)) from error


_LINEAGE_INPUTS = frozenset({"parameter_state_report", "last_reset_event"})


def _validate_non_train_roles(admitted: AdmittedRequest) -> None:
    request = admitted.request
    workload = admitted.configuration.workload_configuration
    if workload is None or workload.loss_identity is None:
        raise GraphAdmissionError(f"{request.verb} requires a workload with an explicit loss")
    inputs = {item.name for item in request.inputs}
    outputs = {item.name for item in request.expected_outputs}
    expected_out = set(FINAL_STATE_OUTPUTS)
    if request.verb == "apply-optimizer":
        optional = inputs & {"last_reset_event"}
        expected_in = set(SHARED_TRAIN_INPUTS) | {"gradient_snapshot", "gradient_snapshot_report"}
    else:
        optional = inputs & _LINEAGE_INPUTS
        expected_in = set(SHARED_TRAIN_INPUTS) | {"input", "target"}
        expected_out |= {"output", "backward_output", "gradient_snapshot"}
    if inputs != expected_in | optional or outputs != expected_out:
        raise GraphAdmissionError(f"{request.verb} artifact roles differ from PROTOCOL-001")


def admit_training_plan(
    admitted: AdmittedRequest,
    directory: Path,
    *,
    session_work_limit: int | None,
) -> tuple[TrainSequenceRoles | None, int]:
    """Validate training/apply roles and optional cyclic control before reading tensors."""
    request = admitted.request
    if request.verb != "train":
        if has_train_sequence_control(request):
            raise GraphAdmissionError("train_sequence_control is admitted only for session train")
        _validate_non_train_roles(admitted)
        return None, 1
    workload = admitted.configuration.workload_configuration
    if workload is None or workload.loss_identity is None:
        raise GraphAdmissionError("train requires a workload with an explicit loss")
    try:
        plan = train_sequence_roles(request, session_work_limit=session_work_limit)
    except ValueError as error:
        raise GraphAdmissionError(str(error)) from error
    try:
        step_count = admit_train_sequence_control(
            plan, lambda reference: read_authenticated_input(reference, directory).payload
        )
    except ValueError as error:
        raise GraphAdmissionError(str(error)) from error
    return plan, step_count


def decode_tensorpack_records(
    payload: bytes,
    budget: TensorPackResourceBudget,
    *,
    expected_file_byte_count: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[TensorRecord, ...]:
    """Decode one TensorPack payload through the canonical streaming reader under budget."""
    byte_count = len(payload) if expected_file_byte_count is None else expected_file_byte_count
    digest = hashlib.sha256(payload).hexdigest() if expected_sha256 is None else expected_sha256
    with BytesIO(payload) as stream:
        return read_tensorpack_stream(
            stream,
            expected_file_byte_count=byte_count,
            expected_sha256=digest,
            resource_budget=budget,
        )


def decode_tensorpack_map(
    payload: bytes, budget: TensorPackResourceBudget
) -> dict[str, TensorRecord]:
    """Decode one TensorPack payload under a bounded budget into a name map."""
    return {record.name: record for record in decode_tensorpack_records(payload, budget)}


def record_to_array(record: TensorRecord, *, check_finite: bool = True) -> NDArray[Any]:
    """Convert one TensorPack record to a NumPy array, refusing nonfinite float inputs."""
    if record.dtype is TensorDType.FP32:
        array: NDArray[Any] = (
            np.frombuffer(record.payload, dtype="<f4").copy().reshape(record.shape)
        )
        if check_finite and not bool(np.isfinite(array).all()):
            raise GraphSourceNonFiniteError(f"nonfinite fp32 input tensor: {record.name}")
        return array
    if record.dtype is TensorDType.BF16:
        words = np.frombuffer(record.payload, dtype="<u2").copy().reshape(record.shape)
        array = words.view(np.dtype("bfloat16"))
        if check_finite and not bool(np.isfinite(array.astype(np.float32)).all()):
            raise GraphSourceNonFiniteError(f"nonfinite bf16 input tensor: {record.name}")
        return array
    if record.dtype is TensorDType.UINT8:
        return np.frombuffer(record.payload, dtype=np.uint8).copy().reshape(record.shape)
    if record.dtype is TensorDType.UINT32:
        return np.frombuffer(record.payload, dtype="<u4").copy().reshape(record.shape)
    if record.dtype is TensorDType.UINT64:
        return np.frombuffer(record.payload, dtype="<u8").copy().reshape(record.shape)
    raise GraphSourceFormatError(f"unsupported tensorpack dtype for {record.name}: {record.dtype}")


def array_to_record(name: str, array: NDArray[Any], dtype: TensorDType) -> TensorRecord:
    """Convert one NumPy array into a canonical little-endian TensorRecord."""
    if dtype is TensorDType.BF16:
        raw = np.ascontiguousarray(array).view(np.uint16).astype("<u2", copy=False).tobytes("C")
    elif dtype is TensorDType.FP32:
        raw = np.ascontiguousarray(array, dtype="<f4").tobytes("C")
    elif dtype is TensorDType.UINT8:
        raw = np.ascontiguousarray(array, dtype=np.uint8).tobytes("C")
    elif dtype is TensorDType.UINT64:
        raw = np.ascontiguousarray(array, dtype="<u8").tobytes("C")
    else:
        raise ValueError(f"unsupported tensorpack output dtype for {name}: {dtype}")
    return TensorRecord(
        name=name,
        dtype=dtype,
        shape=tuple(int(dim) for dim in array.shape),
        payload=raw,
    )


def encode_records(records: Iterable[TensorRecord], budget: TensorPackResourceBudget) -> bytes:
    """Encode sorted TensorRecords under an explicit bounded budget."""
    ordered: Sequence[TensorRecord] = tuple(sorted(records, key=lambda item: item.name))
    return encode_tensor_records(ordered, budget)
