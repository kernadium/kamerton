"""JAX-owned closed graph admission, source-domain checks and artifact capture."""

import hashlib
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Protocol

import numpy as np
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_canonical.tensorpack import TensorPackResourceBudget, encode_tensor_records
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT
from kamerton_python_shared.training.state_inputs import GraphInputReader

from kamerton_jax import engine
from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import (
    ConfigurationRecord,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine._configuration import require_graph_workload
from kamerton_jax.engine._materialization_capacity import require_host_capacity
from kamerton_jax.engine._tensor_record import output_record
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters
from kamerton_jax.tensorpack import TensorDType, TensorRecord, read_tensor_pack

from ._artifact_budgets import artifact_budget, parameter_budget
from ._ordinary_admission import (
    ORDINARY_BUDGET,
    OrdinaryAdmission,
    admit_configuration,
    admit_outputs,
)
from ._ordinary_artifacts import read_artifact, require_input_capacity
from ._ordinary_errors import OrdinaryRequestError, invalid, unsupported
from ._ordinary_publication import OrdinaryPublication
from ._parameter_authority import parameter_authority
from .graph.forward_sequence import admit_forward_sequence


@dataclass(frozen=True, slots=True)
class GraphInputs:
    parameters: bytes
    parameter_artifact: engine.EngineStateArtifact
    input_tensor: TensorRecord
    target: TensorRecord | None


def admit_graph(
    request: ParsedRequest, directory: Path, publication: OrdinaryPublication, verb: str
) -> OrdinaryAdmission:
    configuration = admit_configuration(request, verb)
    workload = require_graph_workload(configuration, loss_required=verb == "backward")
    names = tuple(item.name for item in request.inputs)
    if len(set(names)) != len(names):
        raise invalid("graph input roles must be unique")
    outputs = {item.name for item in request.expected_outputs}
    if "diagnostic_capture_selection" in names or "diagnostic_capture" in outputs:
        raise unsupported(f"{verb}.diagnostic_capture")
    if "forward_sequence_control" in names or any(name.startswith("step_") for name in names):
        admit_forward_sequence(request, configuration)
        return OrdinaryAdmission(
            configuration,
            admit_outputs(request, directory, publication, {"output": TENSORPACK_FORMAT}),
        )
    target_required = workload.loss_identity is not None
    mandatory = {"parameters", "input"} | ({"target"} if target_required else set())
    optional = {"parameter_state_report", "last_reset_event"} & set(names)
    if "last_reset_event" in optional and "parameter_state_report" not in optional:
        raise invalid("last_reset_event requires parameter_state_report")
    if set(names) != mandatory | optional:
        raise invalid("graph inputs differ from configured loss and parameter authority")
    formats = (
        {"backward_output": TENSORPACK_FORMAT, "gradient_snapshot": TENSORPACK_FORMAT}
        if verb == "backward"
        else {
            "output": TENSORPACK_FORMAT,
            **({"loss": TENSORPACK_FORMAT} if target_required else {}),
        }
    )
    if "activation_cache" in outputs and verb == "forward":
        formats["activation_cache"] = TENSORPACK_FORMAT
        cache = artifact_budget(configuration, "activation_cache")
        if (
            cache.maximum_file_byte_count > ORDINARY_BUDGET.maximum_file_byte_count
            or cache.maximum_total_payload_byte_count
            > ORDINARY_BUDGET.maximum_total_payload_byte_count
        ):
            raise invalid("native cache exceeds its independent serialization profile")
        require_host_capacity(cache.maximum_total_payload_byte_count, "ordinary native cache")
    model = configuration.model_configuration
    largest = workload.batch_size * max(
        model.input_width, model.model_width, model.intermediate_width, model.output_width
    )
    if largest * 4 > sys.maxsize:
        raise invalid("graph plan extent is not representable")
    require_host_capacity(largest * 4, "ordinary graph activation")
    return OrdinaryAdmission(configuration, admit_outputs(request, directory, publication, formats))


def tensor_records(
    payload: bytes, sha256: str, *, resource_budget: TensorPackResourceBudget = ORDINARY_BUDGET
) -> tuple[TensorRecord, ...]:
    return read_tensor_pack(
        BytesIO(payload),
        expected_file_byte_count=len(payload),
        expected_sha256=sha256,
        resource_budget=resource_budget,
    )


def source_record(
    configuration: ConfigurationRecord, reference: RequestArtifactReference, payload: bytes
) -> TensorRecord:
    workload = require_graph_workload(configuration, loss_required=False)
    model = configuration.model_configuration
    shape: tuple[int, ...] = (workload.batch_size, model.input_width)
    dtype = TensorDType.FP32
    if reference.name == "target":
        shape = (workload.batch_size, model.output_width)
        if workload.loss_identity == "softmax_cross_entropy":
            shape, dtype = (workload.batch_size,), TensorDType.UINT32
    records = tensor_records(
        payload, reference.sha256, resource_budget=artifact_budget(configuration, reference.name)
    )
    if len(records) != 1 or (records[0].name, records[0].shape, records[0].dtype) != (
        reference.name,
        shape,
        dtype,
    ):
        raise invalid("graph source name, shape or dtype differs from its configured role")
    record = records[0]
    values = np.frombuffer(record.payload, dtype="<f4" if dtype is TensorDType.FP32 else "<u4")
    if dtype is TensorDType.FP32 and not bool(np.isfinite(values).all()):
        raise OrdinaryRequestError("non_finite", 3, "graph source contains NaN or infinity")
    if dtype is TensorDType.UINT32 and bool((values >= model.output_width).any()):
        raise invalid("class target exceeds output width")
    return record


_graph_input_reader = GraphInputReader[
    ConfigurationRecord, engine.EngineStateArtifact, TensorRecord, GraphInputs
](
    lambda reference, directory: read_artifact(reference, directory, TENSORPACK_FORMAT),
    source_record,
    lambda configuration, payload, digest: authenticate_graph_parameters(
        configuration, payload, digest, parameter_budget(configuration)
    ),
    parameter_authority,
    GraphInputs,
    configured_read=lambda configuration, reference, directory: read_artifact(
        reference, directory, TENSORPACK_FORMAT, configuration=configuration
    ),
)


def authenticate_graph_inputs(
    request: ParsedRequest, admission: OrdinaryAdmission, directory: Path
) -> GraphInputs:
    require_input_capacity(request, admission.configuration)
    return _graph_input_reader.read(request, admission.configuration, directory)


def bind_record(anchor: TensorView, record: TensorRecord) -> TensorView:
    dtypes = {TensorDType.FP32: "<f4", TensorDType.UINT32: "<u4"}
    if record.dtype not in dtypes:
        raise invalid("graph source dtype cannot bind to native JAX storage")
    values = np.frombuffer(record.payload, dtype=dtypes[record.dtype]).reshape(record.shape)
    return jax_backend.admit_host_array_on_device(values, anchor)


class BackwardRecords(Protocol):
    @property
    def loss(self) -> TensorView: ...

    @property
    def input_gradient(self) -> TensorView: ...

    @property
    def gradient_registry(self) -> engine.GradientRegistry: ...


def backward_payloads(
    configuration: ConfigurationRecord,
    result: BackwardRecords,
    generation: str,
    batch_identity: str,
) -> dict[str, bytes]:
    workload = require_graph_workload(configuration, loss_required=True)
    model = configuration.model_configuration
    plan = plan_parameter_shapes(model)
    gradients = result.gradient_registry
    if (
        gradients.configuration_sha256
        != hashlib.sha256(serialize_configuration(configuration)).hexdigest()
        or gradients.source_parameter_generation_id != generation
        or gradients.batch_identity != batch_identity
        or tuple(item.name.canonical_name for item in gradients)
        != tuple(item.name.canonical_name for item in plan)
    ):
        raise RuntimeError("native gradients differ from their incoming graph transaction")
    dtype = ElementDataType(configuration.execution_configuration.storage_dtype)
    return {
        "backward_output": encode_tensor_records(
            (
                output_record("loss", result.loss, (), ElementDataType.FP32),
                output_record(
                    "input_gradient",
                    result.input_gradient,
                    (workload.batch_size, model.input_width),
                    dtype,
                ),
            ),
            artifact_budget(configuration, "backward_output"),
        ),
        "gradient_snapshot": encode_tensor_records(
            (
                output_record(
                    item.name.canonical_name,
                    gradient.tensor_view,
                    item.shape.dimensions,
                    ElementDataType.FP32,
                )
                for item, gradient in zip(plan, gradients, strict=True)
            ),
            parameter_budget(configuration),
        ),
    }
