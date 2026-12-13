"""Small authenticated ordinary-request artifacts and structural host execution doubles."""

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import rfc8785
import torch
from kamerton_python_shared.runner.artifact_formats import (
    TENSORPACK_CONTRACT,
    TENSORPACK_MEDIA_TYPE,
)
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType, plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine import (
    GradientRegistry,
    ParameterRegistry,
    PredictionResult,
    _owned_tensor,
)
from kamerton_triton.engine.capability.capability_identity import (
    CAPABILITY_BACKEND_ID,
    CAPABILITY_DEVICE_ID,
    CAPABILITY_ENGINE_ID,
    CAPABILITY_PROVIDER_ID,
    CAPABILITY_TARGET_ID,
)
from kamerton_triton.engine.parameters.gradient_registry import _GradientRegistryCandidate
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.runner._ordinary_admission import FORWARD_CONTROL_ROLE, ForwardAdmission
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._ordinary_execution import _ForwardInputs
from kamerton_triton.runner._producer_identity import ProducerFacts
from kamerton_triton.runner.graph import ordinary_forward
from kamerton_triton.runner.graph._forward_sequence import FORWARD_CONTROL_SCHEMA
from kamerton_triton.tensorpack import TensorRecord, encode
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.random_number_generation.parameter_initialization_test_support import torch_engine_device


def put_artifact(directory: Path, name: str, records: tuple[TensorRecord, ...]) -> dict[str, str]:
    payload = encode(records, FORWARD_RESOURCE_BUDGET)
    path = f"{name}.tpk"
    (directory / path).write_bytes(payload)
    return {
        "name": name,
        "contract_id": TENSORPACK_CONTRACT,
        "media_type": TENSORPACK_MEDIA_TYPE,
        "path": path,
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def put_forward_control(directory: Path, count: object, **extra: object) -> dict[str, str]:
    """Write real authenticated control bytes, including explicitly planted invalid fields."""
    payload = rfc8785.dumps(
        cast(Any, {"schema": FORWARD_CONTROL_SCHEMA, "forward_count": count, **extra})
    )
    path = "forward-control.json"
    (directory / path).write_bytes(payload)
    return {
        "name": FORWARD_CONTROL_ROLE,
        "contract_id": "kamerton:engine_protocol:1.0",
        "media_type": "application/json",
        "path": path,
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def request_document(
    directory: Path,
    *,
    loss: LossIdentity | None = None,
    dtype: NumericDataType = NumericDataType.FP32,
    width: int | None = None,
) -> dict[str, object]:
    """Produce real current TensorPacks without running any GPU or model arithmetic."""

    configuration = admitted_graph_configuration(
        loss_identity=loss, compute_dtype=dtype, width=width
    )
    configuration_document = cast(dict[str, object], json.loads(configuration.serialize()))
    execution = cast(dict[str, object], configuration_document["execution_configuration"])
    execution.update(
        engine_id=CAPABILITY_ENGINE_ID,
        backend_id=CAPABILITY_BACKEND_ID,
        provider_id=CAPABILITY_PROVIDER_ID,
        target_id=CAPABILITY_TARGET_ID,
        device_id=CAPABILITY_DEVICE_ID,
    )
    records = tuple(
        TensorRecord(
            entry.name.canonical_name,
            ElementDataType.FP32,
            entry.shape.dimensions,
            struct.pack("<f", 1.0) * entry.shape.checked_element_count,
        )
        for entry in plan_parameter_shapes(configuration.model_configuration)
    )
    inputs = [
        put_artifact(directory, "parameters", records),
        put_artifact(
            directory,
            "input",
            (TensorRecord("input", ElementDataType.FP32, (2, 3), struct.pack("<f", 0.25) * 6),),
        ),
    ]
    output_names = ["output"]
    if loss is not None:
        target = (
            TensorRecord("target", ElementDataType.FP32, (2, 2), struct.pack("<f", 0.5) * 4)
            if loss is LossIdentity.MEAN_SQUARED_ERROR
            else TensorRecord("target", ElementDataType.UINT32, (2,), struct.pack("<II", 0, 1))
        )
        inputs.append(put_artifact(directory, "target", (target,)))
        output_names.append("loss")
    outputs = [
        {
            "name": name,
            "contract_id": TENSORPACK_CONTRACT,
            "media_type": TENSORPACK_MEDIA_TYPE,
            "path": f"outputs/{name}.tpk",
        }
        for name in output_names
    ]
    return {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": "ordinary-forward",
        "verb": "forward",
        "output_directory": "outputs",
        "requested_execution": dict(execution),
        "allow_substitution": False,
        "configuration": configuration_document,
        "inputs": inputs,
        "expected_outputs": outputs,
    }


def install_native_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> list[_ForwardInputs]:
    """Replace only the native execution boundary; this is not numerical evidence."""

    calls: list[_ForwardInputs] = []

    def execute(
        admission: ForwardAdmission, inputs: _ForwardInputs, batch_identity: str
    ) -> PredictionResult:
        assert batch_identity.startswith("forward_")
        calls.append(inputs)
        dtype = (
            torch.bfloat16
            if admission.configuration.execution_configuration.compute_data_type
            is NumericDataType.BF16
            else torch.float32
        )
        output = torch_backend.admit_contiguous_tensor(torch.full((2, 2), 0.25, dtype=dtype))
        loss = (
            None
            if inputs.target is None
            else torch_backend.admit_contiguous_tensor(torch.tensor(0.5, dtype=torch.float32))
        )
        return PredictionResult(output, loss)

    monkeypatch.setattr(ordinary_forward, "_execute_native", execute)
    return calls


def backward_document(
    directory: Path,
    *,
    loss: LossIdentity = LossIdentity.MEAN_SQUARED_ERROR,
    dtype: NumericDataType = NumericDataType.FP32,
) -> dict[str, object]:
    """A current graph-only backward request over the same real artifacts as forward."""

    document = request_document(directory, loss=loss, dtype=dtype)
    document.update(
        verb="backward",
        request_id="ordinary-backward",
        expected_outputs=[
            {
                "name": name,
                "contract_id": TENSORPACK_CONTRACT,
                "media_type": TENSORPACK_MEDIA_TYPE,
                "path": f"outputs/{name}.tpk",
            }
            for name in ("backward_output", "gradient_snapshot")
        ],
    )
    return document


def backward_report(document: dict[str, object], directory: Path) -> dict[str, object]:
    """Run the native backward route on one document and return its committed report."""

    ordinary_forward.execute_ordinary_backward(
        json.dumps(document).encode(), directory, directory / "outputs/report.json"
    )
    return cast(dict[str, object], json.loads((directory / "outputs/report.json").read_bytes()))


def install_backward_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[_ForwardInputs, str]]:
    """Replace the native backward and producer facts with marked host doubles, not evidence."""

    calls: list[tuple[_ForwardInputs, str]] = []

    def execute(
        admission: ForwardAdmission, inputs: _ForwardInputs, batch_identity: str
    ) -> SimpleNamespace:
        calls.append((inputs, batch_identity))
        configuration = admission.configuration
        plan = plan_parameter_shapes(configuration.model_configuration)
        views = tuple(
            torch_backend.admit_contiguous_tensor(torch.ones(item.shape.dimensions))
            for item in plan
        )
        anchor = torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))
        generation = inputs.parameter_artifact.parameter_generation_id
        parameters = ParameterRegistry._create(plan, views, generation, torch_engine_device(anchor))
        candidates = tuple(
            _GradientRegistryCandidate(
                item.name.canonical_name,
                torch_backend.admit_contiguous_tensor(torch.full(item.shape.dimensions, 0.25)),
            )
            for item in plan
        )
        scope = KernelExecutionScope(batch_identity, generation)
        sha = configuration.configuration_sha256
        gradients = GradientRegistry._create(parameters, candidates, views, sha, scope)
        compute = configuration.execution_configuration.compute_data_type
        dtype = torch.bfloat16 if compute is NumericDataType.BF16 else torch.float32
        shape = (inputs.input_tensor.shape[0], configuration.model_configuration.input_width)
        return SimpleNamespace(
            loss=torch_backend.admit_contiguous_tensor(torch.tensor(0.5, dtype=torch.float32)),
            input_gradient=torch_backend.admit_contiguous_tensor(
                torch.full(shape, 0.125, dtype=dtype)
            ),
            gradient_registry=gradients,
        )

    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(_owned_tensor, "contains_nonfinite_float", lambda _views: False)
    monkeypatch.setattr(ordinary_forward, "_execute_native_backward", execute)
    monkeypatch.setattr(
        ordinary_forward,
        "producer_facts",
        lambda: ProducerFacts(
            {"test_only_structural_boundary": True}, synthetic_producer_versions()
        ),
    )
    return calls
