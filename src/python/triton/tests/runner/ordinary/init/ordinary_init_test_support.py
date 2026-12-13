"""Ordinary init inputs and explicit CPU storage doubles, never GPU execution evidence."""

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
import torch
from kamerton_python_shared.runner.artifact_formats import (
    INIT_GRAPH_OUTPUT_FORMATS,
    INIT_TRAINING_OUTPUT_FORMATS,
)

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.engine import _owned_tensor
from kamerton_triton.engine.capability.capability_identity import (
    CAPABILITY_BACKEND_ID,
    CAPABILITY_DEVICE_ID,
    CAPABILITY_ENGINE_ID,
    CAPABILITY_PROVIDER_ID,
    CAPABILITY_TARGET_ID,
)
from kamerton_triton.runner import _init_execution
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    optimizer_configuration,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
)


def init_document(
    directory: Path,
    *,
    variant: OptimizerVariant | None = None,
    dtype: NumericDataType = NumericDataType.FP32,
    seed_payload: bytes = b'{"parameter_seed":"0x0000000000000000"}',
) -> dict[str, object]:
    configuration = cast(dict[str, object], json.loads(admitted_configuration().serialize()))
    execution = cast(dict[str, object], configuration["execution_configuration"])
    execution.update(
        engine_id=CAPABILITY_ENGINE_ID,
        backend_id=CAPABILITY_BACKEND_ID,
        provider_id=CAPABILITY_PROVIDER_ID,
        target_id=CAPABILITY_TARGET_ID,
        device_id=CAPABILITY_DEVICE_ID,
        compute_dtype=dtype.value,
        storage_dtype=dtype.value,
    )
    if variant is not None:
        configuration["optimizer_configuration"] = json.loads(
            optimizer_configuration(variant).serialize()
        )["optimizer_configuration"]
    formats = INIT_GRAPH_OUTPUT_FORMATS if variant is None else INIT_TRAINING_OUTPUT_FORMATS
    (directory / "seed.json").write_bytes(seed_payload)
    return {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": "ordinary-init",
        "verb": "init",
        "output_directory": "outputs",
        "requested_execution": dict(execution),
        "allow_substitution": False,
        "configuration": configuration,
        "inputs": [
            {
                "name": "initialization_input",
                "contract_id": "kamerton:engine_protocol:1.0",
                "media_type": "application/json",
                "path": "seed.json",
                "byte_count": str(len(seed_payload)),
                "sha256": hashlib.sha256(seed_payload).hexdigest(),
            }
        ],
        "expected_outputs": [
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"outputs/{name}.bin",
            }
            for name, (contract, media) in formats.items()
        ],
    }


def install_init_host_boundary(monkeypatch: pytest.MonkeyPatch) -> FixedDeviceOperations:
    """Replace only device selection/storage operations; run real engine initialization."""

    operations = FixedDeviceOperations()
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(_owned_tensor, "contains_nonfinite_float", lambda _views: False)
    monkeypatch.setattr(
        forward_runtime,
        "create_device_anchor",
        lambda: torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32)),
    )
    monkeypatch.setattr(_init_execution, "TorchOptimizerDeviceOperations", lambda: operations)
    return operations
