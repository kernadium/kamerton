"""Authenticated configurations and GPU observations for initialization tests."""

from __future__ import annotations

import hashlib
from unittest import SkipTest

import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.forward_runtime import TorchEngineDeviceOperations
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    NumericDataType,
    parse_configuration,
    serialize_configuration,
)
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import EngineDevice, ParameterRegistry

# Cross-language initialization golden for admitted_configuration() and seed 0. The bits are
# computed on the host before any device copy, so they hold for every device boundary.
CROSS_LANGUAGE_NAMES = (
    "input_projection.weight",
    "blocks.00000000.normalization_scale",
    "blocks.00000000.up_projection.weight",
    "blocks.00000000.gate_projection.weight",
    "blocks.00000000.down_projection.weight",
    "final_normalization.normalization_scale",
    "output_projection.weight",
    "output_projection.bias",
)
CROSS_LANGUAGE_BITS = {
    "input_projection.weight": (0xBE9E_2D6B,),
    "blocks.00000000.normalization_scale": (0x3F80_0000,),
    "blocks.00000000.up_projection.weight": (0xBF21_9F10,),
    "blocks.00000000.gate_projection.weight": (0x3F98_6B26,),
    "blocks.00000000.down_projection.weight": (0xBEAB_1EAB,),
    "final_normalization.normalization_scale": (0x3F80_0000,),
    "output_projection.weight": (0x3F7A_C237,),
    "output_projection.bias": (0x0000_0000,),
}
CROSS_LANGUAGE_GENERATION_ID = "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab"


def admitted_configuration(*, output_bias: bool = True) -> AdmittedConfiguration:
    """Return one authenticated tiny graph configuration for python_triton initialization."""

    model = ModelConfiguration(
        input_width=1,
        model_width=1,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        output_bias=output_bias,
        rms_epsilon=1.0e-6,
    )
    execution = ExecutionConfiguration(
        engine_id="triton",
        backend_id="torch_rocm",
        provider_id="project_triton",
        configuration_id="initialization_test",
        target_id="gfx1151",
        device_id="test_gpu",
        master_data_type=NumericDataType.FP32,
        compute_data_type=NumericDataType.FP32,
        accumulation_data_type=NumericDataType.FP32,
        storage_data_type=NumericDataType.FP32,
        materialization_permission="forbid",
    )
    payload = serialize_configuration(ConfigurationRecord(model, None, execution, None))
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def device_anchor(device: torch.device) -> TensorView:
    """Admit one live fp32 allocation as a device-selection anchor."""

    tensor = torch.empty((1,), dtype=torch.float32, device=device)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(1))


class ParameterDouble(dict[str, object]):
    """A name-indexed parameter double for private graph boundaries, on Torch operations."""

    device_operations = TorchEngineDeviceOperations()


def torch_engine_device(anchor: TensorView) -> EngineDevice:
    """Pair one test anchor with the runner's Torch implementation of the engine device port."""

    return EngineDevice(anchor, TorchEngineDeviceOperations())


def require_gpu_anchor() -> TensorView:
    """Return an executable ROCm/CUDA anchor or honestly skip device evidence."""

    if not torch.cuda.is_available():
        raise SkipTest("an executable Torch CUDA/ROCm device is required")
    return device_anchor(torch.device("cuda"))


def parameter_bits(registry: ParameterRegistry, name: str) -> tuple[int, ...]:
    """Read one test-only registry payload as exact unsigned fp32 words."""

    tensor = torch_backend.logical_tensor(registry[name].tensor_view)
    values = tensor.detach().reshape(-1).view(torch.uint32).cpu().tolist()
    return tuple(int(value) for value in values)
