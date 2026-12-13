"""Byte-equivalence checks for Triton's torch interoperability adapters.

The manual-core firewall admits ``torch`` only in ``_internal/torch_backend.py`` and
``_internal/capability_runtime.py``. Forward source binding, optimizer state transfer, diagnostic
capture and producer runtime identity reach torch only through those adapters. Independent
test operations supply expected bytes, including NaN payloads, signed zero, subnormals
and infinities.
"""

from __future__ import annotations

import inspect
import struct
from typing import Final

import pytest
import torch

from kamerton_triton._internal import capability_runtime, forward_runtime, torch_backend
from kamerton_triton._internal.forward_runtime import TorchEngineDeviceOperations
from kamerton_triton._internal.optimizer_device_adapter import (
    _bind_payload_bytes,
    _payload_bytes,
)
from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine import EngineDeviceOperations
from kamerton_triton.optimizer.ports import DownloadStateViewRequest, UploadStateViewRequest
from kamerton_triton.runner.diagnostic_snapshot import _capture_series

# NaN with payload, negative zero, smallest subnormal, largest finite, negative infinity, one.
_BINARY32_WORDS: Final = (
    0x7FC0_0001,
    0x8000_0000,
    0x0000_0001,
    0x7F7F_FFFF,
    0xFF80_0000,
    0x3F80_0000,
)
# The same edge classes in bfloat16: NaN payload, -0, subnormal, max finite, -inf, one.
_BFLOAT16_WORDS: Final = (0x7FC1, 0x8000, 0x0001, 0x7F7F, 0xFF80, 0x3F80)
# Diagnostic series admit finite values only: -0, smallest subnormal, largest finite, smallest
# normal, one and a negative normal value, in each storage format.
_TORCH_DTYPES: Final = {
    ElementDataType.FP32: torch.float32,
    ElementDataType.BF16: torch.bfloat16,
    ElementDataType.UINT8: torch.uint8,
    ElementDataType.UINT32: torch.uint32,
}


# The engine-owned device port, exactly: every operation the engine borrows from its adapter.
_ENGINE_DEVICE_OPERATIONS: Final = (
    "admit_contiguous_tensor",
    "bind_fp32_payload_bytes",
    "bind_fp32_scalar",
    "has_executable_gpu_device",
    "iter_tensor_payload_bits",
    "mutation_version",
    "reauthenticate_view",
    "requires_grad",
    "same_device",
    "transpose_rank_two",
)


def _host_anchor() -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))


def _host_view(dtype: ElementDataType, payload: bytes) -> TensorView:
    host = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    return torch_backend.admit_contiguous_tensor(host.view(_TORCH_DTYPES[dtype]).reshape(2, 3))


def _bytes_of(tensor: torch.Tensor) -> bytes:
    return bytes(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())


class WhenStorageBytesCrossTheTorchBoundary:
    @pytest.mark.parametrize(
        ("dtype", "payload"),
        (
            pytest.param(ElementDataType.FP32, struct.pack("<6I", *_BINARY32_WORDS), id="fp32"),
            pytest.param(ElementDataType.BF16, struct.pack("<6H", *_BFLOAT16_WORDS), id="bf16"),
            pytest.param(ElementDataType.UINT8, bytes(range(250, 256)), id="uint8"),
            pytest.param(
                ElementDataType.UINT32, struct.pack("<6I", 0, 1, 2, 3, 2**32 - 1, 7), id="uint32"
            ),
        ),
    )
    def should_copy_exact_bytes_when_the_adapter_binds_a_payload(
        self, dtype: ElementDataType, payload: bytes
    ) -> None:
        # Given: one exact payload of edge bit patterns and a host storage anchor
        anchor = _host_anchor()

        # When: the generic adapter binds it into fresh storage of the declared dtype
        result = torch_backend.bind_payload_bytes(anchor, (2, 3), dtype, payload)

        # Then: storage holds the identical bytes with the declared dtype and shape
        assert result.dtype is _TORCH_DTYPES[dtype] and tuple(result.shape) == (2, 3)
        assert _bytes_of(result) == payload

    def should_match_a_direct_float32_copy_when_fp32_parameters_are_bound(self) -> None:
        # Given: fp32 parameter words and a frombuffer/view/copy sequence as the oracle
        payload = struct.pack("<6I", *_BINARY32_WORDS)
        host_bits = torch.frombuffer(bytearray(payload), dtype=torch.uint32)
        oracle = torch.empty((2, 3), dtype=torch.float32)
        oracle.copy_(host_bits.view(torch.float32).reshape(2, 3))

        # When: the parameter binding delegates its copy to the generic byte binding
        bound = torch_backend.bind_fp32_payload_bytes(_host_anchor(), (2, 3), payload)

        # Then: every word, including the NaN payload and signed zero, is bit-identical
        assert _bytes_of(bound) == _bytes_of(oracle) == payload

    @pytest.mark.parametrize(
        ("dtype", "payload"),
        (
            pytest.param(ElementDataType.FP32, struct.pack("<6I", *_BINARY32_WORDS), id="fp32"),
            pytest.param(ElementDataType.BF16, struct.pack("<6H", *_BFLOAT16_WORDS), id="bf16"),
            pytest.param(ElementDataType.UINT8, bytes(range(250, 256)), id="uint8"),
        ),
    )
    def should_round_trip_optimizer_state_bytes_when_uploaded_and_downloaded(
        self, dtype: ElementDataType, payload: bytes
    ) -> None:
        # Given: one admitted upload and a uint8-reinterpretation download as the oracle
        shape = TensorShape((2, 3))
        upload = UploadStateViewRequest(
            device_anchor=_host_anchor(),
            payload=payload,
            shape=shape,
            byte_extent=len(payload),
            element_dtype=dtype,
            purpose="optimizer_state_checkpoint",
        )

        # When: the adapter binds the upload and serializes a download of the same storage
        view = torch_backend.admit_contiguous_tensor(_bind_payload_bytes(upload))
        downloaded = _payload_bytes(
            DownloadStateViewRequest(
                tensor_view=view,
                shape=shape,
                byte_extent=len(payload),
                element_dtype=dtype,
                purpose="optimizer_state_checkpoint",
            )
        )

        # Then: both directions preserve every byte
        storage = torch_backend.unsigned_storage_view(torch_backend.logical_tensor(view), dtype)
        assert downloaded == payload == _bytes_of(storage)


class WhenDiagnosticsWidenDeviceWords:
    @pytest.mark.parametrize(
        ("dtype", "payload"),
        (
            pytest.param(
                ElementDataType.FP32,
                struct.pack(
                    "<6I", 0x8000_0000, 1, 0x7F7F_FFFF, 0x0080_0000, 0x3F80_0000, 0xC0A0_0000
                ),
                id="fp32",
            ),
            pytest.param(
                ElementDataType.BF16,
                struct.pack("<6H", 0x8000, 1, 0x7F7F, 0x0080, 0x3F80, 0xC0A0),
                id="bf16",
            ),
        ),
    )
    def should_equal_direct_float64_conversion_when_a_series_is_captured(
        self, dtype: ElementDataType, payload: bytes
    ) -> None:
        # Given: finite fp32 or bf16 edge words and torch's float64 conversion as the oracle
        view = _host_view(dtype, payload)
        oracle = torch_backend.logical_tensor(view).to(torch.float64).reshape(-1).tolist()

        # When: diagnostics capture the series through python_triton's own exact widening
        values = _capture_series(view).values

        # Then: every binary64 value, including signed zero and the subnormal, is bit-identical
        assert len(values) == len(oracle) == 6
        assert [struct.pack("<d", value) for value in values] == [
            struct.pack("<d", value) for value in oracle
        ]


class WhenTheRouteDeviceIsSelected:
    def should_refuse_without_a_rocm_runtime_when_hip_is_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a Torch runtime that exposes no HIP version
        monkeypatch.setattr(torch.version, "hip", None)

        # When: the forward route selects its device and reports runtime identity
        with pytest.raises(
            capability_runtime.CapabilityDeviceUnavailableError, match="ROCm device is unavailable"
        ) as refused:
            forward_runtime.create_device_anchor()
        versions = capability_runtime.runtime_versions()

        # Then: there is no CPU fallback and the missing HIP version is reported as absent
        assert refused.type is capability_runtime.CapabilityDeviceUnavailableError
        assert versions == (str(torch.__version__), None)

    def should_report_the_exposed_hip_version_when_the_runtime_has_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a Torch runtime exposing one HIP version string
        monkeypatch.setattr(torch.version, "hip", "7.0.1")

        # When: producer identity asks the runtime adapter for its versions
        versions = capability_runtime.runtime_versions()

        # Then: the exact exposed strings are returned without interpretation
        assert versions == (str(torch.__version__), "7.0.1")


class WhenTheResetAdapterMovesQ8StateThroughTheBackend:
    def should_copy_every_code_into_a_fresh_destination_when_a_view_is_copied(self) -> None:
        # Given: one admitted uint8 code view and one fresh zeroed destination of the same shape
        source = torch_backend.admit_contiguous_tensor(
            torch.tensor([7, 250, 0, 13], dtype=torch.uint8)
        )
        destination = torch.zeros(4, dtype=torch.uint8)

        # When: the reset adapter's copy seam runs
        torch_backend.copy_view_into(destination, source)

        # Then: the destination holds the exact codes and the source is untouched
        assert destination.tolist() == [7, 250, 0, 13]
        assert torch_backend.logical_tensor(source).tolist() == [7, 250, 0, 13]

    def should_borrow_the_same_storage_when_an_element_range_is_taken(self) -> None:
        # Given: one fresh contiguous two-dimensional launch tensor
        tensor = torch.zeros((2, 3), dtype=torch.float32)

        # When: a flat element range crossing the row boundary is borrowed and written
        borrowed = torch_backend.flat_element_range(tensor, 2, 5)
        borrowed.fill_(1.5)

        # Then: exactly those three elements changed in the original storage
        assert borrowed.shape == (3,)
        assert tensor.reshape(-1).tolist() == [0.0, 0.0, 1.5, 1.5, 1.5, 0.0]

    def should_refuse_a_destination_that_is_not_an_exact_framework_tensor(self) -> None:
        # Given: an admitted source view and a destination of the wrong type
        source = torch_backend.admit_contiguous_tensor(torch.zeros(2, dtype=torch.uint8))

        # When: a bytearray is offered as the copy destination
        with pytest.raises(TypeError) as refused:
            torch_backend.copy_view_into(bytearray(2), source)

        # Then: the backend refuses before any copy happens, naming the exact tensor contract
        assert "exact torch.Tensor" in str(refused.value)


class WhenTheEngineBorrowsTorchDeviceOperations:
    def should_declare_exactly_the_operations_the_engine_borrows(self) -> None:
        # Given: the engine-owned device port

        # When: its public members are listed
        members = tuple(sorted(name for name in vars(EngineDeviceOperations) if name[0] != "_"))

        # Then: the port is the closed inventory, and the runner's Torch adapter serves it
        assert members == _ENGINE_DEVICE_OPERATIONS
        assert all(callable(getattr(TorchEngineDeviceOperations(), name)) for name in members)

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("admit_contiguous_tensor", id="admit_contiguous_tensor"),
            pytest.param("bind_fp32_payload_bytes", id="bind_fp32_payload_bytes"),
            pytest.param("bind_fp32_scalar", id="bind_fp32_scalar"),
            pytest.param("has_executable_gpu_device", id="has_executable_gpu_device"),
            pytest.param("iter_tensor_payload_bits", id="iter_tensor_payload_bits"),
            pytest.param("mutation_version", id="mutation_version"),
            pytest.param("reauthenticate_view", id="reauthenticate_view"),
            pytest.param("requires_grad", id="requires_grad"),
            pytest.param("same_device", id="same_device"),
            pytest.param("transpose_rank_two", id="transpose_rank_two"),
        ],
    )
    def should_reach_the_same_named_backend_function_at_call_time(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the adapter, then a recording stand-in installed on the backend afterwards
        operations: EngineDeviceOperations = TorchEngineDeviceOperations()
        calls: list[tuple[object, ...]] = []
        sentinel = object()

        def record(*arguments: object) -> object:
            calls.append(arguments)
            return sentinel

        monkeypatch.setattr(torch_backend, name, record)
        arity = len(inspect.signature(getattr(EngineDeviceOperations, name)).parameters) - 1
        arguments = tuple(object() for _ in range(arity))

        # When: the engine calls the port operation
        returned = getattr(operations, name)(*arguments)

        # Then: the backend received exactly those arguments and its result came back unchanged
        assert calls == [arguments]
        assert returned is (None if name == "reauthenticate_view" else sentinel)
