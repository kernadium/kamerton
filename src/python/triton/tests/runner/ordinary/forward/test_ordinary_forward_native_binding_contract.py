"""Host structural proof that the process adapter reaches native engine prediction."""

import json
from pathlib import Path

import pytest
import torch

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import AdmittedConfiguration, LossIdentity
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.runner.graph.ordinary_forward import execute_ordinary_forward
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document


@pytest.mark.parametrize(
    "loss",
    [LossIdentity.MEAN_SQUARED_ERROR, LossIdentity.SOFTMAX_CROSS_ENTROPY],
    ids=["mse", "softmax"],
)
class WhenTheOrdinaryAdapterCallsNativePrediction:
    def should_load_exact_parameters_and_source_records_without_running_host_numerics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loss: LossIdentity
    ) -> None:
        # Given: real byte authentication and storage binding with only GPU selection/math replaced
        document = request_document(tmp_path, loss=loss)
        anchor = torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))
        monkeypatch.setattr(forward_runtime, "create_device_anchor", lambda: anchor)
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        seen: list[tuple[engine.ParameterRegistry, TensorView, TensorView]] = []

        def predict(
            configuration: AdmittedConfiguration,
            parameters: engine.ParameterRegistry,
            input_tensor: TensorView,
            *,
            target: TensorView | None,
            batch_identity: str,
        ) -> engine.PredictionResult:
            assert configuration.require_workload().loss_identity is loss
            assert batch_identity.startswith("forward_") and target is not None
            seen.append((parameters, input_tensor, target))
            output = torch_backend.admit_contiguous_tensor(torch.zeros((2, 2), dtype=torch.float32))
            scalar = torch_backend.admit_contiguous_tensor(torch.tensor(0.5, dtype=torch.float32))
            return engine.PredictionResult(output, scalar)

        monkeypatch.setattr(engine, "predict", predict)

        # When: the process adapter uses its real load_state and exact source-binding sequence
        result = execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the engine-owned registry and unchanged source bits reach the public prediction call
        assert result.status == "success" and len(seen) == 1
        parameters, input_tensor, target = seen[0]
        assert type(parameters) is engine.ParameterRegistry
        assert list(torch_backend.iter_tensor_payload_bits(input_tensor)) == [0x3E80_0000] * 6
        expected = [0x3F00_0000] * 4 if loss is LossIdentity.MEAN_SQUARED_ERROR else [0, 1]
        assert list(torch_backend.iter_tensor_payload_bits(target)) == expected
        assert all(
            entry.tensor_view.descriptor.element_dtype is ElementDataType.FP32
            for entry in parameters
        )


@pytest.mark.parametrize(
    "dtype", [ElementDataType.FP32, ElementDataType.UINT32], ids=["fp32", "uint32"]
)
class WhenOriginalSourceBitsAreTransferred:
    def should_preserve_every_bit_without_compute_rounding(self, dtype: ElementDataType) -> None:
        # Given: exact four-byte storage words and a host anchor testing transfer mechanics only
        bits = [0x0000_0000, 0x8000_0000, 0x0000_0001, 0x7F7F_FFFF]
        payload = b"".join(value.to_bytes(4, "little") for value in bits)
        anchor = torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))

        # When: the storage adapter copies the authenticated representation without arithmetic
        result = forward_runtime.bind_source_record(anchor, (2, 2), dtype, payload)

        # Then: signed zero, subnormal and maximum-finite bits survive in independent storage
        assert list(torch_backend.iter_tensor_payload_bits(result)) == bits
        assert result.descriptor.storage_identity != anchor.descriptor.storage_identity
