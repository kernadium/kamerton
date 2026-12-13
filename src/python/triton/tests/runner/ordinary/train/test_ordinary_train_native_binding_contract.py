"""Real process-to-native storage/state adoption stopped at the graph numerical boundary."""

import json
import struct
from pathlib import Path
from typing import Never, cast

import pytest
import torch
from kamerton_canonical.runner.protocol.request_records import parse_request

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.runner._ordinary_publication import ForwardPublication
from kamerton_triton.runner.training import _train_execution
from kamerton_triton.runner.training._train_admission import admit_train_step
from kamerton_triton.runner.training._train_inputs import authenticate_training_inputs
from kamerton_triton.runner.training.training_step import TrainingStepRequest
from kamerton_triton.tensorpack import TensorRecord
from tests.runner.ordinary.forward.ordinary_forward_test_support import put_artifact
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document


class _GraphReachedError(RuntimeError):
    """No numerical execution is supplied by this test."""


@pytest.mark.parametrize("loss", list(LossIdentity), ids=["mse", "ce"])
@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
class WhenOrdinaryTrainingReachesNativeGraphComposition:
    def should_load_real_owner_state_and_preserve_source_bits_without_compute_rounding(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        loss: LossIdentity,
        dtype: NumericDataType,
    ) -> None:
        # Given: an FP32 source word that would change if pre-rounded to BF16
        document = training_document(tmp_path, loss=loss, dtype=dtype)
        references = cast(list[dict[str, str]], document["inputs"])
        reference = next(item for item in references if item["name"] == "input")
        reference.update(
            put_artifact(
                tmp_path,
                "input",
                (
                    TensorRecord(
                        "input", ElementDataType.FP32, (2, 3), struct.pack("<I", 0x3F80_0001) * 6
                    ),
                ),
            )
        )
        request = parse_request(json.dumps(document).encode())
        publication = ForwardPublication(
            request.output_directory, tmp_path, tmp_path / "outputs/report.json"
        )
        admission = admit_train_step(request, tmp_path, publication)
        inputs = authenticate_training_inputs(request, admission, tmp_path)
        anchor = torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))
        monkeypatch.setattr(forward_runtime, "create_device_anchor", lambda: anchor)
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(torch_backend, "synchronize_current_stream", lambda _view: None)
        seen: list[TrainingStepRequest] = []

        def stop_at_graph(native: TrainingStepRequest) -> Never:
            seen.append(native)
            raise _GraphReachedError("native graph boundary reached")

        monkeypatch.setattr(_train_execution, "compose_training_step", stop_at_graph)
        # When: real storage loading runs with only CPU completion and device predicates replaced
        with pytest.raises(_GraphReachedError):
            _train_execution.execute_native_training(admission, inputs)

        # Then: real state loading and source transfer reach the graph sentinel
        assert len(seen) == 1
        native = seen[0]
        assert (
            native.parameters.parameter_generation_id == inputs.parameters.parameter_generation_id
        )
        assert (
            native.optimizer_state.parameter_generation_id
            == native.parameters.parameter_generation_id
        )
        assert native.optimizer_state.cohort_ages.update_count == 0
        assert native.batch_identity == inputs.batch_identity
        assert native.freeze_selection == inputs.freeze_selection
        assert (
            list(torch_backend.iter_tensor_payload_bits(native.input_tensor)) == [0x3F80_0001] * 6
        )
        assert native.target.descriptor.element_dtype is (
            ElementDataType.FP32
            if loss is LossIdentity.MEAN_SQUARED_ERROR
            else ElementDataType.UINT32
        )
