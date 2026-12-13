"""Ordinary forward sequences reach one library owner and every native graph launch."""

import hashlib
import json
import struct
from pathlib import Path
from typing import cast

import pytest
import torch

from kamerton_triton import engine, kernels
from kamerton_triton._internal import forward_runtime
from kamerton_triton.configuration import AdmittedConfiguration, NumericDataType
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine.forward import _ForwardExecution
from kamerton_triton.engine.prediction import prediction as prediction_module
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._ordinary_execution import _bind_record, output_record
from kamerton_triton.runner.graph import ordinary_forward
from kamerton_triton.tensorpack import TensorRecord, read_tensor_pack
from tests.engine.graph.engine_graph_test_support import admit, install_graph_boundary
from tests.runner.ordinary.forward.ordinary_forward_test_support import (
    put_artifact,
    put_forward_control,
    request_document,
)


def _document(directory: Path, dtype: NumericDataType, count: int) -> dict[str, object]:
    document = request_document(directory, dtype=dtype)
    parameters = cast(list[dict[str, str]], document["inputs"])[0]
    cycle = tuple(
        put_artifact(
            directory,
            f"cycle_{index}",
            (
                TensorRecord(
                    "input", ElementDataType.FP32, (2, 3), struct.pack("<f", (index + 1) / 8) * 6
                ),
            ),
        )
        for index in range(4)
    )
    document["inputs"] = [
        parameters,
        put_forward_control(directory, count),
        *({**source, "name": f"step_{ordinal:08d}_input"} for ordinal, source in enumerate(cycle)),
    ]
    return document


def _require_graphs(actual: int, count: int) -> None:
    # This fixture's two blocks require input/head plus three projections/block.
    assert actual == count * 8, "every ordered forward must execute all projections"


class WhenOrdinaryForwardInputsCycle:
    @pytest.mark.parametrize(
        "dtype, count",
        (
            pytest.param(NumericDataType.FP32, 7, id="fp32-partial-second-cycle"),
            pytest.param(NumericDataType.BF16, 10, id="bf16-partial-third-cycle"),
        ),
    )
    def should_load_one_owner_execute_all_prefix_items_and_publish_the_last_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: NumericDataType, count: int
    ) -> None:
        # Given: Real source packs; only existing hardware/kernel boundaries are replaced.
        boundary = install_graph_boundary(monkeypatch)
        anchor = admit(torch.zeros((1,), dtype=torch.float32))
        monkeypatch.setattr(forward_runtime, "create_device_anchor", lambda: anchor)
        document = _document(tmp_path, dtype, count)
        owners: list[engine.ResidentPredictionOwner] = []
        owner_type = engine.ResidentPredictionOwner

        def capture(
            configuration: AdmittedConfiguration, parameters: engine.ParameterRegistry
        ) -> engine.ResidentPredictionOwner:
            owner = owner_type(configuration, parameters)
            owners.append(owner)
            return owner

        monkeypatch.setattr(engine, "ResidentPredictionOwner", capture)

        # When: The ordinary request, not a benchmark-only helper, executes its complete prefix.
        result = ordinary_forward.execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: One public owner ran every graph; no optimizer, loss or cache was admitted.
        assert result.status == "success"
        _require_graphs(len(boundary.matrix.calls), count)
        assert len(owners) == 1 and owners[0].completed_forward_count == count
        owner = owners[0]
        assert owner._configuration.optimizer_configuration is None
        last = TensorRecord(
            "input", ElementDataType.FP32, (2, 3), struct.pack("<f", ((count - 1) % 4 + 1) / 8) * 6
        )
        expected = owner.predict(
            _bind_record(anchor, last), batch_identity="independent-final-control"
        )
        payload = (tmp_path / "outputs/output.tpk").read_bytes()
        actual = read_tensor_pack(
            payload, hashlib.sha256(payload).hexdigest(), FORWARD_RESOURCE_BUDGET
        )
        output_dtype = ElementDataType(dtype.value)
        assert actual.records == (output_record("output", expected.output, ((2, 2), output_dtype)),)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())
        assert report["provenance"]["train_steps"] == []
        assert report["provenance"]["snapshots"] == []


class WhenAnOrdinaryForwardImplementationReusesOutput:
    def should_fire_the_execution_control_even_if_completion_metadata_advances(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: A broken graph seam launches only a conversion and returns a cached tensor.
        boundary = install_graph_boundary(monkeypatch)
        anchor = admit(torch.zeros((1,), dtype=torch.float32))
        monkeypatch.setattr(forward_runtime, "create_device_anchor", lambda: anchor)
        cached = admit(torch.zeros((2, 2), dtype=torch.float32))

        def reuse(execution: _ForwardExecution, value: TensorView) -> TensorView:
            kernels.dtype_conversion(
                value, ElementDataType.BF16, _finite_phase=execution.finite_phase
            )
            return cached

        monkeypatch.setattr(prediction_module, "_predict_output", reuse)

        # When: A complete seven-item ordinary sequence otherwise publishes valid output metadata.
        result = ordinary_forward.execute_ordinary_forward(
            json.dumps(_document(tmp_path, NumericDataType.FP32, 7)).encode(),
            tmp_path,
            tmp_path / "outputs/report.json",
        )

        # Then: The actual projection-count control detects skipped work, not merely identical data.
        assert result.status == "failed"
        assert result.error is not None and "every graph projection" in result.error.message
        assert result.outputs == ()
        assert boundary.matrix.calls == []
        assert not (tmp_path / "outputs/output.tpk").exists()
