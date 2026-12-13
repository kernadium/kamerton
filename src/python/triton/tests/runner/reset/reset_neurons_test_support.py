"""Authenticated initial-state reset-neurons requests and the CPU structural device boundary.

The request reuses the train-step fixture's real initial-state artifacts (parameters, optimizer
descriptor, state TensorPack, empty neuron reset ledger, ordinary initialization record) and adds
one exact reset_selection leaf. The structural boundary replaces only device selection and the
device programs with CPU receipts; it is not numerical device evidence.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Final, cast

import pytest
import torch

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType, OptimizerVariant
from kamerton_triton.engine import _owned_tensor
from kamerton_triton.runner.reset import _reset_execution, optimizer_reset
from kamerton_triton.runner.reset._reset_admission import RESET_INPUT_FORMATS, RESET_OUTPUT_FORMATS
from tests.optimizer.reset.optimizer_reset_test_support import FixedResetOperations
from tests.optimizer.state.optimizer_state_test_support import FixedDeviceOperations
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document
from tests.runner.ordinary.train.ordinary_train_step_test_support import (
    attach_initial_training_state,
)

PROTOCOL_CONTRACT: Final = "kamerton:engine_protocol:1.0"
# PROTOCOL-001 reset_selection_leaf example shape: one request-local selected coordinate.
ONE_SELECTION: Final = b'{"selected_coordinates":[{"block_number":"0","intermediate_index":"1"}]}'
_TRAIN_ONLY_INPUTS: Final = frozenset({"input", "target", "freeze_selection"})
# 64 x 64 block matrices meet OPT-STATE-001's 4096-element q8 threshold (16 blocks of 256 each).
Q8_SCALE_WIDTH: Final = 64


def put_selection(directory: Path, payload: bytes) -> dict[str, str]:
    """Write one reset_selection leaf and return its exact input reference."""

    (directory / "reset_selection.json").write_bytes(payload)
    return {
        "name": "reset_selection",
        "contract_id": PROTOCOL_CONTRACT,
        "media_type": "application/json",
        "path": "reset_selection.json",
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def reset_document(
    directory: Path,
    *,
    variant: OptimizerVariant = OptimizerVariant.ADAMW32,
    selection: bytes = ONE_SELECTION,
    dtype: NumericDataType = NumericDataType.FP32,
    width: int | None = None,
) -> dict[str, object]:
    """Build one complete initial-state reset-neurons envelope with real state artifacts.

    ``width`` sets the model and intermediate width; ``Q8_SCALE_WIDTH`` makes every block matrix
    blockwise-q8 for the hybrid variant. The default is the small train-step fixture.
    """

    document = request_document(
        directory, loss=LossIdentity.MEAN_SQUARED_ERROR, dtype=dtype, width=width
    )
    attach_initial_training_state(directory, document, variant)
    configuration = cast(dict[str, object], document["configuration"])
    configuration["workload_configuration"] = None
    inputs = [
        reference
        for reference in cast(list[dict[str, str]], document["inputs"])
        if reference["name"] not in _TRAIN_ONLY_INPUTS
    ]
    inputs.append(put_selection(directory, selection))
    document.update(
        verb="reset-neurons",
        request_id="ordinary-initial-reset-neurons",
        inputs=inputs,
        expected_outputs=[
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"outputs/{name}.tpk"
                if "tensorpack" in contract
                else f"outputs/{name}.json",
            }
            for name, (contract, media) in RESET_OUTPUT_FORMATS.items()
        ],
    )
    return document


def encoded(document: dict[str, object]) -> bytes:
    """Return the exact request bytes the process adapter would read."""

    return json.dumps(document).encode()


def reset_from_state(directory: Path, state: dict[str, Any]) -> dict[str, Any]:
    """Keep actual producer-bound state and project only the first reset's no-batch request."""

    document = json.loads(json.dumps(state))
    document["configuration"]["workload_configuration"] = None
    document["inputs"] = [
        item
        for item in document["inputs"]
        if item["name"] in {*RESET_INPUT_FORMATS, "parameter_state_report", "last_reset_event"}
        and item["name"] != "reset_selection"
    ]
    document["inputs"].append(put_selection(directory, ONE_SELECTION))
    document.update(
        verb="reset-neurons",
        request_id="first-reset-after-update",
        output_directory="reset",
        expected_outputs=[
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"reset/{name}." + ("tpk" if "tensorpack" in contract else "json"),
            }
            for name, (contract, media) in RESET_OUTPUT_FORMATS.items()
        ],
    )
    return cast(dict[str, Any], document)


def install_structural_reset_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace device selection and device programs with CPU structural receipts only."""

    anchor = torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))
    monkeypatch.setattr(forward_runtime, "create_device_anchor", lambda: anchor)
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(_owned_tensor, "contains_nonfinite_float", lambda _views: False)
    monkeypatch.setattr(_reset_execution, "TorchOptimizerDeviceOperations", FixedDeviceOperations)
    monkeypatch.setattr(
        optimizer_reset, "TorchOptimizerResetDeviceOperations", FixedResetOperations
    )
