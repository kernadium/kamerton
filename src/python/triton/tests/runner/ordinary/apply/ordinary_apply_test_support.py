"""Real native optimizer orchestration with existing storage/program receipt doubles only."""

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
import torch
from kamerton_canonical.runner.protocol.report_records import serialize_report
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType, OptimizerVariant
from kamerton_triton.engine import authenticate_graph_parameters
from kamerton_triton.runner._producer_identity import ProducerFacts
from kamerton_triton.runner.training import (
    _apply_execution,
    optimizer_step,
    ordinary_apply_optimizer,
)
from kamerton_triton.runner.training._apply_admission import APPLY_OUTPUT_FORMATS
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedOptimizerProgramOperations,
)
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document
from tests.runner.ordinary.train.ordinary_train_native_test_support import (
    install_structural_boundary,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import (
    complete_training_document,
    configuration_for,
)


def replace_payload(directory: Path, reference: dict[str, str], payload: bytes) -> None:
    (directory / reference["path"]).write_bytes(payload)
    reference.update(byte_count=str(len(payload)), sha256=hashlib.sha256(payload).hexdigest())


def producer_document(directory: Path, document: dict[str, Any]) -> dict[str, Any]:
    reference = next(
        item for item in document["inputs"] if item["name"] == "gradient_snapshot_report"
    )
    return cast(dict[str, Any], json.loads((directory / reference["path"]).read_bytes()))


def replace_producer(directory: Path, document: dict[str, Any], producer: dict[str, Any]) -> None:
    reference = next(
        item for item in document["inputs"] if item["name"] == "gradient_snapshot_report"
    )
    replace_payload(directory, reference, rfc8785.dumps(producer))


def later_document(
    directory: Path, document: dict[str, Any], report: dict[str, Any]
) -> dict[str, Any]:
    """Build a marked structural backward receipt bound to the real previous next-state bytes.

    No gradient calculation or ordinary later-generation producer completion is claimed here.
    The independently negative-tested persisted snapshot is the apply consumer's authority.
    """
    producer = producer_document(directory, document)
    sources = {item["name"]: item for item in producer["inputs"]}
    for output in report["outputs"]:
        name = output["name"].removeprefix("next_")
        document["inputs"] = [
            dict(output, name=name) if item["name"] == name else item for item in document["inputs"]
        ]
    parameters = next(item for item in document["inputs"] if item["name"] == "parameters")
    artifact = authenticate_graph_parameters(
        configuration_for(document),
        (directory / parameters["path"]).read_bytes(),
        parameters["sha256"],
    )
    snapshot = producer["provenance"]["snapshots"][0]
    snapshot["parameter_generation_id"] = report["provenance"]["update_evidence"]["after"][
        "parameter_generation_id"
    ]
    snapshot["parameter_fingerprint_sha256"] = artifact.parameter_fingerprint
    snapshot["snapshot_identity"]["producer_verb"] = "backward"
    producer.update(
        verb="backward",
        inputs=[parameters, sources["input"], sources["target"]],
        outputs=[
            item
            for item in producer["outputs"]
            if item["name"] in ("backward_output", "gradient_snapshot")
        ],
    )
    producer["provenance"].update(update_evidence=None, source_state_configuration_sha256=None)
    replace_producer(directory, document, producer)
    document.update(
        output_directory="continued",
        expected_outputs=[
            dict(item, path=item["path"].replace("applied/", "continued/"))
            for item in document["expected_outputs"]
        ],
    )
    return document


def apply_document(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    dtype: NumericDataType = NumericDataType.FP32,
    variant: OptimizerVariant = OptimizerVariant.ADAMW32,
    width: int | None = None,
) -> dict[str, Any]:
    """Produce an authenticated gradient through the existing structural train-step fixture."""
    document = cast(
        dict[str, Any],
        complete_training_document(
            directory,
            request_document(
                directory, loss=LossIdentity.MEAN_SQUARED_ERROR, dtype=dtype, width=width
            ),
            variant,
        ),
    )
    install_structural_boundary(monkeypatch)
    report_path = directory / "outputs/report.json"
    report = execute_ordinary_train_step(json.dumps(document).encode(), directory, report_path)
    assert report.status == "success", report.error
    producer = json.loads(serialize_report(report))
    gradient = next(item for item in producer["outputs"] if item["name"] == "gradient_snapshot")
    report_input = {
        "name": "gradient_snapshot_report",
        "path": "outputs/report.json",
        "contract_id": report.contract_id,
        "media_type": "application/json",
        "byte_count": str(report_path.stat().st_size),
        "sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
    }
    monkeypatch.setattr(
        ordinary_apply_optimizer,
        "producer_facts",
        lambda: ProducerFacts(
            {"test_only_structural_boundary": True}, synthetic_producer_versions()
        ),
    )
    monkeypatch.setattr(
        forward_runtime,
        "create_device_anchor",
        lambda: torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32)),
    )
    monkeypatch.setattr(torch_backend, "synchronize_current_stream", lambda _view: None)
    monkeypatch.setattr(_apply_execution, "TorchOptimizerDeviceOperations", FixedDeviceOperations)
    monkeypatch.setattr(
        optimizer_step, "TorchOptimizerStepDeviceOperations", FixedOptimizerProgramOperations
    )
    return dict(
        document,
        verb="apply-optimizer",
        request_id="ordinary-apply",
        output_directory="applied",
        inputs=[item for item in document["inputs"] if item["name"] not in ("input", "target")]
        + [gradient, report_input],
        expected_outputs=[
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"applied/{name}." + ("tpk" if "tensorpack" in contract else "json"),
            }
            for name, (contract, media) in APPLY_OUTPUT_FORMATS.items()
        ],
    )
