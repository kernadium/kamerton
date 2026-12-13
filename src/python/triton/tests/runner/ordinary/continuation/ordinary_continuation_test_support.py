"""Real ordinary state transitions on existing CPU receipts, never fabricated reports."""

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner._producer_identity import ProducerFacts
from kamerton_triton.runner.graph import (
    ordinary_cache_consumer,
    ordinary_cache_forward,
    ordinary_forward,
)
from kamerton_triton.runner.training import (
    _apply_execution,
    _train_execution,
    optimizer_step,
    ordinary_apply_optimizer,
    ordinary_train_step,
)
from kamerton_triton.runner.training._apply_admission import APPLY_OUTPUT_FORMATS
from tests.engine.graph.engine_graph_test_support import install_graph_boundary
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedOptimizerProgramOperations,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document


def install_continuation_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    install_graph_boundary(monkeypatch)
    monkeypatch.setattr(
        forward_runtime,
        "create_device_anchor",
        lambda: torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32)),
    )
    monkeypatch.setattr(torch_backend, "synchronize_current_stream", lambda _view: None)
    monkeypatch.setattr(_train_execution, "TorchOptimizerDeviceOperations", FixedDeviceOperations)
    monkeypatch.setattr(_apply_execution, "TorchOptimizerDeviceOperations", FixedDeviceOperations)
    monkeypatch.setattr(
        optimizer_step, "TorchOptimizerStepDeviceOperations", FixedOptimizerProgramOperations
    )
    facts = ProducerFacts({"host_continuation_receipts_only": True}, synthetic_producer_versions())
    for module in (
        ordinary_train_step,
        ordinary_apply_optimizer,
        ordinary_forward,
        ordinary_cache_forward,
        ordinary_cache_consumer,
    ):
        monkeypatch.setattr(module, "producer_facts", lambda: facts)


def report_reference(directory: Path, path: str, report: EngineReport, role: str) -> dict[str, str]:
    payload = (directory / path).read_bytes()
    return {
        "name": role,
        "path": path,
        "contract_id": report.contract_id,
        "media_type": "application/json",
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def advance_document(
    directory: Path,
    document: dict[str, Any],
    report: EngineReport,
    destination: str,
) -> dict[str, Any]:
    """Map actual committed next-state outputs into current roles, retaining initial history."""
    outputs = {
        item["name"].removeprefix("next_"): dict(item, name=item["name"].removeprefix("next_"))
        for item in json.loads(serialize_report(report))["outputs"]
        if item["name"].startswith("next_")
    }
    inputs = [
        outputs.get(item["name"], item)
        for item in document["inputs"]
        if item["name"] != "parameter_state_report"
    ]
    inputs.append(
        report_reference(
            directory,
            document["output_directory"] + "/report.json",
            report,
            "parameter_state_report",
        )
    )
    return dict(
        document,
        inputs=inputs,
        output_directory=destination,
        expected_outputs=[
            dict(item, path=destination + "/" + Path(item["path"]).name)
            for item in document["expected_outputs"]
        ],
    )


def continuation_document(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    dtype: NumericDataType = NumericDataType.FP32,
    variant: OptimizerVariant = OptimizerVariant.ADAMW32,
) -> tuple[dict[str, Any], EngineReport]:
    install_continuation_boundary(monkeypatch)
    document = cast(dict[str, Any], training_document(directory, dtype=dtype, variant=variant))
    preceding = ordinary_train_step.execute_ordinary_train_step(
        json.dumps(document).encode(), directory, directory / "outputs/report.json"
    )
    assert preceding.status == "success", preceding.error
    return advance_document(directory, document, preceding, "continued"), preceding


def graph_document(
    document: dict[str, Any], *, verb: str, authority: bool = True, cache: bool = False
) -> dict[str, Any]:
    roles = {"parameters", "input", "target"}
    if authority:
        roles.add("parameter_state_report")
    outputs = (
        ("backward_output", "gradient_snapshot")
        if verb == "backward"
        else (("output", "loss", "activation_cache") if cache else ("output", "loss"))
    )
    template = next(item for item in document["expected_outputs"] if item["name"] == "output")
    return dict(
        document,
        verb=verb,
        output_directory="graph",
        inputs=[item for item in document["inputs"] if item["name"] in roles],
        expected_outputs=[dict(template, name=name, path=f"graph/{name}.tpk") for name in outputs],
    )


def apply_from_backward(
    directory: Path, document: dict[str, Any], report: EngineReport
) -> dict[str, Any]:
    gradient = next(
        item
        for item in json.loads(serialize_report(report))["outputs"]
        if item["name"] == "gradient_snapshot"
    )
    return dict(
        document,
        verb="apply-optimizer",
        output_directory="applied",
        inputs=[
            item
            for item in document["inputs"]
            if item["name"] not in ("input", "target", "parameter_state_report")
        ]
        + [
            gradient,
            report_reference(directory, "graph/report.json", report, "gradient_snapshot_report"),
        ],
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


def cached_backward(
    directory: Path,
    document: dict[str, Any],
    *,
    reset_authority: bool = False,
) -> EngineReport:
    forward = graph_document(document, verb="forward", cache=True)
    if reset_authority:
        forward["inputs"].append(
            next(item for item in document["inputs"] if item["name"] == "last_reset_event")
        )
    forward["output_directory"] = "cache"
    forward["expected_outputs"] = [
        dict(item, path=item["path"].replace("graph/", "cache/"))
        for item in forward["expected_outputs"]
    ]
    producer = ordinary_forward.execute_ordinary_forward(
        json.dumps(forward).encode(), directory, directory / "cache/report.json"
    )
    assert producer.status == "success", producer.error
    cache = next(
        item
        for item in json.loads(serialize_report(producer))["outputs"]
        if item["name"] == "activation_cache"
    )
    backward = graph_document(document, verb="backward")
    backward.update(
        verb="backward-from-cache",
        inputs=[item for item in document["inputs"] if item["name"] in ("parameters", "target")]
        + [
            cache,
            report_reference(directory, "cache/report.json", producer, "activation_cache_report"),
        ],
    )
    result = ordinary_cache_consumer.execute_cache_consumer(
        json.dumps(backward).encode(), directory, directory / "graph/report.json"
    )
    assert result.status == "success", result.error
    return result
