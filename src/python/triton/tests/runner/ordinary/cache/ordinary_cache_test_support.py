"""Real retained-cache publication on the existing CPU storage/kernel boundary."""

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
import torch
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType
from kamerton_triton.runner._producer_identity import ProducerFacts
from kamerton_triton.runner.graph import (
    ordinary_cache_consumer,
    ordinary_cache_forward,
    ordinary_forward,
)
from tests.engine.graph.engine_graph_test_support import install_graph_boundary
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document


def forbid_cache_device(*_arguments: object, **_keywords: object) -> None:
    pytest.fail("invalid cache authority reached device allocation")


def rewrite_cache_report(directory: Path, request: dict[str, Any], report: dict[str, Any]) -> None:
    reference = next(
        item for item in request["inputs"] if item["name"] == "activation_cache_report"
    )
    payload = rfc8785.dumps(report)
    (directory / reference["path"]).write_bytes(payload)
    reference.update(byte_count=str(len(payload)), sha256=hashlib.sha256(payload).hexdigest())


def assert_cache_refused(directory: Path, request: dict[str, Any], exit_code: int) -> None:
    result = ordinary_cache_consumer.execute_cache_consumer(
        json.dumps(request).encode(), directory, directory / "consumer/report.json"
    )
    assert result.exit_code == exit_code, result.error
    assert result.outputs == ()
    assert [item.name for item in (directory / "consumer").iterdir()] == ["report.json"]
    assert json.loads((directory / "consumer/report.json").read_bytes())["exit_code"] == exit_code


def cache_consumer_document(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    dtype: NumericDataType = NumericDataType.FP32,
    verb: str = "backward-from-cache",
) -> dict[str, Any]:
    install_graph_boundary(monkeypatch)
    monkeypatch.setattr(
        forward_runtime,
        "create_device_anchor",
        lambda: torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32)),
    )
    facts = ProducerFacts({"host_test_only": True}, synthetic_producer_versions())
    monkeypatch.setattr(ordinary_cache_forward, "producer_facts", lambda: facts)
    monkeypatch.setattr(ordinary_cache_consumer, "producer_facts", lambda: facts)
    request = cast(
        dict[str, Any],
        request_document(directory, loss=LossIdentity.MEAN_SQUARED_ERROR, dtype=dtype),
    )
    request["expected_outputs"].append(
        dict(request["expected_outputs"][0], name="activation_cache", path="outputs/cache.tpk")
    )
    report_path = directory / "outputs/report.json"
    report = ordinary_forward.execute_ordinary_forward(
        json.dumps(request).encode(), directory, report_path
    )
    assert report.status == "success", report.error
    document = json.loads(report_path.read_bytes())
    cache = next(item for item in document["outputs"] if item["name"] == "activation_cache")
    report_input = {
        "name": "activation_cache_report",
        "path": "outputs/report.json",
        "contract_id": report.contract_id,
        "media_type": "application/json",
        "byte_count": str(report_path.stat().st_size),
        "sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
    }
    inputs = [cache, report_input]
    output_names: tuple[str, ...]
    if verb == "backward-from-cache":
        inputs += [item for item in request["inputs"] if item["name"] in ("parameters", "target")]
        output_names = ("backward_output", "gradient_snapshot")
    else:
        request["configuration"]["workload_configuration"] = None
        output_names = ("activation_cache",)
    return dict(
        request,
        verb=verb,
        request_id="cache-consumer",
        output_directory="consumer",
        inputs=inputs,
        expected_outputs=[
            dict(request["expected_outputs"][0], name=name, path=f"consumer/{name}.tpk")
            for name in output_names
        ],
    )
