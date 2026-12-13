"""Retained-forward request/report checks on the existing host graph-kernel boundary."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import rfc8785
import torch
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType, parse_configuration
from kamerton_triton.runner._artifact_budgets import artifact_budget
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._producer_identity import ProducerFacts
from kamerton_triton.runner.graph import ordinary_cache_forward, ordinary_forward
from kamerton_triton.tensorpack import read_tensor_pack
from tests.engine.graph.engine_graph_test_support import install_graph_boundary
from tests.runner.ordinary.cache.ordinary_cache_test_support import (
    cache_consumer_document,
    forbid_cache_device,
)
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document


def should_refuse_before_input_or_device_work_when_cache_would_exceed_its_readers_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the actual network2 BF16 cache shape, not materialized device/model state.
    document = request_document(tmp_path, dtype=NumericDataType.BF16)
    configuration = cast(dict[str, object], document["configuration"])
    model = cast(dict[str, object], configuration["model_configuration"])
    model.update(
        block_count=16,
        input_width=32,
        model_width=768,
        intermediate_width=2048,
        output_width=1,
        output_bias=False,
    )
    cast(dict[str, object], configuration["workload_configuration"])["batch_size"] = 1
    # Only the model changed above; keep source declarations consistent with
    # that model so this tests the cache ceiling, not a second malformed shape.
    encoded = rfc8785.dumps(json.loads(json.dumps(configuration)))
    admitted = parse_configuration(
        encoded,
        expected_byte_count=len(encoded),
        expected_sha256=hashlib.sha256(encoded).hexdigest(),
    )
    for reference in cast(list[dict[str, str]], document["inputs"]):
        if reference["name"] in {"input", "target"}:
            reference["byte_count"] = str(
                artifact_budget(admitted, reference["name"]).maximum_file_bytes
            )
    outputs = cast(list[dict[str, str]], document["expected_outputs"])
    outputs.append(dict(outputs[0], name="activation_cache", path="outputs/cache.tpk"))
    monkeypatch.setattr(ordinary_cache_forward, "_authenticate_inputs", forbid_cache_device)
    monkeypatch.setattr(forward_runtime, "create_device_anchor", forbid_cache_device)
    # When: the ordinary producer checks the same finite ceiling its consumers still require.
    result = ordinary_forward.execute_ordinary_forward(
        json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
    )
    # Then: only a typed failure report is published, without input authentication or GPU work.
    assert result.exit_code == 2 and result.outputs == ()
    assert result.error is not None
    assert result.error.message == "complete native cache exceeds the artifact resource budget"
    assert {path.name for path in (tmp_path / "outputs").iterdir()} == {"report.json"}


@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
@pytest.mark.parametrize("with_target", (False, True), ids=("prediction", "loss"))
def should_publish_complete_cache_independently_of_optional_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: NumericDataType, with_target: bool
) -> None:
    # Given: a complete matching prediction or loss request and the existing graph boundary
    install_graph_boundary(monkeypatch)
    monkeypatch.setattr(
        forward_runtime,
        "create_device_anchor",
        lambda: torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32)),
    )
    monkeypatch.setattr(
        ordinary_cache_forward,
        "producer_facts",
        lambda: ProducerFacts({"host_test_only": True}, synthetic_producer_versions()),
    )
    document = request_document(
        tmp_path, loss=LossIdentity.MEAN_SQUARED_ERROR if with_target else None, dtype=dtype
    )
    outputs = cast(list[dict[str, str]], document["expected_outputs"])
    outputs.append(dict(outputs[0], name="activation_cache", path="outputs/cache.tpk"))
    # When: a real ordinary forward requests its retained native cache
    result = ordinary_forward.execute_ordinary_forward(
        json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
    )
    # Then: complete cache storage and optional loss publish together under the original identity
    assert result.status == "success", result.error
    report = json.loads((tmp_path / "outputs/report.json").read_bytes())
    assert {item["name"] for item in report["outputs"]} == (
        {"output", "activation_cache", "loss"} if with_target else {"output", "activation_cache"}
    )
    snapshot = report["provenance"]["snapshots"][0]
    assert snapshot["target_artifact_identity"] is None
    assert snapshot["snapshot_identity"] == {
        "producer_verb": "forward",
        "phase": "forward",
        "type": "activation_cache_v1",
        "payload_artifact_name": "activation_cache",
    }
    reference = next(item for item in report["outputs"] if item["name"] == "activation_cache")
    records = read_tensor_pack(
        (tmp_path / reference["path"]).read_bytes(), reference["sha256"], FORWARD_RESOURCE_BUDGET
    ).records
    assert any(
        item.name == "activation_cache.final_normalization.inverse_root_mean_square"
        for item in records
    )
    assert any(item.name.startswith("activation_cache.compute_parameter.") for item in records) == (
        dtype is NumericDataType.BF16
    )


@pytest.mark.parametrize(
    "mutation",
    ("missing-target", "missing-loss", "null-loss", "budget", "payload-budget", "collision"),
    ids=("missing-target", "missing-loss", "null-loss", "budget", "payload-budget", "collision"),
)
def should_refuse_inconsistent_loss_budget_or_create_once_cache_destinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    # Given: an ordinary retained-forward request with one closed admission/publication defect.
    request = cache_consumer_document(tmp_path, monkeypatch)
    producer = json.loads((tmp_path / "outputs/report.json").read_bytes())
    request.update(
        verb="forward",
        inputs=producer["inputs"],
        output_directory="fresh",
        expected_outputs=[
            dict(request["expected_outputs"][0], name=name, path=f"fresh/{name}.tpk")
            for name in ("output", "loss", "activation_cache")
        ],
    )
    if mutation == "missing-target":
        request["inputs"] = [item for item in request["inputs"] if item["name"] != "target"]
        request["expected_outputs"] = [
            item for item in request["expected_outputs"] if item["name"] != "loss"
        ]
    elif mutation == "missing-loss":
        request["expected_outputs"] = [
            item for item in request["expected_outputs"] if item["name"] != "loss"
        ]
    elif mutation == "null-loss":
        request["configuration"]["workload_configuration"]["loss_identity"] = None
    elif mutation in ("budget", "payload-budget"):
        monkeypatch.setattr(
            ordinary_cache_forward,
            "FORWARD_RESOURCE_BUDGET",
            (
                replace(FORWARD_RESOURCE_BUDGET, maximum_tensor_count=1)
                if mutation == "budget"
                else replace(FORWARD_RESOURCE_BUDGET, maximum_total_payload_bytes=1)
            ),
        )
    else:
        (tmp_path / "fresh").mkdir()
        (tmp_path / "fresh/activation_cache.tpk").write_bytes(b"preexisting cache")
    if mutation != "collision":
        monkeypatch.setattr(forward_runtime, "create_device_anchor", forbid_cache_device)
    # When: ordinary forward validates and publishes without replacing existing files.
    result = ordinary_forward.execute_ordinary_forward(
        json.dumps(request).encode(), tmp_path, tmp_path / "fresh/report.json"
    )
    # Then: failure reports are exact and no requested artifacts become partially visible.
    assert result.exit_code == (4 if mutation == "collision" else 2), result.error
    assert result.outputs == ()
    assert {item.name for item in (tmp_path / "fresh").iterdir()} == (
        {"report.json", "activation_cache.tpk"} if mutation == "collision" else {"report.json"}
    )
    if mutation == "collision":
        assert (tmp_path / "fresh/activation_cache.tpk").read_bytes() == b"preexisting cache"
