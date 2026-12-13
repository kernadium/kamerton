"""Authenticated cache consumption is phase isolated and rejects stale producer authority."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import rfc8785

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime
from kamerton_triton.configuration import NumericDataType
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.graph.ordinary_cache_consumer import execute_cache_consumer
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.cache.ordinary_cache_test_support import cache_consumer_document


def _forbidden(*_arguments: object, **_keywords: object) -> None:
    raise AssertionError("consumer must not execute forward or dump device work")


@pytest.mark.parametrize(
    "verb",
    [
        pytest.param("dump-activations", id="dump"),
        pytest.param("backward-from-cache", id="backward"),
    ],
)
def should_report_typed_refusal_without_partial_outputs_when_cache_exceeds_adapter_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
) -> None:
    # Given: a valid cache consumer whose declared cache exceeds the retained 64 MiB adapter.
    request = cache_consumer_document(tmp_path, monkeypatch, verb=verb)
    reference = next(item for item in request["inputs"] if item["name"] == "activation_cache")
    reference["byte_count"] = str(FORWARD_RESOURCE_BUDGET.maximum_file_bytes + 1)
    monkeypatch.setattr(forward_runtime, "create_device_anchor", _forbidden)
    # When: ordinary consumption encounters the oversized declaration before artifact read/upload.
    result = execute_cache_consumer(
        json.dumps(request).encode(), tmp_path, tmp_path / "consumer/report.json"
    )
    # Then: it publishes only the typed failure report, never truncating or partially accepting.
    assert result.exit_code == 2 and result.outputs == ()
    assert result.error is not None and "resource budget" in result.error.message
    assert [item.name for item in (tmp_path / "consumer").iterdir()] == ["report.json"]


@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
@pytest.mark.parametrize(
    "verb", ("backward-from-cache", "dump-activations"), ids=("backward", "dump")
)
def should_consume_without_forward_or_republish_without_device_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: NumericDataType, verb: str
) -> None:
    # Given: authenticated native cache bytes and the original producer report.
    request = cache_consumer_document(tmp_path, monkeypatch, dtype=dtype, verb=verb)
    original_report = json.loads((tmp_path / "outputs/report.json").read_bytes())
    monkeypatch.setattr(engine, "forward", _forbidden)
    if verb == "dump-activations":
        monkeypatch.setattr(forward_runtime, "create_device_anchor", _forbidden)
    report_path = tmp_path / "consumer/report.json"
    # When: the cache is consumed or republished without recomputation.
    result = execute_cache_consumer(json.dumps(request).encode(), tmp_path, report_path)
    # Then: successful output preserves the authenticated source identity.
    assert result.status == "success", result.error
    report = json.loads(report_path.read_bytes())
    if verb == "dump-activations":
        assert (tmp_path / "consumer/activation_cache.tpk").read_bytes() == (
            tmp_path / "outputs/cache.tpk"
        ).read_bytes()
        assert report["provenance"]["snapshots"] == original_report["provenance"]["snapshots"]
    else:
        snapshot = report["provenance"]["snapshots"][0]
        assert snapshot["snapshot_identity"]["producer_verb"] == verb
        assert (
            snapshot["input_artifact_identities"]
            == original_report["provenance"]["snapshots"][0]["input_artifact_identities"]
        )
        assert {item["name"] for item in report["outputs"]} == {
            "gradient_snapshot",
            "backward_output",
        }


@pytest.mark.parametrize(
    "mutation",
    ("producer", "configuration", "inventory", "generation_type", "unknown_field", "report_verb"),
    ids=(
        "producer",
        "configuration",
        "inventory",
        "generation-type",
        "unknown-field",
        "report-verb",
    ),
)
def should_refuse_tampered_authority_before_any_device_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: a producer report whose authority is tampered with but its content hash is refreshed.
    request = cache_consumer_document(tmp_path, monkeypatch)
    path = tmp_path / "outputs/report.json"
    report = json.loads(path.read_bytes())
    snapshot = report["provenance"]["snapshots"][0]
    if mutation == "producer":
        snapshot["producer_identity"] = {}
    elif mutation == "configuration":
        snapshot["configuration_sha256"] = "0" * 64
    elif mutation == "inventory":
        snapshot["payload_inventory_identity"]["records"] = []
    elif mutation == "generation_type":
        snapshot["parameter_generation_id"] = False
    elif mutation == "unknown_field":
        snapshot["extra"] = None
    else:
        report["verb"] = "dump-activations"
    payload = rfc8785.dumps(report)
    path.write_bytes(payload)
    reference = next(
        item for item in request["inputs"] if item["name"] == "activation_cache_report"
    )
    reference.update(byte_count=str(len(payload)), sha256=hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(forward_runtime, "create_device_anchor", _forbidden)
    # When: the consumer authenticates that report before device allocation.
    result = execute_cache_consumer(
        json.dumps(request).encode(), tmp_path, tmp_path / "consumer/report.json"
    )
    # Then: the precise malformed-format or incompatible-authority class is reported alone.
    assert result.exit_code == (4 if mutation in ("generation_type", "unknown_field") else 2)
    assert result.outputs == ()
    assert [item.name for item in (tmp_path / "consumer").iterdir()] == ["report.json"]


@pytest.mark.parametrize(
    "verb", ("backward-from-cache", "dump-activations"), ids=("backward", "dump")
)
@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
def should_reject_a_nonfinite_cache_even_with_consistent_report_and_payload_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str, dtype: NumericDataType
) -> None:
    # Given: a nonfinite cache whose artifact and producer hashes remain self-consistent.
    request = cache_consumer_document(tmp_path, monkeypatch, verb=verb, dtype=dtype)
    reference = next(item for item in request["inputs"] if item["name"] == "activation_cache")
    path = tmp_path / reference["path"]
    records = read_tensor_pack(
        path.read_bytes(), reference["sha256"], FORWARD_RESOURCE_BUDGET
    ).records
    selected = next(item for item in records if item.name == "activation_cache.output_projection")
    nonfinite = b"\x00\x00\x80\x7f" if dtype is NumericDataType.FP32 else b"\x80\x7f"
    payload = encode(
        tuple(
            replace(item, payload=nonfinite + item.payload[len(nonfinite) :])
            if item is selected
            else item
            for item in records
        ),
        FORWARD_RESOURCE_BUDGET,
    )
    path.write_bytes(payload)
    reference["sha256"] = hashlib.sha256(payload).hexdigest()
    report_path = tmp_path / "outputs/report.json"
    report = json.loads(report_path.read_bytes())
    output = next(item for item in report["outputs"] if item["name"] == "activation_cache")
    output["sha256"] = reference["sha256"]
    report["provenance"]["snapshots"][0]["payload_inventory_identity"]["artifact"]["sha256"] = (
        reference["sha256"]
    )
    encoded = rfc8785.dumps(report)
    report_path.write_bytes(encoded)
    report_reference = next(
        item for item in request["inputs"] if item["name"] == "activation_cache_report"
    )
    report_reference.update(
        byte_count=str(len(encoded)), sha256=hashlib.sha256(encoded).hexdigest()
    )
    monkeypatch.setattr(forward_runtime, "create_device_anchor", _forbidden)
    # When: finite-value admission examines the payload before device work.
    result = execute_cache_consumer(
        json.dumps(request).encode(), tmp_path, tmp_path / "consumer/report.json"
    )
    # Then: nonfinite failure leaves only its report.
    assert result.exit_code == 3 and result.outputs == ()
    assert [item.name for item in (tmp_path / "consumer").iterdir()] == ["report.json"]
