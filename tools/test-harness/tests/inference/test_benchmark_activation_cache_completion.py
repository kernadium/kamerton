"""Forward activation caches above the JSON budget: streamed, model-bounded authentication."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    inference_configuration,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.ordinary.ordinary_train import consume_completion
from kamerton_benchmark.storage.completion_bytes import forward_activation_cache_limit
from kamerton_benchmark.storage.payload_records import recorded_identity, retain_payload_records
from kamerton_benchmark.storage.store import FileStore

from inference.test_benchmark_inference_output_loss import _execution

_TENSORPACK = ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")


def _forward_request(parameters: bytes, model_input: bytes) -> JsonObject:
    """A real admitted forward model whose extent exceeds 16 MiB; transport bytes are synthetic."""
    root = Path(__file__).resolve().parents[4]
    profile = load_json(
        root / "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json", "unit shape"
    )
    configuration = inference_configuration(profile, _execution("fp32"))
    configuration["model_configuration"] = {
        "block_count": 1,
        "input_width": 262144,
        "intermediate_width": 1,
        "model_width": 16,
        "output_bias": False,
        "output_width": 1,
        "rms_epsilon": 0.000001,
    }
    configuration["workload_configuration"] = {"batch_size": 1, "loss_identity": None}
    return ordinary_request(
        "test_only_large_activation_cache",
        "forward",
        _execution("fp32"),
        configuration,
        (
            [
                artifact_reference("parameters", "inputs/parameters", parameters, *_TENSORPACK),
                artifact_reference("input", "inputs/input", model_input, *_TENSORPACK),
            ],
            [output_declaration(name) for name in ("output", "activation_cache")],
        ),
    )


def _retain_forward(directory: Path, cache_byte_count: int) -> tuple[JsonObject, JsonObject]:
    """Write one completed forward whose report states the cache bytes actually written."""
    parameters, model_input, output = b"TEST_ONLY_PARAMETERS", b"TEST_ONLY_INPUT", b"TEST_ONLY_Y"
    request = _forward_request(parameters, model_input)
    cache = bytes(cache_byte_count)
    outputs = {"output": output, "activation_cache": cache}
    report: JsonObject = {
        "capabilities": None,
        "contract_id": request["contract_id"],
        "error": None,
        "exit_code": 0,
        "inputs": request["inputs"],
        "refusal": None,
        "request_id": request["request_id"],
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "requested_execution": request["requested_execution"],
        "resolved_execution": request["requested_execution"],
        "status": "success",
        "verb": "forward",
        "outputs": [
            artifact_reference(name, f"outputs/{name}", payload, *_TENSORPACK)
            for name, payload in outputs.items()
        ],
        "provenance": {
            "snapshots": [{"snapshot_identity": "TEST_ONLY_UNPARSED_BY_TRANSPORT"}],
            "train_steps": [],
            "selftest": None,
            "source_state_configuration_sha256": None,
            "update_evidence": None,
        },
    }
    (directory / "inputs").mkdir(parents=True)
    (directory / "outputs").mkdir()
    (directory / "request.json").write_bytes(canonical_json_bytes(request))
    (directory / "inputs/parameters").write_bytes(parameters)
    (directory / "inputs/input").write_bytes(model_input)
    for name, payload in outputs.items():
        (directory / "outputs" / name).write_bytes(payload)
    (directory / "outputs/report.json").write_bytes(canonical_json_bytes(report))
    cache_reference = require_object(require_array(report["outputs"], "outputs")[1], "cache")
    return request, cache_reference


def _cache_extent() -> int:
    request = _forward_request(b"TEST_ONLY_PARAMETERS", b"TEST_ONLY_INPUT")
    declaration = require_object(require_array(request["expected_outputs"], "outputs")[1], "cache")
    extent = forward_activation_cache_limit(request, declaration)
    assert extent is not None
    return extent


def test_should_authenticate_streamed_cache_when_it_exceeds_json_budget_within_model_extent(
    tmp_path: Path,
) -> None:
    # Given: a forward whose activation cache is one byte over 16 MiB and inside its model extent.
    directory = tmp_path / "forward"
    _request, reference = _retain_forward(directory, MAXIMUM_JSON_BYTES + 1)
    assert _cache_extent() > MAXIMUM_JSON_BYTES + 1
    with pytest.raises(BenchmarkError) as refused:
        read_regular_file(directory / "outputs/activation_cache")
    assert refused.value.code == "BENCH_JSON_SIZE"
    # When: the ordinary completion streams it, then retained evidence keeps only its record.
    report = consume_completion(directory, generic=True)
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "forward")
    record = recorded_identity(tmp_path, directory / "outputs/activation_cache.record.json")
    # Then: replay authenticates the same declared identity without the bytes being retained.
    assert require_array(report["outputs"], "outputs")[1] == reference
    assert record == {
        "path": "forward/outputs/activation_cache",
        "byte_count": MAXIMUM_JSON_BYTES + 1,
        "sha256": reference["sha256"],
    }
    assert not (directory / "outputs/activation_cache").exists()
    assert consume_completion(directory, generic=True, accept_records=True) == report


@pytest.mark.parametrize(
    ("mutation", "reader"),
    [
        pytest.param("beyond-extent", "completion", id="beyond-extent-completion"),
        pytest.param("beyond-extent", "record", id="beyond-extent-record"),
        pytest.param("tampered-byte", "completion", id="tampered-byte-completion"),
        pytest.param("tampered-byte", "record", id="tampered-byte-record"),
    ],
)
def test_should_refuse_activation_cache_when_size_or_bytes_do_not_authenticate(
    tmp_path: Path, mutation: str, reader: str
) -> None:
    # Given: a cache one byte beyond its model extent, or one byte changed after the report.
    directory = tmp_path / "forward"
    extent = _cache_extent()
    cache_byte_count = extent + 1 if mutation == "beyond-extent" else MAXIMUM_JSON_BYTES + 1
    _retain_forward(directory, cache_byte_count)
    cache = directory / "outputs/activation_cache"
    if mutation == "tampered-byte":
        with cache.open("r+b") as artifact:
            artifact.seek(MAXIMUM_JSON_BYTES)
            artifact.write(b"\x01")
    # When: the completion reads the cache, or retention streams it before keeping its record.
    with pytest.raises(BenchmarkError) as refused, closing(FileStore(tmp_path)) as store:
        if reader == "completion":
            consume_completion(directory, generic=True)
        else:
            retain_payload_records(store, store.root / "forward")
    # Then: neither a filename nor a record admits bytes beyond the extent or changed bytes.
    assert refused.value.code == "BENCH_TRAIN_ARTIFACT"
    assert cache.exists() and not cache.with_name("activation_cache.record.json").exists()


def test_should_keep_json_budget_when_report_document_exceeds_16_mib(tmp_path: Path) -> None:
    # Given: an admitted forward whose JSON report is padded one byte past the JSON budget.
    directory = tmp_path / "forward"
    _retain_forward(directory, MAXIMUM_JSON_BYTES + 1)
    report = directory / "outputs/report.json"
    serialized = report.read_bytes()
    report.write_bytes(serialized + b" " * (MAXIMUM_JSON_BYTES + 1 - len(serialized)))
    # When: the completion consumes its final outputs.
    with pytest.raises(BenchmarkError) as refused:
        consume_completion(directory, generic=True)
    # Then: only the TensorPack cache streams; a JSON document keeps the 16 MiB refusal.
    assert refused.value.code == "BENCH_JSON_SIZE"
