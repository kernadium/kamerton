"""Large-batch forward inputs, targets and outputs: bounded by their admitted shape extent."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_inference_inputs import forward_fixture_limit
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    configuration,
    inference_configuration,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.ordinary.ordinary_train import consume_completion
from kamerton_benchmark.runtime.route_inputs import authenticated_reference
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.completion_bytes import forward_tensor_extent
from kamerton_benchmark.storage.payload_records import (
    record_path,
    recorded_identity,
    retain_payload_records,
)
from kamerton_benchmark.storage.store import FileStore

from inference.test_benchmark_inference_output_loss import _execution

_TENSORPACK = ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")
_CONTROL = ("kamerton:engine_protocol:1.0", "application/json")
# Derived: the smallest power-of-two batch whose width-32 FP32 rows exceed the 16 MiB JSON
# budget; the batch-size trial grows to at least this extent.
_LARGE_BATCH = 131072
# Derived: one 32-byte file header, one 32-byte record header, two u64 dimensions and a
# six-byte name ("input"/"output"/"target" pad to 64), plus 131072 x 32 FP32 values.
_WIDTH_32_EXTENT = 128 + _LARGE_BATCH * 32 * 4


def _profile() -> JsonObject:
    """A real profile reshaped to batch 131072 at widths 32; transport bytes stay synthetic."""
    root = Path(__file__).resolve().parents[4]
    profile = load_json(
        root / "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json", "unit shape"
    )
    profile["model_configuration"] = {
        "block_count": 1,
        "input_width": 32,
        "intermediate_width": 1,
        "model_width": 16,
        "output_bias": False,
        "output_width": 32,
        "rms_epsilon": 0.000001,
    }
    profile["workload_configuration"] = {
        "batch_size": _LARGE_BATCH,
        "loss_identity": "mean_squared_error",
    }
    profile["optimizer_configuration"] = None
    return profile


def _retain_forward(
    directory: Path, sizes: dict[str, int], *, verb: str = "forward"
) -> dict[str, Path]:
    """Write one completed request/report pair whose declared bytes match the files written."""
    sequence = "step_00000000_input" in sizes or "forward_sequence_control" in sizes
    roles = (
        ("parameters", "forward_sequence_control", "step_00000000_input")
        if sequence
        else ("parameters", "input")
    )
    payloads = {
        name: (b" " if name == "forward_sequence_control" else b"\0") * sizes.get(name, 16)
        for name in (*roles, "output")
    }
    inputs: list[JsonValue] = [
        artifact_reference(
            name,
            f"inputs/{name}",
            payloads[name],
            *(_CONTROL if name == "forward_sequence_control" else _TENSORPACK),
        )
        for name in roles
    ]
    request = ordinary_request(
        "test_only_large_forward_tensors",
        verb,
        _execution("fp32"),
        inference_configuration(_profile(), _execution("fp32")),
        (inputs, [output_declaration("output")]),
    )
    echoed = ("contract_id", "inputs", "request_id", "requested_execution")
    report: JsonObject = {
        **{field: request[field] for field in echoed},
        **dict.fromkeys(("capabilities", "error", "refusal")),
        "resolved_execution": request["requested_execution"],
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "exit_code": 0,
        "status": "success",
        "verb": verb,
        "outputs": [
            artifact_reference("output", "outputs/output", payloads["output"], *_TENSORPACK)
        ],
        "provenance": {
            "snapshots": [],
            "train_steps": [],
            **dict.fromkeys(("selftest", "source_state_configuration_sha256", "update_evidence")),
        },
    }
    (directory / "inputs").mkdir(parents=True)
    (directory / "outputs").mkdir()
    (directory / "request.json").write_bytes(canonical_json_bytes(request))
    (directory / "outputs/report.json").write_bytes(canonical_json_bytes(report))
    paths = {
        name: directory / ("outputs" if name == "output" else "inputs") / name for name in payloads
    }
    for name, payload in payloads.items():
        paths[name].write_bytes(payload)
    return paths


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        pytest.param("input", _WIDTH_32_EXTENT, id="input"),
        pytest.param("target", _WIDTH_32_EXTENT, id="regression-target"),
        pytest.param("output", _WIDTH_32_EXTENT, id="output"),
    ],
)
def test_should_derive_the_exact_tensorpack_extent_when_the_batch_is_131072(
    role: str, expected: int
) -> None:
    # Given: the batch-131072 width-32 forward model with its training-profile loss recipe.
    profile = _profile()
    # When: the one-record extent is derived from the admitted model and batch.
    extent = forward_tensor_extent(configuration(profile, _execution("fp32"), training=True), role)
    # Then: it is the exact encoded size, just over the 16 MiB JSON budget.
    assert extent == expected
    assert extent > MAXIMUM_JSON_BYTES


@pytest.mark.parametrize(
    "role",
    [
        pytest.param("input", id="input"),
        pytest.param("step_00000000_input", id="sequence-step-input"),
        pytest.param("output", id="output"),
    ],
)
def test_should_authenticate_a_large_forward_tensor_when_it_fits_its_shape_extent(
    tmp_path: Path, role: str
) -> None:
    # Given: a completed forward whose one tensor is one byte over 16 MiB, inside its extent.
    directory = tmp_path / "forward"
    paths = _retain_forward(directory, {role: MAXIMUM_JSON_BYTES + 1})
    digest = sha256_bytes(paths[role].read_bytes())
    with pytest.raises(BenchmarkError) as refused:
        read_regular_file(paths[role])
    assert refused.value.code == "BENCH_JSON_SIZE"
    # When: the ordinary completion streams it, then retained evidence keeps only its record.
    report = consume_completion(directory, generic=True)
    with closing(FileStore(tmp_path)) as store:
        retain_payload_records(store, store.root / "forward")
    record = recorded_identity(tmp_path, record_path(paths[role]))
    # Then: replay authenticates the same shape-bounded identity without retained bytes.
    assert report["status"] == "success"
    assert record["byte_count"] == MAXIMUM_JSON_BYTES + 1
    assert record["sha256"] == digest
    assert not paths[role].exists()
    assert consume_completion(directory, generic=True, accept_records=True) == report


@pytest.mark.parametrize(
    ("mutation", "reader", "code"),
    [
        pytest.param(
            "beyond-extent", "completion", "BENCH_TRAIN_ARTIFACT", id="beyond-extent-completion"
        ),
        pytest.param("beyond-extent", "record", "BENCH_TRAIN_ARTIFACT", id="beyond-extent-record"),
        pytest.param(
            "tampered-byte", "completion", "BENCH_TRAIN_ARTIFACT", id="tampered-byte-completion"
        ),
        pytest.param("tampered-byte", "record", "BENCH_TRAIN_ARTIFACT", id="tampered-byte-record"),
        pytest.param("training-verb", "record", "BENCH_PAYLOAD_RECORD", id="training-verb-record"),
    ],
)
def test_should_refuse_a_large_forward_input_when_size_bytes_or_verb_do_not_authenticate(
    tmp_path: Path, mutation: str, reader: str, code: str
) -> None:
    # Given: an input one byte beyond its extent, changed after the report, or in a train request.
    directory = tmp_path / "forward"
    size = _WIDTH_32_EXTENT + 1 if mutation == "beyond-extent" else MAXIMUM_JSON_BYTES + 1
    verb = "train" if mutation == "training-verb" else "forward"
    paths = _retain_forward(directory, {"input": size}, verb=verb)
    if mutation == "tampered-byte":
        with paths["input"].open("r+b") as artifact:
            artifact.seek(MAXIMUM_JSON_BYTES)
            artifact.write(b"\x01")
    # When: the completion reads the input, or retention streams it before keeping its record.
    with pytest.raises(BenchmarkError) as refused, closing(FileStore(tmp_path)) as store:
        if reader == "completion":
            consume_completion(directory, generic=True)
        else:
            retain_payload_records(store, store.root / "forward")
    # Then: neither a filename nor a training request earns the bytes a record.
    assert refused.value.code == code
    assert paths["input"].exists() and not record_path(paths["input"]).exists()


@pytest.mark.parametrize(
    "reader",
    [
        pytest.param("completion", id="completion"),
        pytest.param("inventory", id="inventory"),
    ],
)
def test_should_keep_the_json_budget_when_a_forward_control_exceeds_16_mib(
    tmp_path: Path, reader: str
) -> None:
    # Given: a forward whose JSON work control is one byte past the JSON budget.
    directory = tmp_path / "forward"
    paths = _retain_forward(directory, {"forward_sequence_control": MAXIMUM_JSON_BYTES + 1})
    # When: the completion or the retained-bundle inventory reads it.
    with pytest.raises(BenchmarkError) as refused:
        if reader == "completion":
            consume_completion(directory, generic=True)
        else:
            file_record(tmp_path, paths["forward_sequence_control"])
    # Then: only TensorPack tensors are shape-bounded; a JSON control keeps its 16 MiB refusal.
    assert refused.value.code == "BENCH_JSON_SIZE"


@pytest.mark.parametrize(
    ("case", "size"),
    [
        pytest.param("within-shape", _WIDTH_32_EXTENT, id="within-shape"),
        pytest.param("training-budget", _WIDTH_32_EXTENT, id="training-budget"),
        pytest.param("beyond-shape", _WIDTH_32_EXTENT + 1, id="beyond-shape"),
    ],
)
def test_should_read_a_workload_fixture_when_it_is_within_its_forward_shape_bound(
    tmp_path: Path, case: str, size: int
) -> None:
    # Given: a workload input fixture of the batch-131072 input extent or one byte more.
    payload = bytes(size)
    (tmp_path / "input.tensorpack").write_bytes(payload)
    reference: JsonObject = {
        "path": "input.tensorpack",
        "byte_count": size,
        "sha256": sha256_bytes(payload),
    }
    limit = forward_fixture_limit(_profile(), _execution("fp32"), "input")
    # When: the forward bound or the unchanged training/JSON budget reads it.
    if case == "within-shape":
        observed = authenticated_reference(tmp_path, reference, maximum_bytes=limit)
        # Then: the forward bound admits exactly the shape extent.
        assert observed == payload
        return
    with pytest.raises(BenchmarkError) as refused:
        if case == "training-budget":
            authenticated_reference(tmp_path, reference)
        else:
            authenticated_reference(tmp_path, reference, maximum_bytes=limit)
    # The default budget and a byte beyond the shape both refuse.
    assert limit == _WIDTH_32_EXTENT
    assert refused.value.code == "BENCH_JSON_SIZE"
