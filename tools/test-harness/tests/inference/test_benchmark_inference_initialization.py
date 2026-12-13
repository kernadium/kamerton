"""Weights-only ordinary init reuses its public two-artifact contract, not training state."""

from __future__ import annotations

import os
from contextlib import closing
from copy import deepcopy
from math import prod
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from forward_session.support import time_budget_parameters
from kamerton_benchmark.adaptive.adaptive_parameters import MAXIMUM_EVIDENCE_BYTES
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_execution
from kamerton_benchmark.measurement.measurement_completion import validate_ordinary_document
from kamerton_benchmark.measurement.measurement_execution import (
    MeasurementContext,
    prepare_measurement_observations,
)
from kamerton_benchmark.measurement.measurement_parameters import STATE_RECORDS_MODE
from kamerton_benchmark.measurement.measurement_work import StorageContext, copy_forward_parameters
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.ordinary import ordinary_train
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    inference_configuration,
    initialization_outputs,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.ordinary.ordinary_train import (
    _authenticate_input,
    consume_completion,
    verify_report_envelope,
)
from kamerton_benchmark.storage import completion_bytes
from kamerton_benchmark.storage.completion_bytes import (
    forward_parameter_identity,
    forward_parameter_limit,
)
from kamerton_benchmark.storage.payload_records import retain_payload_records
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_canonical.configuration import (
    parse_configuration,
    plan_parameter_shapes,
    validate_configuration,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
    tensorpack_extent,
)

from inference.test_benchmark_inference_output_loss import _execution


def _request() -> JsonObject:
    root = Path(__file__).resolve().parents[4]
    profile = load_json(
        root / "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json", "unit shape"
    )
    return ordinary_request(
        "test_only_weights_init",
        "init",
        _execution("fp32"),
        inference_configuration(profile, _execution("fp32"), initialize=True),
        (
            [
                artifact_reference(
                    "initialization_input",
                    "inputs/seed",
                    b"TEST_ONLY_SEED",
                    "kamerton:engine_protocol:1.0",
                    "application/json",
                )
            ],
            [
                row
                for row in initialization_outputs()
                if require_object(row, "output")["name"]
                in {"initial_parameters", "initialization_record"}
            ],
        ),
    )


def _report(request: JsonObject) -> JsonObject:
    return {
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
        "verb": "init",
        "outputs": [
            dict(require_object(row, "declaration"), byte_count="1", sha256="a" * 64)
            for row in require_array(request["expected_outputs"], "declarations")
        ],
        "provenance": {
            "snapshots": [],
            "train_steps": [],
            "selftest": None,
            "source_state_configuration_sha256": None,
            "update_evidence": None,
        },
    }


@pytest.fixture(scope="module")
def large_forward_parameters() -> tuple[JsonObject, JsonObject, bytes]:
    """A real canonical FP32 pack, but synthetic transport evidence, never engine numerics."""
    request = _request()
    configuration = require_object(request["configuration"], "configuration")
    configuration["model_configuration"] = {
        "block_count": 1,
        "input_width": 262144,
        "intermediate_width": 1,
        "model_width": 16,
        "output_bias": False,
        "output_width": 1,
        "rms_epsilon": 0.000001,
    }
    serialized = canonical_json_bytes(configuration)
    admitted = validate_configuration(
        parse_configuration(
            serialized,
            expected_byte_count=len(serialized),
            expected_sha256=sha256_bytes(serialized),
        )
    )
    shapes = tuple(plan_parameter_shapes(admitted.model_configuration))
    extent, count, payload_bytes = tensorpack_extent(
        (row.name.canonical_name, 4, row.shape.dimensions) for row in shapes
    )
    payload = encode_tensor_records(
        (
            TensorRecord(
                name=row.name.canonical_name,
                dtype=TensorDType.FP32,
                shape=row.shape.dimensions,
                payload=bytes(prod(row.shape.dimensions) * 4),
            )
            for row in shapes
        ),
        TensorPackResourceBudget(
            maximum_file_byte_count=extent,
            maximum_tensor_count=count,
            maximum_total_payload_byte_count=payload_bytes,
        ),
    )
    reference = artifact_reference(
        "initial_parameters",
        "outputs/initial_parameters",
        payload,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    )
    assert len(payload) == extent > MAXIMUM_JSON_BYTES
    return request, reference, payload


def _retain_large_initialization(
    root: Path, source: tuple[JsonObject, JsonObject, bytes]
) -> tuple[JsonObject, JsonObject]:
    request, reference, payload = deepcopy(source)
    report = _report(request)
    record = b"{}"
    report["outputs"] = [
        reference,
        artifact_reference(
            "initialization_record",
            "outputs/initialization_record",
            record,
            "kamerton:initialization:1.0",
            "application/json",
        ),
    ]
    with closing(FileStore(root)) as store:
        directory = store.root / "preparation"
        store.create_once_json(directory / "request.json", request)
        store.create_once_bytes(directory / "inputs/seed", b"TEST_ONLY_SEED")
        store.create_once_bytes(directory / "outputs/initial_parameters", payload)
        store.create_once_bytes(directory / "outputs/initialization_record", record)
        store.create_once_json(directory / "outputs/report.json", report)
    return request, reference


@pytest.fixture
def observed_init_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[int | None], list[bool]]:
    """Observe actual descriptor ownership and admitted input mode without changing transport."""
    streamed_descriptors: list[int | None] = []
    stream = completion_bytes.read_streamed_file

    def retain_descriptor(
        path: str, parent_fd: int, leaf: str, *, maximum_bytes: int | None = None
    ) -> completion_bytes.CapturedFile:
        captured = stream(path, parent_fd, leaf, maximum_bytes=maximum_bytes)
        streamed_descriptors.append(captured.streamed_descriptor)
        return captured

    monkeypatch.setattr(completion_bytes, "read_streamed_file", retain_descriptor)
    authenticate = ordinary_train._authenticate_input
    input_modes: list[bool] = []

    def authenticate_ordinary(
        root_fd: int,
        reference: JsonObject,
        *,
        stream_states: bool = False,
        request: JsonObject | None = None,
    ) -> None:
        input_modes.append(stream_states)
        authenticate(root_fd, reference, stream_states=stream_states, request=request)

    monkeypatch.setattr(ordinary_train, "_authenticate_input", authenticate_ordinary)
    return streamed_descriptors, input_modes


def test_should_copy_independent_large_forward_masters_when_a_correctness_sample_reads_them(
    tmp_path: Path,
    large_forward_parameters: tuple[JsonObject, JsonObject, bytes],
    observed_init_streaming: tuple[list[int | None], list[bool]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a shape-exact >16 MiB canonical pack and ordinary init envelope, no engine launched.
    initial, reference = _retain_large_initialization(tmp_path, large_forward_parameters)
    streamed_descriptors, input_modes = observed_init_streaming
    completion = consume_completion(tmp_path / "preparation", generic=True)
    assert require_array(completion["outputs"], "outputs")[0] == reference
    assert input_modes == [False]  # A streamed init output grants no input-role exemption.
    assert len(streamed_descriptors) == 1
    streamed_descriptor = streamed_descriptors[0]
    assert streamed_descriptor is not None
    with pytest.raises(OSError):
        os.fstat(streamed_descriptor)
    sample = tmp_path / "samples/test_only_large_forward"
    inputs: list[JsonValue] = []
    with closing(FileStore(tmp_path)) as store:
        owned_sample = store.root / "samples/test_only_large_forward"
        copy_forward_parameters(StorageContext(store, owned_sample), tmp_path, reference, inputs)
        configuration = require_object(initial["configuration"], "configuration")
        configuration["workload_configuration"] = {"batch_size": 1, "loss_identity": None}
        request = ordinary_request(
            "test_only_large_forward",
            "forward",
            _execution("fp32"),
            configuration,
            (inputs, [output_declaration("output")]),
        )
        store.create_once_json(owned_sample / "request.json", request)
    # When: ordinary and records-only input authentication read the copied masters.
    descriptor = os.open(sample, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _authenticate_input(descriptor, require_object(inputs[0], "input"), request=request)
        with monkeypatch.context() as patch:

            def forbidden(*_arguments: object) -> None:
                pytest.fail("records-only transient input acquired a retained-evidence shape cap")

            patch.setattr(ordinary_train, "forward_parameter_identity", forbidden)
            _authenticate_input(
                descriptor, require_object(inputs[0], "input"), stream_states=True, request=request
            )
    finally:
        os.close(descriptor)
    # Then: copies remain singly linked, distinct inodes; the general JSON reader still refuses.
    original = tmp_path / "preparation/outputs/initial_parameters"
    retained = sample / "inputs/parameters"
    assert original.stat().st_ino != retained.stat().st_ino
    assert original.stat().st_nlink == retained.stat().st_nlink == 1
    with pytest.raises(BenchmarkError) as refused:
        read_regular_file(retained)
    assert refused.value.code == "BENCH_JSON_SIZE"


@pytest.mark.parametrize(
    "mutation",
    ["digest", "path", "media", "shape", "optimizer", "symlink", "hardlink", "extent"],
    ids=["digest", "path", "media", "shape", "optimizer", "symlink", "hardlink", "extent"],
)
def test_should_refuse_large_master_inventory_when_request_or_bytes_do_not_authenticate(
    tmp_path: Path, large_forward_parameters: tuple[JsonObject, JsonObject, bytes], mutation: str
) -> None:
    # Given: retained transport fixtures with a planted request/identity mutation, not engine data.
    request, _reference = _retain_large_initialization(tmp_path, large_forward_parameters)
    directory = tmp_path / "preparation"
    report = load_json(directory / "outputs/report.json", "report")
    reference = require_object(require_array(report["outputs"], "outputs")[0], "parameter")
    configuration = require_object(request["configuration"], "configuration")
    if mutation == "digest":
        reference["sha256"] = "a" * 64
    elif mutation == "path":
        reference["path"] = "outputs/not_declared"
    elif mutation == "media":
        reference["media_type"] = "application/json"
    elif mutation == "shape":
        require_object(configuration["model_configuration"], "model")["input_width"] = 1
    elif mutation == "optimizer":
        configuration["optimizer_configuration"] = {"TEST_ONLY": True}
    elif mutation == "symlink":
        original = directory / "outputs/initial_parameters"
        original.rename(directory / "outputs/original_parameters")
        original.symlink_to("original_parameters")
    elif mutation == "hardlink":
        os.link(directory / "outputs/initial_parameters", directory / "outputs/aliased_parameters")
    else:
        with (directory / "outputs/initial_parameters").open("ab") as artifact:
            artifact.write(b"\x00")
    (directory / "request.json").write_bytes(canonical_json_bytes(request))
    (directory / "outputs/report.json").write_bytes(canonical_json_bytes(report))
    # When: payload records are retained from the mutated preparation.
    # Then: a familiar filename never earns a record; the bytes and declaration must match.
    with closing(FileStore(tmp_path)) as store, pytest.raises(BenchmarkError):
        retain_payload_records(store, store.root / "preparation")
    assert not any(directory.rglob("*.record.json"))


def test_should_bound_masters_by_their_exact_extent_when_the_model_exceeds_128_mib(
    large_forward_parameters: tuple[JsonObject, JsonObject, bytes],
) -> None:
    # Given: an admitted model whose first FP32 matrix alone exceeds the retained-evidence total.
    request, reference, _payload = deepcopy(large_forward_parameters)
    model = require_object(
        require_object(request["configuration"], "configuration")["model_configuration"], "model"
    )
    model["input_width"] = 2147483647
    # When: the shape bound is computed without allocating the declared parameter artifact.
    limit = forward_parameter_limit(request, reference)
    # Then: the read is bounded by the exact model extent; such masters are retained only as
    # their record, so the unchanged 128 MiB total still bounds what a bundle keeps.
    # derived: the FP32 input projection alone is input_width x model_width (16) x 4 bytes.
    assert limit is not None and limit > 2147483647 * 16 * 4 > MAXIMUM_EVIDENCE_BYTES
    assert forward_parameter_identity(*large_forward_parameters[:2])[0] > MAXIMUM_JSON_BYTES


def test_should_admit_joined_weights_init_when_no_optimizer_state_is_requested() -> None:
    # Given: An explicit synthetic public envelope, not actual engine or numerical evidence.
    request = _request()
    report = _report(request)

    # When: The same production decoder verifies the supervised ordinary init completion.
    verify_report_envelope(request, report)

    # Then: Exactly parameters/record are admitted, without fabricated optimizer artifacts.
    assert [
        require_object(row, "output")["name"] for row in require_array(report["outputs"], "outputs")
    ] == [
        "initial_parameters",
        "initialization_record",
    ]
    assert (
        require_object(request["configuration"], "configuration")["optimizer_configuration"] is None
    )


@pytest.mark.parametrize(
    "mutation, message",
    (
        pytest.param(
            "role", "weights-only init output roles differ", id="optimizer-role-in-two-output-init"
        ),
        pytest.param(
            "optimizer",
            "two-output init must not select an optimizer",
            id="optimizer-selected-without-state",
        ),
    ),
)
def test_should_refuse_exact_init_contract_when_two_outputs_do_not_describe_weights_only(
    mutation: str, message: str
) -> None:
    # Given: A valid no-optimizer envelope with one planted init contract mismatch.
    request = _request()
    if mutation == "role":
        declaration = require_object(
            require_array(request["expected_outputs"], "declarations")[1], "declaration"
        )
        declaration["name"] = "initial_optimizer_state"
    else:
        require_object(request["configuration"], "configuration")["optimizer_configuration"] = {
            "TEST_ONLY": True
        }

    # When: Admission checks exact role/configuration semantics before any artifact or child launch.
    with pytest.raises(BenchmarkError, match=message) as failure:
        validate_ordinary_document(Path(__file__).resolve().parents[4], request, report=False)

    # Then: Neither a new optimizer mode nor a relaxed output denominator is inferred.
    assert failure.value.code == "BENCH_PUBLIC_SCHEMA"


@pytest.mark.parametrize(
    "support, expected_calls",
    (
        pytest.param(None, [], id="absent-support-before-init"),
        pytest.param({"status": "not_started"}, [], id="nonaffirmative-before-init"),
        pytest.param(
            {"status": "implemented"},
            ["prepare", "collect", "memory"],
            id="affirmative-initializes",
        ),
    ),
)
def test_should_initialize_only_after_discovery_when_resident_support_is_affirmative(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    support: JsonObject | None,
    expected_calls: list[str],
) -> None:
    # Given: a synthetic route discovery at the real pre-initialization orchestration seam.
    calls: list[str] = []
    profile: JsonObject = {"TEST_ONLY": "prepared profile"}
    context = MeasurementContext(
        root=tmp_path,
        store=cast(FileStore, object()),
        bundle=tmp_path,
        plan=cast(
            BenchmarkPlan,
            SimpleNamespace(
                measurement_parameters=time_budget_parameters()
                | {"state_retention": STATE_RECORDS_MODE},
                report_kind="benchmark",
            ),
        ),
        worker=cast(WorkerClient, SimpleNamespace(enable_measurement_state_records=lambda: None)),
        cell=cast(BenchmarkCell, SimpleNamespace(operation="forward")),
        profile={},
        expected={},
        binding={},
        lock=None,
        attempt_id="TEST_ONLY",
        session_start={},
    )
    monkeypatch.setattr(measurement_execution, "probe_route", lambda *_arguments: support)

    def prepare(*_arguments: object) -> JsonObject:
        calls.append("prepare")
        return profile

    def collect(prepared: MeasurementContext) -> JsonObject:
        assert prepared.profile == profile
        calls.append("collect")
        return {"TEST_ONLY": "collected"}

    def memory(prepared: MeasurementContext, observations: JsonObject) -> None:
        assert prepared.profile == profile and observations["TEST_ONLY"] == "collected"
        calls.append("memory")

    monkeypatch.setattr(measurement_execution, "prepare_workload", prepare)
    monkeypatch.setattr(measurement_execution, "collect_measurement", collect)
    monkeypatch.setattr(measurement_execution, "collect_memory_run", memory)
    # When: authenticated discovery is interpreted before workload preparation or sampling.
    observed = prepare_measurement_observations(context)
    # Then: nonaffirmative support creates only a terminal observation, never engine work.
    assert calls == expected_calls
    assert observed["resident_forward_sequence"] == support
    if not expected_calls:
        assert all(
            observed[name] == []
            for name in ("warmup", "pairs", "correctness_samples", "ipc_diagnostics")
        )
