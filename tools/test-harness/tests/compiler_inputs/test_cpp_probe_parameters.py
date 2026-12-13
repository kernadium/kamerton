"""Large binary producer-probe custody; synthetic transport is not engine qualification."""

from __future__ import annotations

import os
import struct
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple
from unittest.mock import Mock

import pytest
from inference.test_benchmark_inference_initialization import _retain_large_initialization
from inference.test_benchmark_inference_initialization import (
    large_forward_parameters as large_parameters_fixture,
)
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
from kamerton_benchmark.measurement.measurement_work import (
    PreparationContext,
    StorageContext,
    prepare_workload,
)
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.ordinary.ordinary_train import consume_completion
from kamerton_benchmark.runtime import registered_runtime_probe
from kamerton_benchmark.runtime.forward_probe_request import prepare_probe_forward
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import source_projection
from kamerton_benchmark.storage.completion_bytes import prepare_completion
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from registered_runtimes.test_registered_runtime_probe import public_probe as public_probe_fixture
from registered_runtimes.test_registered_runtime_probe import (
    registered_source_git as source_git_fixture,
)

large_forward_parameters = large_parameters_fixture
public_probe = public_probe_fixture
registered_source_git = source_git_fixture


def _probe_inputs(
    root: Path, source: tuple[JsonObject, JsonObject, bytes]
) -> tuple[JsonObject, JsonObject]:
    initial, _reference = _retain_large_initialization(root, source)
    configuration = require_object(initial["configuration"], "configuration")
    input_bytes = b"TEST_ONLY_INPUT_CUSTODY_NOT_NUMERICAL_EVIDENCE"
    (root / "input.bin").write_bytes(input_bytes)
    profile: JsonObject = {
        "model_configuration": configuration["model_configuration"],
        "workload_configuration": {"batch_size": 1, "loss_identity": None},
        "optimizer_configuration": None,
        "steps": [
            {
                "input": {
                    "path": "input.bin",
                    "byte_count": len(input_bytes),
                    "sha256": sha256_bytes(input_bytes),
                }
            }
        ],
    }
    return profile, require_object(initial["requested_execution"], "execution")


@pytest.mark.parametrize(
    ("engine_id", "roles"),
    [("none", ("output", "activation_cache")), ("python_pytorch", ("output",))],
    ids=("ranked-with-cache", "eager-output"),
)
def test_should_copy_shape_bounded_probe_weights_when_the_json_reader_is_not_used(
    tmp_path: Path,
    large_forward_parameters: tuple[JsonObject, JsonObject, bytes],
    engine_id: str,
    roles: tuple[str, ...],
) -> None:
    # Given: a real canonical pack beyond 16 MiB, but no engine or timing invocation.
    initial = deepcopy(large_forward_parameters[0])
    if engine_id == "python_pytorch":
        route = require_object(initial["requested_execution"], "execution")
        route.update(
            engine_id=engine_id,
            backend_id="pytorch",
            provider_id="torch",
            target_id="cpu",
            device_id="cpu",
        )
        require_object(initial["configuration"], "configuration")["execution_configuration"] = route
    profile, execution = _probe_inputs(tmp_path, (initial, *large_forward_parameters[1:]))
    source = tmp_path / "preparation/outputs/initial_parameters"
    # The parent's reader fails on these actual bytes: a precondition of this test.
    with pytest.raises(BenchmarkError, match="file exceeds byte budget"):
        read_regular_file(source)
    # When: the probe's forward request is built from them.
    with closing(FileStore(tmp_path)) as store:
        prepare_probe_forward(
            tmp_path, StorageContext(store, store.root), profile, execution, engine_id=engine_id
        )
    # Then: independent exact bytes and declarations, without changing any small-file cap.
    retained = tmp_path / "forward/inputs/parameters"
    assert retained.read_bytes() == large_forward_parameters[2]
    assert retained.stat().st_ino != source.stat().st_ino
    assert retained.stat().st_nlink == source.stat().st_nlink == 1
    request = load_json(tmp_path / "forward/request.json", "probe request")
    assert (
        tuple(
            require_object(row, "output")["name"]
            for row in require_array(request["expected_outputs"], "declared outputs")
        )
        == roles
    )
    parameter = require_object(require_array(request["inputs"], "inputs")[0], "parameters")
    assert parameter["byte_count"] == str(retained.stat().st_size)
    assert parameter["sha256"] == sha256_bytes(large_forward_parameters[2])
    configuration = require_object(request["configuration"], "configuration")
    assert configuration["optimizer_configuration"] is None
    assert MAXIMUM_JSON_BYTES == 16 * 1024 * 1024


@pytest.mark.parametrize(
    "fault",
    ["digest", "extent", "model", "media", "undeclared", "symlink", "hardlink"],
    ids=["digest", "extent", "model", "media", "undeclared", "symlink", "hardlink"],
)
def test_should_refuse_probe_weight_copy_when_shape_or_source_identity_is_invalid(
    tmp_path: Path,
    large_forward_parameters: tuple[JsonObject, JsonObject, bytes],
    fault: str,
) -> None:
    # Given: one changed source fact; the production admission and copy owners are not mocked.
    profile, execution = _probe_inputs(tmp_path, large_forward_parameters)
    report_path = tmp_path / "preparation/outputs/report.json"
    report = load_json(report_path, "init report")
    reference = require_object(require_array(report["outputs"], "outputs")[0], "parameters")
    source = tmp_path / "preparation/outputs/initial_parameters"
    if fault == "digest":
        reference["sha256"] = "f" * 64
    elif fault == "extent":
        reference["byte_count"] = str(source.stat().st_size + 1)
    elif fault == "model":
        require_object(profile["model_configuration"], "model")["input_width"] = 1
    elif fault == "media":
        reference["media_type"] = "application/json"
    elif fault == "undeclared":
        # Same bytes at a path the init request never declared: only that binding refuses it.
        source.with_name("undeclared").write_bytes(source.read_bytes())
        reference["path"] = "outputs/undeclared"
    elif fault == "symlink":
        source.rename(source.with_name("original"))
        source.symlink_to("original")
    else:
        os.link(source, source.with_name("alias"))
    report_path.write_bytes(canonical_json_bytes(report))
    # When: the probe's forward request is built.
    # Then: no successful request is published from unauthenticated weights.
    with closing(FileStore(tmp_path)) as store, pytest.raises(BenchmarkError):
        prepare_probe_forward(
            tmp_path, StorageContext(store, store.root), profile, execution, engine_id="none"
        )
    assert not (tmp_path / "forward/request.json").exists()


class _ReboundProbe(NamedTuple):
    """A public probe whose forward request is rebound to the large retained parameters."""

    query: RuntimeQuery
    forward: Path
    retained: Path
    report: JsonObject
    execution: JsonObject
    source: JsonObject


def _rebound_probe(
    public_probe: tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path],
    large_forward_parameters: tuple[JsonObject, JsonObject, bytes],
) -> _ReboundProbe:
    """Retain the large parameters in a synthetic public-protocol report, rebinding its input.

    Rebinding a larger input tests transport only; the fake engine did not compute it.
    """
    query, _cell, _identity, directory = public_probe
    forward = directory / "forward"
    request = load_json(forward / "request.json", "synthetic request")
    report = load_json(forward / "outputs/report.json", "synthetic report")
    initial, _reference, payload = large_forward_parameters
    require_object(request["configuration"], "configuration")["model_configuration"] = deepcopy(
        require_object(initial["configuration"], "large configuration")["model_configuration"]
    )
    parameters = next(
        require_object(row, "input")
        for row in require_array(request["inputs"], "inputs")
        if require_object(row, "input")["name"] == "parameters"
    )
    parameters.update(byte_count=str(len(payload)), sha256=sha256_bytes(payload))
    retained = forward / str(parameters["path"])
    retained.write_bytes(payload)
    report.update(
        inputs=deepcopy(request["inputs"]),
        request_sha256=sha256_bytes(canonical_json_bytes(request)),
    )
    (forward / "request.json").write_bytes(canonical_json_bytes(request))
    (forward / "outputs/report.json").write_bytes(canonical_json_bytes(report))
    source = source_projection(load_json(directory / "source.json", "source"))
    execution = require_object(request["requested_execution"], "execution")
    return _ReboundProbe(query, forward, retained, report, execution, source)


def test_should_replay_probe_snapshot_when_parameters_are_large_without_size_exemption(
    public_probe: tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path],
    large_forward_parameters: tuple[JsonObject, JsonObject, bytes],
) -> None:
    # Given: a synthetic public-protocol report, retaining its producer, route and snapshot checks.
    probe = _rebound_probe(public_probe, large_forward_parameters)
    # When: the snapshot producer is replayed over the retained parameters.
    # Then: the completion and the producer identity match the report.
    assert consume_completion(probe.forward, generic=True) == probe.report
    observed = registered_runtime_probe._snapshot_producer(
        probe.forward, probe.execution, probe.source
    )
    provenance = require_object(probe.report["provenance"], "provenance")
    snapshot = require_object(require_array(provenance["snapshots"], "snapshots")[0], "snapshot")
    assert observed == snapshot["producer_identity"]
    assert probe.query.root.exists() and MAXIMUM_JSON_BYTES == 16 * 1024 * 1024


def test_should_refuse_probe_snapshot_when_a_large_parameter_byte_is_changed(
    public_probe: tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path],
    large_forward_parameters: tuple[JsonObject, JsonObject, bytes],
) -> None:
    # Given: the same rebound probe, with one retained parameter byte changed.
    probe = _rebound_probe(public_probe, large_forward_parameters)
    with probe.retained.open("r+b") as stream:
        stream.write(b"X")
    # When: the snapshot producer is replayed over the retained parameters.
    # Then: the changed binary is refused by its artifact identity.
    with pytest.raises(BenchmarkError, match="artifact identity differs"):
        registered_runtime_probe._snapshot_producer(probe.forward, probe.execution, probe.source)
    assert probe.query.root.exists() and MAXIMUM_JSON_BYTES == 16 * 1024 * 1024


def _large_training_probe_fixture(
    tmp_path: Path, large_forward_parameters: tuple[JsonObject, JsonObject, bytes]
) -> tuple[JsonObject, BenchmarkCell, bytes]:
    initial, _reference, param_payload = large_forward_parameters
    config = deepcopy(require_object(initial["configuration"], "configuration"))
    execution = deepcopy(require_object(initial["requested_execution"], "execution"))
    seed_bytes = b'{"seed":1}'
    scenario_bytes = b'{"scenario":"synthetic"}'
    step_bytes = b"STEP"
    for name, body in (
        ("seed.json", seed_bytes),
        ("scenario.json", scenario_bytes),
        ("step.tpk", step_bytes),
    ):
        (tmp_path / name).write_bytes(body)

    def ref(name: str, body: bytes) -> JsonObject:
        return {"path": name, "byte_count": len(body), "sha256": sha256_bytes(body)}

    profile: JsonObject = {
        "schema": "kamerton.benchmark-workload/v1",
        "model_configuration": config["model_configuration"],
        "workload_configuration": {"batch_size": 1, "loss_identity": "mean_squared_error"},
        "optimizer_configuration": {
            "optimizer_variant": "adamw32",
            "learning_rate": float(struct.unpack("<f", struct.pack("<f", 0.01))[0]),
            "beta_one": float(struct.unpack("<f", struct.pack("<f", 0.9))[0]),
            "beta_two": float(struct.unpack("<f", struct.pack("<f", 0.999))[0]),
            "optimizer_epsilon": float(struct.unpack("<f", struct.pack("<f", 1e-8))[0]),
            "weight_decay": float(struct.unpack("<f", struct.pack("<f", 0.1))[0]),
            "variant_payload": {},
        },
        "initialization_input": ref("seed.json", seed_bytes),
        "scenario_manifest": ref("scenario.json", scenario_bytes),
        "steps": [
            {"input": ref("step.tpk", step_bytes), "target": ref("step.tpk", step_bytes)},
            {"input": ref("step.tpk", step_bytes), "target": ref("step.tpk", step_bytes)},
        ],
    }
    cell = BenchmarkCell(
        cell_id="train-cell",
        engine_id=str(execution["engine_id"]),
        backend_id=str(execution["backend_id"]),
        profile_id="synthetic",
        operation="train",
        phase_id="training",
        requested_execution=execution,
        estimated_memory_bytes=0,
        iteration_batch_size=1,
        route_binding={},
        training_profile={},
        timeout_seconds=30,
        preparation_timeout_seconds=30,
    )
    return profile, cell, param_payload


def _execute_probe_init(
    root_dir: Path, param_payload: bytes, *, with_optimizer_state: bool
) -> JsonObject:
    outputs = root_dir / "preparation/outputs"
    (outputs / "initial_parameters").write_bytes(param_payload)
    (outputs / "initialization_record").write_bytes(b'{"init":"ok"}')
    if with_optimizer_state:
        # Declared training TensorPacks stream within exact canonical extents, whereas
        # non-TensorPack optimizer JSON outputs keep the strict 16 MiB buffered JSON budget.
        (outputs / "initial_optimizer_state").write_bytes(b"\x00" * (MAXIMUM_JSON_BYTES + 64))
        (outputs / "initial_neuron_reset_ledger").write_bytes(b'{"ledger":"ok"}')
        (outputs / "initial_optimizer_state_tensorpack").write_bytes(
            b"\x00" * (MAXIMUM_JSON_BYTES + 64)
        )
    (outputs / "report.json").write_bytes(b'{"status":"success"}')
    prep_fd = os.open(root_dir / "preparation", os.O_RDONLY | os.O_DIRECTORY)
    try:
        plan = prepare_completion(prep_fd, stream_states=False)
        try:
            completed = plan.consume()
            completed.close()
        finally:
            plan.close()
    finally:
        os.close(prep_fd)
    return {"kind": "result", "exit_code": 0, "status": "succeeded"}


def test_should_omit_optimizer_state_from_probe_init_when_probing_a_large_training_cell(
    tmp_path: Path,
    large_forward_parameters: tuple[JsonObject, JsonObject, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a training cell whose optimizer state exceeds 16 MiB, without state streaming.
    profile, cell, param_payload = _large_training_probe_fixture(tmp_path, large_forward_parameters)
    monkeypatch.setattr(
        "kamerton_benchmark.measurement.measurement_work.authenticate_workload",
        lambda *_args, **_kwargs: profile,
    )
    monkeypatch.setattr(
        "kamerton_benchmark.measurement.measurement_work.consume_completion",
        lambda *_args, **_kwargs: None,
    )
    probe_dir, train_dir = tmp_path / "probe-run", tmp_path / "train-run"
    probe_dir.mkdir()
    train_dir.mkdir()
    probe_worker = Mock(spec=WorkerClient)
    probe_worker.execute.side_effect = lambda *_a, **_k: _execute_probe_init(
        probe_dir, param_payload, with_optimizer_state=False
    )
    train_worker = Mock(spec=WorkerClient)
    train_worker.execute.side_effect = lambda *_a, **_k: _execute_probe_init(
        train_dir, param_payload, with_optimizer_state=True
    )

    # When: prepare_workload runs with forward_probe=True vs regular non-streamed training init.
    with closing(FileStore(probe_dir)) as store:
        prepare_workload(
            tmp_path,
            StorageContext(store, store.root),
            cell,
            PreparationContext(
                probe_worker,
                {"workload_steps": 2, "inference_cycle_length": 1},
                forward_probe=True,
            ),
        )
    with closing(FileStore(train_dir)) as store, pytest.raises(BenchmarkError) as refusal:
        prepare_workload(
            tmp_path,
            StorageContext(store, store.root),
            cell,
            PreparationContext(
                train_worker,
                {"workload_steps": 2, "inference_cycle_length": 1},
                forward_probe=False,
            ),
        )

    # Then: forward_probe omits optimizer state and succeeds; regular training init requests
    # optimizer outputs and still refuses an oversized non-TensorPack optimizer JSON output.
    probe_request = load_json(probe_dir / "preparation/request.json", "probe init request")
    output_names = [
        require_object(item, "output")["name"]
        for item in require_array(probe_request["expected_outputs"], "expected outputs")
    ]
    assert output_names == ["initial_parameters", "initialization_record"]
    assert require_object(probe_request["configuration"], "config")["optimizer_configuration"] is (
        None
    )
    train_request = load_json(train_dir / "preparation/request.json", "train init request")
    train_output_names = [
        require_object(item, "output")["name"]
        for item in require_array(train_request["expected_outputs"], "expected outputs")
    ]
    assert "initial_optimizer_state" in train_output_names
    assert "initial_optimizer_state_tensorpack" in train_output_names
    train_config = require_object(train_request["configuration"], "config")
    assert train_config["optimizer_configuration"] is not None
    assert refusal.value.code == "BENCH_JSON_SIZE"
    assert "outputs/initial_optimizer_state" in str(refusal.value)
    assert f"budget {MAXIMUM_JSON_BYTES} bytes" in str(refusal.value)
