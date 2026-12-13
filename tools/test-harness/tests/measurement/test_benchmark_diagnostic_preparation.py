"""Original tiny bytes become diagnostic workload inputs, never numerical qualification."""

from __future__ import annotations

import shutil
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import NoReturn, cast

import numpy as np
import pytest
from benchmark_registered_runtime_support import registered_repository
from benchmark_support import _EXECUTION
from kamerton_benchmark.forward_session.workload_profile import (
    WorkloadProfile,
    load_workload_profile,
    materialize_workload_profile,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    require_string,
)
from kamerton_benchmark.measurement.measurement_work import (
    PreparationContext,
    StorageContext,
    authenticate_workload,
    prepare_workload,
    validate_diagnostic_scope,
)
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.ordinary.ordinary_requests import initialization_outputs
from kamerton_benchmark.runtime import registered_runtime_probe
from kamerton_benchmark.runtime.route_inputs import authenticated_reference
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_canonical.runner.scenarios.scenario_generation import scenario_definition
from kamerton_canonical.tensorpack import TensorDType, TensorPackResourceBudget, decode_tensorpack
from ordinary_preparation_support import (
    PROFILE,
    materialize_diagnostic_workload,
    tiny_fixture_bytes,
)

from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

registered_source_git = source_git_fixture
_ORDERED_STEPS = 20


def _network_profile(root: Path, network: str) -> Path:
    relative = Path("benchmarks/profiles") / (network.replace("_", "-") + "-batch1.json")
    path = root / relative
    path.parent.mkdir(parents=True)
    path.write_bytes((Path(__file__).resolve().parents[4] / relative).read_bytes())
    return path


@pytest.mark.parametrize(
    "network,parameter_count",
    [("network_1", 8_473_600), ("network_2", 75_535_872)],
    ids=["network-1", "network-2"],
)
def test_should_materialize_frozen_network_operands_when_parameters_and_answers_are_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, network: str, parameter_count: int
) -> None:
    # Given: frozen network profiles with matrix ops blocked to forbid parameter execution.
    def no_matrix(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("diagnostic operand preparation must not execute a matrix operation")

    for name in ("matmul", "dot", "einsum"):
        monkeypatch.setattr(np, name, no_matrix)
    trees: list[dict[str, bytes]] = []
    # When: each profile is materialized into both parent-rooted and destination-rooted stores.
    for name in ("parent", "rooted"):
        root = tmp_path / name
        path = _network_profile(root, network)
        profile = load_workload_profile(root, path)
        assert profile.parameter_count == parameter_count and profile.network_id == network
        relative = Path("build/diagnostic/network")
        destination = root / relative
        with closing(FileStore(destination.parent if name == "parent" else destination)) as store:
            reference = materialize_workload_profile(
                root, store, relative, profile, step_count=_ORDERED_STEPS
            )
            _assert_network_operands(root, profile, reference)
            trees.append({item.name: item.read_bytes() for item in destination.iterdir()})
    # Then: both stores produce identical diagnostic operand trees without matrix operations.
    assert trees[0] == trees[1]
    assert set(trees[0]) == {
        "profile.json",
        "seed.json",
        "freeze.json",
        "input.tpk",
        "target.tpk",
        "descriptor.json",
        "workload.json",
    }


def _assert_network_operands(root: Path, profile: WorkloadProfile, reference: JsonObject) -> None:
    cell = replace(
        diagnostic_cell(reference), operation="forward", route_binding={"qualification": None}
    )
    workload = authenticate_workload(
        root, cell, {"workload_steps": 20, "inference_cycle_length": 1}
    )
    validate_diagnostic_scope(root, (cell,))
    descriptor = load_json(
        root / str(require_object(workload["scenario_manifest"], "descriptor")["path"]),
        "descriptor",
    )
    assert descriptor["diagnostic_id"] == profile.diagnostic_id
    assert descriptor["network_id"] == profile.network_id
    assert descriptor["parameter_count"] == profile.parameter_count
    source = scenario_definition("2a")
    assert descriptor["fixture_source_scenario"] == "2a"
    assert descriptor["input_stream_id"] == str(source.input_stream_id)
    assert descriptor["target_stream_id"] == str(source.target_stream_id)
    assert "existing_2a_streams" in profile.diagnostic_id
    assert descriptor["canonical_case"] is False and descriptor["qualification"] is None
    assert (
        descriptor["accepted_baseline"] is False and descriptor["cross_engine_comparison"] is False
    )
    steps = require_array(workload["steps"], "steps")
    assert len(steps) == _ORDERED_STEPS and all(value == steps[0] for value in steps)
    for role, shape in (("input", (1, 32)), ("target", (1, 1))):
        operand = require_object(require_object(steps[0], "step")[role], "operand")
        payload = authenticated_reference(root, operand)
        records = decode_tensorpack(
            payload,
            expected_sha256=require_string(operand["sha256"], "operand digest"),
            resource_budget=TensorPackResourceBudget(
                maximum_file_byte_count=len(payload),
                maximum_tensor_count=1,
                maximum_total_payload_byte_count=len(payload),
            ),
        )
        assert len(records) == 1 and records[0].name == role
        assert records[0].shape == shape and records[0].dtype is TensorDType.FP32
    freeze = load_json(
        root / str(require_object(workload["freeze_selection"], "freeze")["path"]), "freeze"
    )
    assert freeze == {"frozen_cohort_ordinals": []}
    seed = load_json(
        root / str(require_object(workload["initialization_input"], "seed")["path"]), "seed"
    )
    assert seed["parameter_seed"] == f"0x{source.initialization_input.parameter_seed:016x}"


@pytest.mark.parametrize(
    "fault",
    ["network", "width", "blocks", "bias", "batch", "loss", "extra"],
    ids=["network", "width", "blocks", "bias", "batch", "loss", "extra"],
)
def test_should_refuse_unapproved_profile_when_diagnostic_work_is_requested(
    tmp_path: Path, fault: str
) -> None:
    # Given: a network profile mutated with one unapproved diagnostic field fault.
    path = _network_profile(tmp_path, "network_1")
    document = load_json(path, "profile")
    model = require_object(document["model_configuration"], "model")
    workload = require_object(document["workload_configuration"], "workload")
    if fault == "network":
        document["network_id"] = "network_3"
    elif fault == "width":
        model["model_width"] = 513
    elif fault == "blocks":
        model["block_count"] = 3
    elif fault == "bias":
        model["output_bias"] = True
    elif fault == "batch":
        workload["batch_size"] = 65_537  # one above the largest batch whose limits were checked
    elif fault == "loss":
        workload["loss_identity"] = "softmax_cross_entropy"
    else:
        document["canonical_case"] = True
    path.write_bytes(canonical_json_bytes(document))
    # When: workload profile loading validates the mutated profile.
    with pytest.raises(BenchmarkError):
        load_workload_profile(tmp_path, path)
    # Then: loading fails before creating any diagnostic build directory.
    assert not (tmp_path / "build").exists()


def test_should_refuse_changed_profile_when_admitted_definition_is_materialized(
    tmp_path: Path,
) -> None:
    # Given: an admitted profile whose bytes are altered on disk before materialization.
    path = _network_profile(tmp_path, "network_1")
    profile = load_workload_profile(tmp_path, path)
    path.write_bytes(path.read_bytes() + b"\n")
    # When: materialization authenticates the admitted profile bytes.
    with closing(FileStore(tmp_path / "build/diagnostic")) as store:
        with pytest.raises(BenchmarkError, match="byte count or digest differs"):
            materialize_workload_profile(
                tmp_path,
                store,
                Path("build/diagnostic/network"),
                profile,
                step_count=_ORDERED_STEPS,
            )
        # Then: no diagnostic network directory is materialized.
        assert not (store.root / "network").exists()


def test_should_declare_bound_initial_state_when_shared_initialization_outputs_are_requested() -> (
    None
):
    # Given: the one declaration consumed by both ordinary v1 and v2 preparation.
    declarations = initialization_outputs()
    # When: the protocol's ordered names and contracts are projected independently.
    observed = [
        (require_object(row, "output")["name"], require_object(row, "output")["contract_id"])
        for row in declarations
    ]
    # Then: the initialization record precedes the ledger and descriptor which bind it.
    assert observed == [
        ("initial_parameters", "kamerton:tensorpack:1.0"),
        ("initial_optimizer_state_tensorpack", "kamerton:tensorpack:1.0"),
        ("initialization_record", "kamerton:initialization:1.0"),
        ("initial_neuron_reset_ledger", "kamerton:optimizer_state:1.0"),
        ("initial_optimizer_state", "kamerton:optimizer_state:1.0"),
    ]
    assert all(
        require_object(row, "output")["path"]
        == "outputs/" + str(require_object(row, "output")["name"])
        for row in declarations
    )
    assert [require_object(row, "output")["media_type"] for row in declarations] == [
        "application/vnd.kamerton.tensorpack.v1",
        "application/vnd.kamerton.tensorpack.v1",
        "application/json",
        "application/json",
        "application/json",
    ]


def original_profile_root(directory: Path) -> Path:
    """Copy only the tracked original profile and its checksum-named fixture files."""
    path = directory / PROFILE
    path.parent.mkdir(parents=True)
    source = Path(__file__).resolve().parents[4] / PROFILE
    path.write_bytes(source.read_bytes())
    shutil.copytree(source.parent / "fixtures", path.parent / "fixtures")
    return directory


def diagnostic_cell(reference: JsonObject) -> BenchmarkCell:
    """Supply an explicit synthetic admission context, without running an engine."""
    execution = _EXECUTION.copy()
    return BenchmarkCell(
        cell_id="diagnostic-control",
        engine_id="dotnet_educational",
        backend_id="cpu_scalar",
        profile_id="diagnostic",
        phase_id="ordinary",
        operation="train",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=1,
        iteration_batch_size=1,
        training_profile=reference,
    )


def test_should_retain_identical_bytes_when_original_tiny_workload_is_materialized(
    tmp_path: Path,
) -> None:
    # Given: two copies of the actual original profile, not a claimed SCEN case.
    trees: list[dict[str, bytes]] = []
    for name in ("first", "second"):
        root = original_profile_root(tmp_path / name)
        store = FileStore(root / "build/benchmark")
        try:
            # When: the existing preparation owner deterministically retains 20 ordered steps.
            reference = materialize_diagnostic_workload(root, store, Path("tiny"), step_count=20)
            profile = authenticate_workload(
                root, diagnostic_cell(reference), {"workload_steps": 20}
            )
            descriptor = load_json(root / "build/benchmark/tiny/diagnostic.json", "diagnostic")
            original = load_json(root / PROFILE, "original profile")
            steps = require_array(profile["steps"], "ordered steps")
            # Then: every admitted step retains exact original operands and explicit limited claims.
            assert len(steps) == _ORDERED_STEPS
            for value in steps:
                for role in ("input", "target"):
                    expected = tiny_fixture_bytes(root / PROFILE, original, role)
                    assert (
                        authenticated_reference(
                            root, require_object(require_object(value, "step")[role], "operand")
                        )
                        == expected
                    )
            assert descriptor["qualification"] is None
            assert descriptor["canonical_case"] is False
            assert descriptor["accepted_baseline"] is False
            assert descriptor["cross_engine_comparison"] is False
            assert descriptor["scope"] == "single_route_only"
            assert descriptor["source_literals"] == original["source_literals"]
            directory = root / "build/benchmark/tiny"
            trees.append({path.name: path.read_bytes() for path in directory.iterdir()})
        finally:
            store.close()
    assert trees[0] == trees[1]


@pytest.mark.parametrize(
    "step_count", [pytest.param(19, id="too-short"), pytest.param(True, id="boolean")]
)
def test_should_refuse_short_workload_when_required_ordered_steps_are_absent(
    tmp_path: Path,
    step_count: int,
) -> None:
    # Given: the original profile with a count that cannot cover the admitted N20 workload.
    root = original_profile_root(tmp_path)
    store = FileStore(root / "build/benchmark")
    try:
        # When: materialization validates count before creating any workload files.
        with pytest.raises(BenchmarkError):
            materialize_diagnostic_workload(root, store, Path("tiny"), step_count=step_count)
        # Then: an insufficient stream has no apparently usable diagnostic output.
        assert not (root / "build/benchmark/tiny").exists()
    finally:
        store.close()


def test_should_refuse_corrupt_operand_when_materialized_workload_is_authenticated(
    tmp_path: Path,
) -> None:
    # Given: deterministic original operands with an authenticated workload reference.
    root = original_profile_root(tmp_path)
    store = FileStore(root / "build/benchmark")
    try:
        reference = materialize_diagnostic_workload(root, store, Path("tiny"), step_count=20)
        path = root / "build/benchmark/tiny/input.tpk"
        path.write_bytes(path.read_bytes() + b"tampered")
        # When: ordinary pre-build workload admission reads the actual referenced bytes.
        with pytest.raises(BenchmarkError) as failure:
            authenticate_workload(root, diagnostic_cell(reference), {"workload_steps": 20})
        # Then: authenticated reference corruption cannot become numerical or timing evidence.
        assert failure.value.code == "BENCH_ROUTE_INPUT"
    finally:
        store.close()


@pytest.mark.parametrize(
    "forward", [False, True], ids=["ordinary-train-init", "weights-only-forward-init"]
)
def test_should_select_real_initialization_outputs_when_probe_workload_is_prepared(
    tmp_path: Path,
    registered_source_git: None,
    forward: bool,
) -> None:
    del registered_source_git
    # Given: the synthetic registered repository and an authenticated train/forward profile.
    query, _cell, _producer, _identity = registered_repository(tmp_path)
    reference = require_object(query.training_profile, "profile reference")
    path = query.root / str(reference["path"])
    profile = load_json(path, "profile")
    if forward:
        profile["optimizer_configuration"] = None
        steps = require_array(profile["steps"], "steps")
        profile["steps"] = [steps[0], steps[0]]
        path.write_bytes(canonical_json_bytes(profile))
    query = replace(query, training_profile=file_record(query.root, path))
    cell = registered_runtime_probe._probe_cell(query)
    parameters: JsonObject = {
        "state_retention": "records_only_diagnostic_v1",
        "workload_steps": 2,
        "inference_cycle_length": 1,
    }

    class RecordingWorker:
        def execute(self, *_args: object, **_kwargs: object) -> JsonObject:
            return {"status": "succeeded", "exit_code": 0}

    store = FileStore(query.root / "build/probe-init-selection")
    try:
        # When: real prepare_workload, not an operation-string assertion, writes its init request.
        prepare_workload(
            query.root,
            StorageContext(store, store.root),
            cell,
            PreparationContext(cast(WorkerClient, RecordingWorker()), parameters),
        )
        request = load_json(store.root / "preparation/request.json", "init request")
        names = {
            require_object(row, "output")["name"]
            for row in require_array(request["expected_outputs"], "outputs")
        }
        # Then: optimizer-free init has only weights and its record; train retains state outputs.
        assert names == (
            {"initial_parameters", "initialization_record"}
            if forward
            else {
                "initial_parameters",
                "initial_optimizer_state_tensorpack",
                "initial_optimizer_state",
                "initial_neuron_reset_ledger",
                "initialization_record",
            }
        )
    finally:
        store.close()
