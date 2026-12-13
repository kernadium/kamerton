""".NET adapter regression controls; all executed engines are explicitly fake."""

from __future__ import annotations

import copy
import os
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_optimized_fake import optimized_capability_fixture, optimized_fake_source
from benchmark_support import FakeRepository, command_environment, create_fake_repository
from benchmark_train_support import create_training_repository
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.ordinary.ordinary_requests import capability_request
from kamerton_benchmark.ordinary.ordinary_train import INITIAL_ROLES, consume_completion
from kamerton_benchmark.results.evidence import verify_capability_rows
from kamerton_benchmark.runtime.dotnet_adapters import dotnet_adapter, resolve_executable
from kamerton_benchmark.runtime.registry import (
    binding_document,
    prepare_engine,
    verify_capability_scope,
    verify_engine_binding,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from ordinary_preparation_support import prepare_sample, prepare_training, tiny_profile_reference

# PROTOCOL-001 usage/configuration refusal, not a capability or numerical result.
_USAGE_CONFIGURATION_EXIT_CODE = 2


@pytest.mark.parametrize(
    "lanes",
    [
        pytest.param(None, id="scalar-fallback"),
        pytest.param(4, id="four-lanes"),
        pytest.param(8, id="eight-lanes"),
        pytest.param(16, id="sixteen-lanes"),
    ],
)
def test_should_authenticate_capability_rows_when_optimized_route_is_retained(
    lanes: int | None,
) -> None:
    # Given: independently specified synthetic optimized provider and observed-vector records.
    capabilities, evidence = optimized_capability_fixture(lanes=lanes)
    device = require_object(evidence["device_key"], "device")
    reference = require_object(require_array(capabilities["predicate_rows"], "rows")[0], "row")
    output = _evidence_output(evidence)
    # When: the complete exact denominator, topology and retained vector observations replay.
    verify_capability_rows(
        {"capabilities": capabilities},
        evidence,
        output,
        device,
        str(evidence["producer_identity_sha256"]),
    )
    # Then: both honest fallback and all synthetic supported lane-width records authenticate.
    assert reference["engine_id"] == "dotnet_optimized"


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param("query", id="query"),
        pytest.param("producer", id="producer"),
        pytest.param("pointer", id="pointer"),
        pytest.param("predicate", id="predicate"),
        pytest.param("lane", id="lane"),
        pytest.param("mechanism", id="mechanism"),
        pytest.param("chunks", id="chunks"),
        pytest.param("tile", id="tile"),
        pytest.param("presence", id="presence"),
        pytest.param("assembly", id="assembly"),
        pytest.param("exit", id="exit"),
    ],
)
def test_should_refuse_adjacent_evidence_when_optimized_capability_join_is_changed(
    damage: str,
) -> None:
    # Given: one valid dotnet_optimized synthetic vector report and immutable retained evidence.
    capabilities, evidence = optimized_capability_fixture(lanes=16)
    device_row = require_object(require_array(capabilities["device_rows"], "devices")[0], "device")
    wave = require_object(require_object(device_row["topology"], "topology")["wave_width"], "wave")
    row = require_object(require_array(capabilities["predicate_rows"], "rows")[0], "row")
    reference = require_object(row["evidence_reference"], "reference")
    route = require_object(require_array(device_row["instruction_routes"], "routes")[0], "route")
    # When: exactly one independent identity, fact or route assertion is corrupted.
    if damage in {"query", "producer", "pointer"}:
        reference[
            {
                "query": "query_id",
                "producer": "producer_identity_sha256",
                "pointer": "evidence_json_pointer",
            }[damage]
        ] = "foreign"
    elif damage == "predicate":
        row["predicate_value"] = not row["predicate_value"]
    elif damage == "lane":
        wave["value"] = "8"
    elif damage == "mechanism":
        route["instruction_mechanism"] = "foreign"
    elif damage == "chunks":
        require_object(evidence["vector_route"], "vector")["executed_vector_chunk_count"] = "0"
    elif damage == "tile":
        require_object(route["native_matrix_tile_shapes"], "tile")["slot_state"] = "reported"
    elif damage == "presence":
        require_object(evidence["vector_route"], "vector")["present"] = False
    elif damage == "exit":
        reference["producer_exit_code"] = 4
    else:
        reference["producer_argv"] = [
            "kamerton-engine-dotnet_educational",
            "capabilities",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ]
    # Then: no changed report or impossible observation becomes authenticated evidence.
    with pytest.raises(BenchmarkError):
        verify_capability_rows(
            {"capabilities": capabilities},
            evidence,
            _evidence_output(evidence),
            require_object(evidence["device_key"], "device"),
            str(evidence["producer_identity_sha256"]),
        )


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="dotnet_educational"),
        pytest.param("dotnet_optimized", id="dotnet_optimized"),
    ],
)
def test_should_bind_registered_layout_and_process_when_each_dotnet_adapter_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str
) -> None:
    # Given: a committed actual-v2-shaped fake registry and the exact closed engine row.
    fake = create_fake_repository(
        tmp_path,
        ("cell-one",),
        engine_id=engine_id,
        source=optimized_fake_source() if engine_id == "dotnet_optimized" else None,
    )
    _set_fake_environment(fake, monkeypatch)
    cell = load_plan(fake.root, fake.plan).cells[0]
    binding = prepare_engine(fake.root, cell)
    store = FileStore(tmp_path / "state")
    bundle = store.create_directory(Path("capability"))
    work = store.create_directory(Path("capability/work/outputs")).parent
    request = capability_request(f"request-{'a' * 64}", cell.requested_execution)
    store.create_once_json(work / "request.json", request)
    # When: the descriptor-bound process runs without timing and its binding/report replay.
    try:
        document = binding_document(binding, fake.root)
        foreign = copy.deepcopy(document)
        adapter = dotnet_adapter(engine_id)
        digest = foreign.pop(adapter.assembly_field)
        other = (
            "optimized_assembly_sha256"
            if engine_id == "dotnet_educational"
            else "educational_assembly_sha256"
        )
        foreign[other] = digest
        with pytest.raises(BenchmarkError, match="producer assembly"):
            verify_engine_binding(_raw_binding_control(foreign))
        verify_engine_binding(_raw_binding_control(document))
        with WorkerClient(
            binding.executable_fd,
            binding.executable_sha256,
            bundle,
            measure=False,
            engine_id=engine_id,
        ) as worker:
            response = worker.execute("work", 10)
        report = load_json(work / "outputs/report.json", "report")
        evidence = load_json(work / "outputs/capability.json", "evidence")
        validate_public_document(fake.root, "cell-artifact-manifest.schema.json", request)
        validate_public_document(fake.root, "cell-artifact-manifest.schema.json", report)
        validate_public_document(fake.root, "cell-artifact-manifest.schema.json", evidence)
        invalid_report = copy.deepcopy(report)
        invalid_report["unexpected_field"] = True
        with pytest.raises(BenchmarkError, match="validation failed"):
            validate_public_document(
                fake.root, "cell-artifact-manifest.schema.json", invalid_report
            )
        raw: JsonObject = {"binding": document}
        device, producer = verify_capability_scope(raw, request, report, evidence)
        verify_capability_rows(report, evidence, _evidence_output(evidence), device, producer)
    finally:
        os.close(binding.executable_fd)
    # Then: argv and producer assembly follow that engine, with no fabricated timing.
    assert response["exit_code"] == 0 and response["duration_ns"] is None
    adapter = dotnet_adapter(engine_id)
    assert adapter.assembly_field in document
    assert require_string(document["executable_path"], "executable").endswith(
        adapter.executable_name
    )


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="dotnet_educational"),
        pytest.param("dotnet_optimized", id="dotnet_optimized"),
    ],
)
def test_should_replay_ordinary_prefix_transactions_when_each_dotnet_adapter_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str
) -> None:
    # Given: the existing tiny ordinary profile and a committed explicitly fake engine.
    fake = create_training_repository(
        tmp_path,
        engine_id=engine_id,
        source=optimized_fake_source() if engine_id == "dotnet_optimized" else None,
    )
    _set_fake_environment(fake, monkeypatch)
    cell = load_plan(fake.root, fake.plan).cells[0]
    binding = prepare_engine(fake.root, cell)
    store = FileStore(tmp_path / "ordinary")
    bundle = store.create_directory(Path("bundle"))
    observations: list[tuple[JsonObject, JsonObject]] = []
    # When: init and the two identical-start prefix trains consume declared outputs untimed.
    try:
        with WorkerClient(
            binding.executable_fd,
            binding.executable_sha256,
            bundle,
            measure=False,
            engine_id=engine_id,
        ) as worker:
            training = prepare_training(
                fake.root,
                store,
                bundle,
                replace(cell, training_profile=tiny_profile_reference(fake.root)),
                worker,
            )
            for arm in ("A", "B"):
                sample = store.create_directory(Path(f"bundle/samples/{arm}/outputs")).parent
                prepare_sample(store, bundle, sample, cell, ("request-" + arm, arm))
                response = worker.execute(f"samples/{arm}", 10, "train")
                report = consume_completion(sample)
                observations.append((response, report))
    finally:
        os.close(binding.executable_fd)
    # Then: full work/report joins retain actual M/N and no numerical or speed qualification.
    assert all(
        response["exit_code"] == 0
        and response["duration_ns"] is None
        and report["resolved_execution"] == cell.requested_execution
        for response, report in observations
    )
    initial = consume_completion(bundle / "preparation")
    assert initial["resolved_execution"] == cell.requested_execution
    assert training["step_counts"] == {"W": 1, "R_warm": 1, "N": 1, "L": 2}
    assert training["conformance_state"] == "no_evidence"
    short = load_json(bundle / "samples/A/request.json", "short")
    long = load_json(bundle / "samples/B/request.json", "long")
    assert short["inputs"] == [
        row
        for row in require_array(long["inputs"], "inputs")
        if not str(require_object(row, "input")["name"]).startswith("step_00000001_")
    ]


@pytest.mark.parametrize(
    "verb,damage",
    [
        pytest.param("init", "parent_order", id="init-parent-output-order"),
        pytest.param("train", "reversed_order", id="train-reversed-output-order"),
        pytest.param("init", "contract", id="init-wrong-output-contract"),
        pytest.param("train", "contract", id="train-wrong-output-contract"),
    ],
)
def test_should_refuse_output_drift_when_fake_ordinary_engine_receives_invalid_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str, damage: str
) -> None:
    # Given: a strict fake protocol engine and a successfully initialized ordinary state.
    fake = create_training_repository(tmp_path)
    _set_fake_environment(fake, monkeypatch)
    cell = load_plan(fake.root, fake.plan).cells[0]
    binding = prepare_engine(fake.root, cell)
    store = FileStore(tmp_path / "strict-ordinary")
    bundle = store.create_directory(Path("bundle"))
    try:
        with WorkerClient(
            binding.executable_fd, binding.executable_sha256, bundle, measure=False
        ) as worker:
            prepare_training(
                fake.root,
                store,
                bundle,
                replace(cell, training_profile=tiny_profile_reference(fake.root)),
                worker,
            )
            sample = store.create_directory(Path("bundle/invalid/outputs")).parent
            if verb == "init":
                request = load_json(bundle / "preparation/request.json", "valid init")
                store.create_once_bytes(
                    sample / "seed.json", (bundle / "preparation/seed.json").read_bytes()
                )
            else:
                prepare_sample(store, bundle, sample, cell, ("invalid-output-order", "A"))
                request = load_json(sample / "request.json", "valid train")
            # When: the original v2 order or another declared contract/order is planted.
            declarations = require_array(request["expected_outputs"], "declarations")
            if damage == "parent_order":
                outputs = {str(require_object(row, "output")["name"]): row for row in declarations}
                request["expected_outputs"] = [outputs[name] for name in INITIAL_ROLES.values()]
            elif damage == "reversed_order":
                request["expected_outputs"] = list(reversed(declarations))
            else:
                require_object(declarations[0], "output")["contract_id"] = request["contract_id"]
            (sample / "request.json").write_bytes(canonical_json_bytes(request))
            response = worker.execute("invalid", 10, verb)
    finally:
        os.close(binding.executable_fd)
        store.close()
    # Then: no malformed declaration can receive a fake successful ordinary completion.
    assert response["exit_code"] == _USAGE_CONFIGURATION_EXIT_CODE
    assert response["duration_ns"] is None
    assert not (sample / "outputs/report.json").exists()


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("dotnet_educational", id="dotnet_educational"),
        pytest.param("dotnet_optimized", id="dotnet_optimized"),
    ],
)
def test_should_refuse_locator_ambiguity_when_actual_family_layout_is_changed(
    engine_id: str,
) -> None:
    # Given: the actual protected family locator without changing its bytes.
    root = Path(__file__).resolve().parents[4]
    layout = load_json(root / "spec/dotnet-package-layout.json", "layout")
    adapter = dotnet_adapter(engine_id)
    duplicate = copy.deepcopy(layout)
    rows = require_array(duplicate["engines"], "engines")
    rows.append(next(row for row in rows if require_object(row, "row")["engine_id"] == engine_id))
    # When: the actual locator resolves while the adjacent duplicate is refused.
    executable, _output, _sdk = resolve_executable(root, layout, engine_id, adapter.backend_id)
    with pytest.raises(BenchmarkError, match="absent or ambiguous"):
        resolve_executable(root, duplicate, engine_id, adapter.backend_id)
    # Then: the result is precisely the declared canonical executable, not a search.
    assert executable.name == adapter.executable_name


def _evidence_output(evidence: JsonObject) -> JsonObject:
    payload = canonical_json_bytes(evidence)
    return {
        "path": "outputs/capability.json",
        "media_type": "application/json",
        "byte_count": str(len(payload)),
        "sha256": sha256_bytes(payload),
    }


def _raw_binding_control(document: JsonObject) -> JsonObject:
    return {"binding": document, "binding_sha256": sha256_bytes(canonical_json_bytes(document))}


def _set_fake_environment(fake: FakeRepository, monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in command_environment(fake, block_second=False).items():
        if key.startswith("FAKE_BENCH_") or key in {"PATH", "PYTHONPATH"}:
            monkeypatch.setenv(key, value)
