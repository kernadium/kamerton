"""Real route prepare/bind/retain/replay flows; only the explicitly fake build is stubbed."""

from __future__ import annotations

import os
import shutil
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_measurement_support import reference
from kamerton_benchmark.compiler_inputs.cpp import compiler_receipt_reference, cpp_producer_digest
from kamerton_benchmark.forward_session.parameters import session_settings
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_build import build_configuration
from kamerton_benchmark.measurement.measurement_inputs import (
    retain_route_inputs,
    verify_route_inputs,
)
from kamerton_benchmark.measurement.measurement_replay import _verify_scope
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime.registered_runtime_probe import verify_cpp_producer_probe
from kamerton_benchmark.storage.store import FileStore

from compiler_inputs.compiler_receipt_route_support import (
    create_receipt_route_repository,
    install_cpp_intent_fixture,
    install_fake_route_build,
    retain_scope_observation,
)

_CPP_BUILD_COMMAND_COUNT = 4


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("rust_educational", id="rust-native-receipt"),
        pytest.param("cpp_hip", id="cpp-native-receipt"),
    ],
)
def test_should_replay_the_same_authenticated_closure_when_a_native_route_is_prepared_twice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
) -> None:
    # Given: a real plan/source graph, compiler proof and a clearly labelled fake route build.
    fake, receipt_path = create_receipt_route_repository(tmp_path, engine)
    plan = load_plan(fake.root, fake.plan)
    cell = plan.cells[0]
    original_cell = canonical_json_bytes(cell.route_binding)
    original_plan = fake.plan.read_bytes()
    builds = install_fake_route_build(monkeypatch, receipt_path)
    with closing(FileStore(fake.root / "build/receipt-route-control")) as store:
        for ordinal in range(2):
            bundle = store.create_work_directory("synthetic-job", f"synthetic-cell-{ordinal}")
            store.create_once_bytes(
                bundle / "plan.json", original_plan
            )  # Capture before the build.
            route = measurement_routes.prepare_measurement_route(
                fake.root,
                cell,
                bundle / "build-logs",
                measured=False,
                storage_owner=store,
            )
            try:
                store.create_once_json(bundle / "binding.json", route.binding)
                retain_route_inputs(fake.root, StorageContext(store, bundle), route.binding)
                bound = load_json(bundle / "binding.json", "actual route binding", canonical=True)
                saved_cell = load_plan(fake.root, bundle / "plan.json").cells[0]
                # When: replay reconstructs the exact saved plan plus the freshly built proof.
                verify_route_inputs(bundle, bound, saved_cell, measured=False)
                runtime = require_array(bound["runtime_inputs"], "bound runtime")
                matches = [
                    value
                    for value in runtime
                    if require_object(value, "input")["path"] == receipt_path
                ]
                # Then: repeated preparation preserves the plan and binds exactly one fresh proof.
                assert matches == [reference(fake.root, receipt_path)]
                assert canonical_json_bytes(cell.route_binding) == original_cell
                assert fake.plan.read_bytes() == original_plan
                assert (
                    route.binding["runtime_inputs"]
                    is not require_object(cell.route_binding, "route")["runtime_inputs"]
                )
                declared = require_array(
                    require_object(cell.route_binding, "route")["runtime_inputs"], "runtime"
                )
                assert all(
                    actual is not planned
                    for actual, planned in zip(
                        require_array(route.binding["runtime_inputs"], "runtime"),
                        declared,
                        strict=False,
                    )
                )
                retained = bundle / "route-inputs" / receipt_path
                retained.write_bytes(retained.read_bytes() + b" ")
                with pytest.raises(BenchmarkError) as caught:
                    verify_route_inputs(bundle, bound, saved_cell, measured=False)
                assert caught.value.code == "BENCH_ENGINE_SOURCE"
                assert "receipt" in str(caught.value.__cause__)
            finally:
                os.close(route.executable_fd)
    assert builds == [1, 2]


def test_should_resolve_each_fresh_native_image_when_its_intent_plan_must_stay_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: genuine tiny compiler-source proof, with four labelled fake builds and a fake engine.
    fake, receipt_path = create_receipt_route_repository(tmp_path, "cpp_hip", native_intent=True)
    builds = install_cpp_intent_fixture(fake, monkeypatch, receipt_path)
    cell = load_plan(fake.root, fake.plan).cells[0]
    original_plan = fake.plan.read_bytes()
    captured: list[tuple[Path, JsonObject, JsonObject]] = []
    with closing(FileStore(fake.root / "build/native-intent-control")) as store:
        for ordinal in range(2):
            bundle = store.create_work_directory("TEST_ONLY-job", f"cell-{ordinal}")
            store.create_once_bytes(bundle / "plan.json", original_plan)
            route = measurement_routes.prepare_measurement_route(
                fake.root, cell, bundle / "build-logs", measured=True, storage_owner=store
            )
            try:
                store.create_once_json(bundle / "binding.json", route.binding)
                retain_route_inputs(fake.root, StorageContext(store, bundle), route.binding)
                raw, identity = retain_scope_observation(
                    StorageContext(store, bundle), route.binding
                )
                # The actual replay scope must traverse both admission and retained input joins.
                assert _verify_scope(bundle, raw, identity).cell_id == cell.cell_id
                _require_four_build_custodies(bundle, route.binding)
                assert (
                    route.binding["producer_identity_sha256"] != route.binding["executable_sha256"]
                )
                assert route.binding["prior_accepted_route_evidence_bound"] is False
                captured.append((bundle, raw, identity))
            finally:
                os.close(route.executable_fd)
            assert fake.plan.read_bytes() == original_plan
        first = require_object(captured[0][1]["binding"], "first binding")
        second = require_object(captured[1][1]["binding"], "second binding")
        assert first["executable_sha256"] != second["executable_sha256"]
        assert first["runtime_inputs"] != second["runtime_inputs"]
        assert first["producer_identity_sha256"] != second["producer_identity_sha256"]
        image = fake.root / str(
            require_object(require_array(second["build_outputs"], "outputs")[0], "image")["path"]
        )
        assert image.parent == fake.root / Path(receipt_path).parent
        assert image.parent.is_relative_to(fake.root / "build")
        shutil.rmtree(image.parent)
        # When: original generated paths are gone, replay uses each attempt's own custody only.
        for bundle, raw, identity in captured:
            assert _verify_scope(bundle, raw, identity).cell_id == cell.cell_id
            _require_scope_refusals(bundle, raw, identity)
    # Then: both builds remain distinct; neither plan nor qualification was silently rebound.
    assert builds == [1, 2]


def test_should_build_the_native_image_at_launch_when_an_untimed_train_cell_names_its_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the learning check's untimed C++ train cell, declaring only its build intent.
    fake, receipt_path = create_receipt_route_repository(
        tmp_path, "cpp_hip", native_intent=True, untimed_train=True
    )
    builds = install_cpp_intent_fixture(fake, monkeypatch, receipt_path)
    cell = load_plan(fake.root, fake.plan).cells[0]
    assert (cell.operation, cell.phase_id) == (
        "train",
        "ordinary_train_session_completed_work_v1",
    )
    intent = require_object(require_object(cell.route_binding, "route")["build_intent"], "intent")
    with closing(FileStore(fake.root / "build/native-train-control")) as store:
        bundle = store.create_work_directory("TEST_ONLY-job", "train")
        # When: the untimed route is prepared.
        route = measurement_routes.prepare_measurement_route(
            fake.root, cell, bundle / "build-logs", measured=False, storage_owner=store
        )
        try:
            image = require_object(
                require_array(route.binding["build_outputs"], "outputs")[0], "image"
            )
            # Then: the registered build ran once and the launched image is its declared output.
            assert builds == [1]
            assert image["path"] == intent["output_path"]
            assert image["sha256"] == route.executable_sha256
            assert route.binding["producer_identity_sha256"] != route.executable_sha256
        finally:
            os.close(route.executable_fd)


def test_should_refuse_native_intent_when_untimed_train_plan_is_marked_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the same C++ train intent in an untimed train plan switched to benchmark mode.
    fake, receipt_path = create_receipt_route_repository(
        tmp_path, "cpp_hip", native_intent=True, untimed_train=True
    )
    install_cpp_intent_fixture(fake, monkeypatch, receipt_path)
    document = load_json(fake.plan, "TEST_ONLY timed train plan")
    document["report_kind"] = "benchmark"
    fake.plan.write_bytes(canonical_json_bytes(document))
    # When: the plan is loaded.
    with pytest.raises(BenchmarkError) as caught:
        load_plan(fake.root, fake.plan)
    # Then: an untimed train plan missing selected retention fails closed before launch.
    assert caught.value.code == "BENCH_MEAS_SELECTION"


def _require_scope_refusals(bundle: Path, raw: JsonObject, identity: JsonObject) -> None:
    """Refresh outer scope hashes so inner admission and retained-custody checks must refuse."""
    binding = require_object(raw["binding"], "binding")
    plan = load_json(bundle / "plan.json", "scope plan")
    image = deepcopy(require_array(binding["build_outputs"], "outputs"))
    require_object(image[0], "image")["sha256"] = "0" * 64
    environment = deepcopy(require_object(binding["environment"], "environment"))
    environment["TEST_ONLY_crossed_environment"] = "changed"
    execution = deepcopy(require_object(binding["requested_execution"], "execution"))
    execution["provider_id"] = "TEST_ONLY_crossed_provider"
    changes: dict[str, JsonValue] = {
        "argv": ["/TEST_ONLY_crossed_image"],
        "qualification": {},
        "gpu_device_path": "/sys/TEST_ONLY_crossed_device",
        "environment": environment,
        "requested_execution": execution,
        "build_outputs": image,
        "producer_identity_sha256": "0" * 64,
        "source_tree": "0" * 40,
    }
    for field, value in changes.items():
        changed = deepcopy(raw)
        require_object(changed["binding"], "binding")[field] = value
        expected = (
            "BENCH_ENGINE_SOURCE"
            if field in {"build_outputs", "producer_identity_sha256"}
            else "BENCH_BINDING_REPLAY"
        )
        _require_scope_refusal(bundle, changed, identity, plan, expected)
    intent_changes: JsonObject = {
        "source": "0" * 40,
        "build_commands_sha256": "0" * 64,
        "output_path": "build/TEST_ONLY_other_image",
    }
    for field, value in intent_changes.items():
        changed_plan = deepcopy(plan)
        cell = require_object(require_array(changed_plan["cells"], "cells")[0], "cell")
        declaration = require_object(cell["route_binding"], "declaration")
        intent = require_object(declaration["build_intent"], "intent")
        if field == "source":
            require_object(intent["source"], "source")["source_tree"] = value
        else:
            intent[field] = value
        _require_scope_refusal(bundle, deepcopy(raw), identity, changed_plan, "BENCH_ROUTE_INPUT")
    for field in ("build_outputs", "producer_identity_sha256"):
        changed_plan = deepcopy(plan)
        cell = require_object(require_array(changed_plan["cells"], "cells")[0], "cell")
        literal = {
            name: binding[name]
            for name in (
                "argv",
                "environment",
                "runtime_inputs",
                "build_outputs",
                "producer_identity_sha256",
                "qualification",
                "gpu_device_path",
            )
        }
        literal[field] = changes[field]
        cell["route_binding"] = literal
        _require_scope_refusal(
            bundle, deepcopy(raw), identity, changed_plan, "BENCH_BINDING_REPLAY"
        )


def _require_scope_refusal(
    bundle: Path, raw: JsonObject, identity: JsonObject, plan: JsonObject, expected: str
) -> None:
    plan_path, binding_path = bundle / "plan.json", bundle / "binding.json"
    original_plan, original_binding = plan_path.read_bytes(), binding_path.read_bytes()
    try:
        plan_payload = canonical_json_bytes(plan)
        plan_path.write_bytes(plan_payload)
        raw["plan_sha256"] = sha256_bytes(plan_payload)
        expected_identity = {**identity, "plan_sha256": raw["plan_sha256"]}
        binding_payload = canonical_json_bytes(raw["binding"])
        binding_path.write_bytes(binding_payload)
        raw["binding_sha256"] = sha256_bytes(binding_payload)
        with pytest.raises(BenchmarkError) as caught:
            _verify_scope(bundle, raw, expected_identity)
        assert caught.value.code == expected
    finally:
        plan_path.write_bytes(original_plan)
        binding_path.write_bytes(original_binding)


def _require_four_build_custodies(bundle: Path, binding: JsonObject) -> None:
    commands = require_array(binding["build_commands"], "commands")
    assert len(commands) == _CPP_BUILD_COMMAND_COUNT
    assert require_object(binding["build_configuration"], "configuration")["optimized"] is True
    unoptimized = deepcopy(commands)
    require_array(unoptimized[0], "configure").remove("-DCMAKE_BUILD_TYPE=Release")
    with pytest.raises(BenchmarkError) as failure:
        build_configuration(unoptimized, measured=True)
    assert failure.value.code == "BENCH_MEAS_BUILD"
    for index, argv in enumerate(commands):
        directory = bundle / "build-logs" / f"{index:04d}"
        command = load_json(directory / "command.json", "TEST_ONLY build command")
        response = load_json(directory / "worker-response.json", "TEST_ONLY build response")
        assert command["argv"] == argv and command["environment"] == binding["environment"]
        assert response["status"] == "succeeded" and response["exit_code"] == 0
        assert response["duration_ns"] is None


def test_should_preserve_literal_refusals_when_a_new_build_changes_native_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the first actual resolved binding is deliberately declared as a literal route plan.
    fake, receipt_path = create_receipt_route_repository(tmp_path, "cpp_hip", native_intent=True)
    builds = install_cpp_intent_fixture(fake, monkeypatch, receipt_path)
    cell = load_plan(fake.root, fake.plan).cells[0]
    with closing(FileStore(fake.root / "build/native-literal-control")) as store:
        bundle = store.create_work_directory("TEST_ONLY-job", "first")
        route = measurement_routes.prepare_measurement_route(
            fake.root, cell, bundle / "build-logs", measured=False, storage_owner=store
        )
        try:
            literal = {
                name: route.binding[name]
                for name in (
                    "argv",
                    "environment",
                    "runtime_inputs",
                    "build_outputs",
                    "producer_identity_sha256",
                    "qualification",
                    "gpu_device_path",
                )
            }
        finally:
            os.close(route.executable_fd)
        other = store.create_work_directory("TEST_ONLY-job", "literal")
        # When: all registered rows produce another image and compiler receipt.
        with pytest.raises(BenchmarkError) as failure:
            measurement_routes.prepare_measurement_route(
                fake.root,
                replace(cell, route_binding=literal),
                other / "build-logs",
                measured=False,
                storage_owner=store,
            )
        # Then: literal byte identities are not silently upgraded into a source/recipe intent.
        assert failure.value.code == "BENCH_ROUTE_INPUT"
    assert builds == [1, 2]


def test_should_reject_crossed_native_intent_when_building_or_postbind_files_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a closed intent and the same real source admission as ordinary native routes.
    fake, receipt_path = create_receipt_route_repository(tmp_path, "cpp_hip", native_intent=True)
    builds = install_cpp_intent_fixture(fake, monkeypatch, receipt_path)
    cell = load_plan(fake.root, fake.plan).cells[0]
    declaration = require_object(cell.route_binding, "intent route")
    document = load_json(fake.plan, "directly authored intent plan")
    sampling = session_settings(require_object(document["measurement_parameters"], "parameters"))
    sampling["change"] = {
        "kind": "engine",
        "description": "TEST_ONLY PID churn is not a substantive change",
    }
    fake.plan.write_bytes(canonical_json_bytes(document))
    assert load_plan(fake.root, fake.plan).cells[0].route_binding == declaration
    sampling["change"] = None
    fake.plan.write_bytes(canonical_json_bytes(document))
    # When: each changed intent field is prepared, then the unchanged route is replayed.
    with closing(FileStore(fake.root / "build/native-refusal-control")) as store:
        for field in ("source", "build_commands_sha256", "output_path"):
            changed = deepcopy(declaration)
            intent = require_object(changed["build_intent"], "intent")
            if field == "source":
                require_object(intent["source"], "source")["source_tree"] = "0" * 40
            else:
                intent[field] = (
                    "0" * 64 if field == "build_commands_sha256" else "build/another-image"
                )
            bundle = store.create_work_directory("TEST_ONLY-job", field)
            with pytest.raises(BenchmarkError):
                measurement_routes.prepare_measurement_route(
                    fake.root,
                    replace(cell, route_binding=changed),
                    bundle / "build-logs",
                    measured=False,
                    storage_owner=store,
                )
        # Then: no build ran for a crossed intent, and every later change to the route is refused.
        assert builds == []
        bundle = store.create_work_directory("TEST_ONLY-job", "valid")
        route = measurement_routes.prepare_measurement_route(
            fake.root, cell, bundle / "build-logs", measured=False, storage_owner=store
        )
        try:
            retain_route_inputs(fake.root, StorageContext(store, bundle), route.binding)
            _require_native_producer_refusals(fake.root, bundle, route.binding, receipt_path)
            for path in (
                fake.root / receipt_path,
                Path(str(require_array(route.binding["argv"], "argv")[0])),
            ):
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                with pytest.raises(BenchmarkError):
                    measurement_routes.reverify_measurement_route(
                        fake.root,
                        route.binding,
                        log_directory=bundle / "recheck",
                        storage_owner=store,
                    )
                path.write_bytes(original)
            registry = bundle / "route-inputs/spec/quality-gates.json"
            registry.write_bytes(registry.read_bytes() + b" ")
            with pytest.raises(BenchmarkError):
                verify_route_inputs(bundle, route.binding, cell, measured=False)
        finally:
            os.close(route.executable_fd)


def _require_native_producer_refusals(
    root: Path, bundle: Path, binding: JsonObject, receipt_path: str
) -> None:
    producer = load_json(bundle / "build-logs/native-producer/producer.json", "TEST_ONLY producer")
    image = require_object(require_array(binding["build_outputs"], "outputs")[0], "image")
    receipt = compiler_receipt_reference(root, "cpp_hip")
    assert receipt["path"] == receipt_path
    for field in ("engine", "source", "commit", "receipt", "image", "duplicate"):
        changed = deepcopy(producer)
        if field == "engine":
            require_object(changed["implementation"], "implementation")["engine_id"] = "cpp_kokkos"
        elif field == "source":
            require_object(changed["source"], "source")["tree"] = "0" * 40
        elif field == "commit":
            require_object(changed["source"], "source")["commit"] = "0" * 40
        else:
            files = require_array(
                require_object(changed["build_artifacts"], "artifacts")["files"], "files"
            )
            if field == "duplicate":
                files.append(deepcopy(files[0]))
            else:
                artifact_path = str(root / str((receipt if field == "receipt" else image)["path"]))
                row = next(
                    require_object(value, "file")
                    for value in files
                    if require_object(value, "file")["path"] == artifact_path
                )
                row["sha256"] = "0" * 64
        with pytest.raises(BenchmarkError):
            cpp_producer_digest(changed, binding, receipt=receipt)
    assert (
        cpp_producer_digest(producer, binding, receipt=receipt)
        == binding["producer_identity_sha256"]
    )
    probe = bundle / "build-logs/native-producer"
    for name in ("producer.json", "command.json", "source.json"):
        path = probe / name
        original = path.read_bytes()
        changed = load_json(path, "TEST_ONLY retained probe mutation")
        changed["adjacent_unknown"] = True
        path.write_bytes(canonical_json_bytes(changed))
        with pytest.raises(BenchmarkError):
            verify_cpp_producer_probe(probe, binding, receipt, timeout_seconds=10)
        path.write_bytes(original)


def test_should_refuse_replay_when_the_native_producer_scope_is_substituted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real Rust route capture whose producer scope comes from its verified receipt.
    fake, receipt_path = create_receipt_route_repository(tmp_path, "rust_educational")
    plan = load_plan(fake.root, fake.plan)
    cell = plan.cells[0]
    install_fake_route_build(monkeypatch, receipt_path)
    with closing(FileStore(fake.root / "build/receipt-route-control")) as store:
        bundle = store.create_work_directory("synthetic-job", "synthetic-cell")
        store.create_once_bytes(bundle / "plan.json", fake.plan.read_bytes())
        route = measurement_routes.prepare_measurement_route(
            fake.root, cell, bundle / "build-logs", measured=False, storage_owner=store
        )
        try:
            store.create_once_json(bundle / "binding.json", route.binding)
            retain_route_inputs(fake.root, StorageContext(store, bundle), route.binding)
            bound = load_json(bundle / "binding.json", "actual route binding", canonical=True)
            saved_cell = load_plan(fake.root, bundle / "plan.json").cells[0]
            scope = require_object(
                require_object(bound["build_configuration"], "build")["optimization_scope"],
                "scope",
            )
            verify_route_inputs(bundle, bound, saved_cell, measured=False)
            # When: the retained scope names another registered command than the receipt does.
            scope["build_index"] = 1
            with pytest.raises(BenchmarkError) as caught:
                verify_route_inputs(bundle, bound, saved_cell, measured=False)
        finally:
            os.close(route.executable_fd)
    # Then: replay re-derives the producer from the original tree and receipt, never the binding.
    assert caught.value.code == "BENCH_MEAS_BUILD"
