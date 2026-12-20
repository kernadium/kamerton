"""Real FileStore/worker startup controls; no Julia/Python engine or GPU executes."""

import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session import plan_preparation, runtime_observation, runtime_routes
from kamerton_benchmark.jsonio import JsonObject, sha256_bytes
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.supervision.worker import LaunchBinding, WorkerClient

from .test_runtime_observation import _ROOT, _first_use, _settings, _source


def _ping_worker(binary: Path, bundle: Path) -> None:
    """Open the actual nofollow boundary and exchange IPC without executing the supplied image."""
    descriptor = os.open(binary, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        with WorkerClient.for_route(
            descriptor,
            sha256_bytes(binary.read_bytes()),
            bundle,
            LaunchBinding("julia", (str(binary),), None),
        ) as worker:
            assert worker.ping()["kind"] == "empty_worker_ipc_diagnostic"
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("registered", [True, False], ids=["julia-probe", "python-probe"])
def test_should_use_real_child_directory_when_observer_worker_boundary_is_crossed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registered: bool,
) -> None:
    # Given: real FileStore owners and a harmless held image; runtime facts remain synthetic.
    lock, _seen = _first_use(tmp_path, monkeypatch)
    settings = _settings("julia-cpu" if registered else "python-jax-cpu")
    settings = replace(settings, path=tmp_path / "settings.json")
    monkeypatch.setattr(plan_preparation, "load_session_settings", lambda *_args: settings)
    monkeypatch.setattr(
        runtime_observation,
        "runtime_route",
        lambda _root, execution: runtime_routes.runtime_route(_ROOT, execution),
    )
    binary = tmp_path / "held-test-image"
    binary.write_bytes(b"#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    boundaries: list[Path] = []
    identity: JsonObject = {
        "kind": "registered_runtime" if registered else "interpreted_runtime",
        "engine_id": settings.engine_id,
        "producer": {"synthetic": True},
    }

    def query(context: RuntimeQuery) -> JsonObject:
        if registered:
            assert context.log_directory is not None and context.storage_owner is not None
            boundaries.append(context.log_directory)
            _ping_worker(binary, context.log_directory)
            with closing(context.storage_owner.child_store(context.log_directory)) as child:
                child.create_once_json(child.root / "runtime-identity.json", identity)
        return identity

    def python_probe(
        _query: RuntimeQuery,
        _cell: object,
        storage: StorageContext,
        _identity: JsonObject,
        _deadline: int,
    ) -> None:
        boundaries.append(storage.directory)
        _ping_worker(binary, storage.directory)
        storage.store.create_once_json(storage.store.root / "worker-boundary.json", _source())

    monkeypatch.setattr(
        runtime_observation, "require_rocm_preflight", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(runtime_observation, "query_runtime_identity", query)
    monkeypatch.setattr(runtime_observation, "_observe_python", python_probe)
    monkeypatch.setattr(runtime_observation, "_require_resident", lambda *_args: None)
    # When: production observation passes its real owned boundary to an actual worker process.
    result = runtime_observation.observe_session_runtime(tmp_path, Path("settings.json"), lock)
    # Then: final-component nofollow stays enforced; a regular child, not the fd alias, was opened.
    assert len(boundaries) == 1 and boundaries[0].name.startswith(settings.plan_id)
    assert str(result["runtime_observation"]).find("/probe/") < 0
