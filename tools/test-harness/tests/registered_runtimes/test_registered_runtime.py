"""Synthetic public-protocol controls, not Julia or numerical qualification evidence."""

from __future__ import annotations

import copy
import os
import re
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_measurement_support import reference
from benchmark_registered_runtime_support import (
    CORE_PROJECT,
    ENTRY,
    MANIFEST,
    TEMPLATE,
    registered_repository,
    retained_binding,
)
from benchmark_source_support import RUNTIME_LOCK_PATH
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_inputs import _verify_build_binding
from kamerton_benchmark.runtime.interpreted_runtime import (
    query_runtime_identity,
    verify_runtime_identity,
    verify_runtime_query_receipt,
)
from kamerton_benchmark.runtime.registered_runtime import (
    capture_registered_runtime,
    verify_registered_producer,
    verify_registered_runtime_binding,
    verify_registered_runtime_producer,
)
from kamerton_benchmark.runtime.source_binding import source_projection
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision import worker
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

registered_source_git = source_git_fixture


@pytest.mark.parametrize(
    "anchored",
    [pytest.param(False, id="external-path"), pytest.param(True, id="owned-dirfd")],
)
def test_should_bind_public_snapshot_when_shipping_launcher_is_probed(
    tmp_path: Path, registered_source_git: None, anchored: bool
) -> None:
    del registered_source_git
    # Given: a synthetic public executable, clean Git and authenticated Manifest.
    query, cell, _producer, identity = registered_repository(tmp_path)
    store = FileStore(query.root / "build/registered-control")
    bundle = (
        store.create_work_directory("synthetic-job", "synthetic-cell")
        if anchored
        else query.root / "build/registered-control"
    )
    logs = bundle / "build-logs"
    # When: actual registered build, init, forward and capabilities all run untimed.
    route = measurement_routes.prepare_measurement_route(
        query.root, cell, logs, measured=True, storage_owner=store if anchored else None
    )
    try:
        retained = logs.parent / "route-inputs"
        for relative in (
            "spec/quality-gates.json",
            "spec/julia-package-layout.json",
            ENTRY,
            TEMPLATE,
            MANIFEST,
            CORE_PROJECT,
            "build/runtime-identity.json",
        ):
            destination = retained / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((query.root / relative).read_bytes())
        _verify_build_binding(
            logs.parent, route.binding, measured=True, timeout_seconds=cell.timeout_seconds
        )
        # Then: actual shipping argv and runtime tuple remain separately authenticated.
        assert route.argv == (str(query.root / ENTRY),)
        assert (
            require_object(route.binding["build_configuration"], "build")["runtime_identity"]
            == identity
        )
        report = load_json(logs / "runtime/forward/outputs/report.json", "snapshot")
        assert (
            len(
                require_array(
                    require_object(report["provenance"], "provenance")["snapshots"], "snapshots"
                )
            )
            == 1
        )
        assert (
            load_json(logs / "runtime/forward/worker-response.json", "untimed")["duration_ns"]
            is None
        )
    finally:
        os.close(route.executable_fd)
        store.close()


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("lock", id="changed-lock"),
        pytest.param("image", id="changed-image"),
        pytest.param("tree", id="changed-tree"),
    ],
)
def test_should_refuse_runtime_tuple_when_public_producer_identity_changes(
    tmp_path: Path, registered_source_git: None, field: str
) -> None:
    del registered_source_git
    # Given: one synthetic public producer and one changed identity.
    _query, _cell, producer, identity = registered_repository(tmp_path)
    changed = copy.deepcopy(producer)
    if field == "tree":
        require_object(changed["source"], "source")["tree"] = "c" * 40
    else:
        section = "dependency_locks" if field == "lock" else "build_artifacts"
        require_object(
            require_array(require_object(changed[section], "inventory")["files"], "files")[0], "row"
        )["sha256"] = "e" * 64
    # When: the public record joins independently retained source and runtime facts.
    with pytest.raises(
        BenchmarkError, match="registered runtime producer/source changed"
    ) as failure:
        verify_registered_runtime_producer(identity, changed)
    # Then: changed locks, loaded images and tree all leave the route unbound.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.mark.parametrize(
    "field,message",
    [
        pytest.param("argv", "registered shipping argv differs", id="changed-argv"),
        pytest.param(
            "executable_sha256",
            "registered launcher identity differs",
            id="changed-executable-digest",
        ),
        pytest.param(
            "executable_byte_count",
            "registered launcher identity differs",
            id="changed-executable-count",
        ),
        pytest.param(
            "source_tree", "registered binding source_tree differs", id="changed-source-tree"
        ),
        pytest.param(
            "build_commands", "registered build commands are absent", id="missing-build-commands"
        ),
        pytest.param(
            "build_outputs",
            "registered launcher build output is absent",
            id="missing-build-outputs",
        ),
        pytest.param(
            "build_configuration",
            "registered build runtime tuple differs",
            id="changed-configuration",
        ),
        pytest.param(
            "producer_identity_sha256",
            "probe/timed producer digest differs",
            id="probe-timed-mismatch",
        ),
    ],
)
def test_should_refuse_timed_binding_when_registered_probe_join_changes(
    tmp_path: Path, registered_source_git: None, field: str, message: str
) -> None:
    del registered_source_git
    # Given: a synthetic valid binding with one changed timed-route field.
    query, cell, _producer, identity = registered_repository(tmp_path)
    binding = retained_binding(query, cell, identity)
    updates: dict[str, JsonValue] = {
        "argv": [str(query.root / ENTRY), "-O0"],
        "executable_sha256": "e" * 64,
        "executable_byte_count": 1,
        "source_tree": "c" * 40,
        "build_commands": [],
        "build_outputs": [],
        "build_configuration": {},
        "producer_identity_sha256": "e" * 64,
    }
    binding[field] = updates[field]
    # When: actual output, shipping argv/environment and capabilities producer must join.
    with pytest.raises(BenchmarkError, match=re.escape(message)) as failure:
        verify_registered_runtime_binding(query.root, binding, identity)
    # Then: alternate launches or mismatched probe/timed digests cannot pass.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_accept_binding_when_registered_output_and_public_producer_join(
    tmp_path: Path, registered_source_git: None
) -> None:
    del registered_source_git
    # Given: one unchanged synthetic binding and actual Manifest-covered packages.
    query, cell, _producer, identity = registered_repository(tmp_path)
    # When: all registered output, source and public producer identities join.
    verify_registered_runtime_binding(query.root, retained_binding(query, cell, identity), identity)
    # Then: package facts come from the bound lock, not private introspection.
    assert identity["packages"] == [
        {"name": "Kamerton", "uuid": "shared-control", "version": "0.1.0"},
    ]


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param("scope", "Julia producer scope differs", id="wrong-scope"),
        pytest.param("scope-engine", "Julia producer scope differs", id="missing-registered-id"),
        pytest.param("scope-type", "Julia producer scope differs", id="integer-not-boolean"),
        pytest.param(
            "extra-field",
            "public producer fields differ; missing=[], unknown=['invented']",
            id="unknown-field",
        ),
        pytest.param("images-order", "loaded image inventory differs", id="duplicate-images"),
        pytest.param(
            "images-absence", "loaded image inventory differs", id="contradictory-image-absence"
        ),
        pytest.param(
            "missing-absence",
            "actual in-process compilation reason must be a nonempty string",
            id="missing-absence",
        ),
        pytest.param("image-digest", "invalid digest for image digest", id="invalid-image-digest"),
    ],
)
def test_should_refuse_producer_when_scope_or_image_inventory_is_invalid(
    tmp_path: Path, registered_source_git: None, fault: str, message: str
) -> None:
    del registered_source_git
    # Given: a synthetic producer with one deliberately invalid required field.
    _query, _cell, producer, _identity = registered_repository(tmp_path)
    if fault == "scope":
        require_object(producer["implementation"], "implementation").update(
            registered=False, engine_id=None
        )
    elif fault == "scope-engine":
        require_object(producer["implementation"], "implementation")["engine_id"] = None
    elif fault == "scope-type":
        require_object(producer["implementation"], "implementation")["registered"] = 1
    elif fault == "extra-field":
        producer["invented"] = True
    else:
        build = require_object(producer["build_artifacts"], "images")
        if fault == "images-order":
            build["files"] = [
                *require_array(build["files"], "files"),
                *require_array(build["files"], "files"),
            ]
        elif fault == "images-absence":
            build["absence_reason"] = "contradictory"
        elif fault == "missing-absence":
            build.update(files=[], absence_reason=None)
        else:
            require_object(require_array(build["files"], "files")[0], "image")["sha256"] = "invalid"
    # When: the closed producer and loaded-image inventory are authenticated.
    with pytest.raises(BenchmarkError, match=re.escape(message)) as failure:
        verify_registered_producer(producer, "julia")
    # Then: malformed inventory cannot become trusted runtime evidence.
    assert failure.value.code == {
        "extra-field": "BENCH_SCHEMA_FIELDS",
        "missing-absence": "BENCH_SCHEMA_TYPE",
    }.get(fault, "BENCH_RUNTIME_IDENTITY")


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param("lock", "runtime lock identity differs", id="changed-lock"),
        pytest.param("missing-lock", "runtime lock closure is absent", id="absent-lock-closure"),
        pytest.param("other-lock", "actual route Manifest is not bound", id="wrong-lock-closure"),
        pytest.param(
            "missing-package", "locked Julia package closure differs", id="missing-package"
        ),
        pytest.param(
            "launcher", "launch differs from the generated registered template", id="wrong-launcher"
        ),
        pytest.param(
            "launcher-bytes",
            "launch differs from the generated registered template",
            id="changed-launcher-bytes",
        ),
        pytest.param(
            "gpu-route",
            "ordinary launcher requires OPENBLAS_NUM_THREADS=1",
            id="gpu-route-without-blas-pin",
        ),
        pytest.param(
            "host", "closed launch environment cannot resolve Julia", id="unresolvable-host"
        ),
        pytest.param(
            "source", "snapshot source differs from actual checkout", id="echoed-source-disagrees"
        ),
    ],
)
def test_should_refuse_capture_when_actual_launcher_or_manifest_is_not_bound(
    tmp_path: Path, registered_source_git: None, fault: str, message: str
) -> None:
    del registered_source_git
    # Given: valid synthetic capture inputs with one contradictory actual fact.
    query, _cell, producer, identity = registered_repository(tmp_path)
    if fault == "lock":
        (query.root / MANIFEST).write_bytes(b"changed lock")
    elif fault == "missing-lock":
        require_object(producer["dependency_locks"], "locks")["files"] = []
    elif fault == "other-lock":
        require_object(producer["dependency_locks"], "locks")["files"] = [
            {
                "path": RUNTIME_LOCK_PATH,
                "sha256": reference(query.root, RUNTIME_LOCK_PATH)["sha256"],
            }
        ]
    elif fault == "missing-package":
        (query.root / MANIFEST).write_text("[deps]\n", encoding="utf-8")
        require_object(
            require_array(require_object(producer["dependency_locks"], "locks")["files"], "files")[
                0
            ],
            "lock",
        )["sha256"] = reference(query.root, MANIFEST)["sha256"]
    elif fault == "launcher":
        query = replace(query, interpreter=Path("/bin/true"))
    elif fault == "launcher-bytes":
        (query.root / ENTRY).write_bytes(b"changed launcher")
    elif fault == "gpu-route":
        # The launch is unpinned on purpose, even when this process inherits a BLAS pin.
        gpu = {"backend_id": "reactant_xla", "provider_id": "reactant_project_owned_optimizer"}
        execution = require_object(query.execution, "execution")
        unpinned = {
            name: value
            for name, value in query.environment.items()
            if name != "OPENBLAS_NUM_THREADS"
        }
        query = replace(
            query, execution={**execution, **gpu, "device_id": "gfx1151"}, environment=unpinned
        )
    elif fault == "host":
        query = replace(query, environment=query.environment | {"PATH": ""})
    else:
        require_object(producer["source"], "source")["tree"] = "c" * 40
    source = source_projection(identity)
    # When: capture authenticates actual launcher bytes, source and locked package closure.
    with pytest.raises(BenchmarkError, match=re.escape(message)) as failure:
        capture_registered_runtime(query, producer, source)
    # Then: missing facts never become invented host, package or build absence.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_refuse_probe_replay_when_timed_environment_differs(
    tmp_path: Path, registered_source_git: None
) -> None:
    del registered_source_git
    # Given: untimed synthetic public receipts retained with exact launcher/env.
    query, cell, _producer, identity = registered_repository(tmp_path)
    directory = query.root / "build/probe-control"
    observed = query_runtime_identity(replace(query, log_directory=directory))
    verify_runtime_identity(identity, observed)
    binding = retained_binding(query, cell, identity)
    binding["environment"] = {}
    # When: replay joins probe launch to timed route.
    with pytest.raises(BenchmarkError, match="probe launch differs from timed route") as failure:
        verify_runtime_query_receipt(directory, binding, identity)
    # Then: drift refuses even when public output bytes have not changed.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.mark.parametrize(
    "measure",
    [pytest.param(False, id="untimed-probe"), pytest.param(True, id="timed-inference")],
)
def test_should_refuse_forward_launch_when_no_bound_argv_is_supplied(
    measure: bool,
) -> None:
    # Given: either clock mode, without the bound argv required for all ordinary forward work.
    request: JsonObject = {
        "kind": "execute",
        "timeout_milliseconds": 1000,
        "work_directory": "probe",
        "operation": "forward",
        "measure": measure,
        "engine_id": "dotnet_educational",
        "observe_utilization": False,
    }
    # When: the existing worker admits operation and clock scope before opening inputs.
    with pytest.raises(
        BenchmarkError, match="registered build requires an untimed bound argv"
    ) as failure:
        worker._execute(-1, -1, request)
    # Then: neither untimed probes nor approved timed inference bypass launch binding.
    assert failure.value.code == "BENCH_WORKER_PROTOCOL"
