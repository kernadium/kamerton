"""Real query/retention/replay plumbing over a synthetic engine, never Julia qualification."""

from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import pytest
from benchmark_registered_runtime_support import registered_repository
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_STRING_CHARACTERS,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.publication import checked_threads
from kamerton_benchmark.publication.checked_threads import (
    capture_settings,
    launch_receipts,
    verify_checked_settings,
)
from kamerton_benchmark.publication.child_observation import DIRECT_SCOPE, SCHEMA
from measurement.test_benchmark_measurement_build import located_source_git

registered_source_git = located_source_git
_POSITIONS = tuple(
    f"run{ordinal}/{phase}" for ordinal in (1, 2) for phase in ("forward", "backward")
)


def test_should_read_full_capability_when_checked_query_is_authenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: synthetic graph/query custody with the authentication boundary explicitly doubled.
    for position in _POSITIONS:
        position_dir = tmp_path / position
        position_dir.mkdir(parents=True)
        (position_dir / "process.json").write_bytes(b"{}")
    position_root = tmp_path / "run1/forward"
    target = position_root / "checked-thread-probe"
    outputs = target / "capabilities/outputs"
    outputs.mkdir(parents=True)
    (position_root / "outputs").mkdir()
    (position_root / "outputs/report.json").write_bytes(
        canonical_json_bytes(
            {"provenance": {"snapshots": [{"producer_identity": {"TEST_ONLY": True}}]}}
        )
    )
    affinity: JsonObject = {
        "schema": SCHEMA,
        "scope": DIRECT_SCOPE,
        "status": "observed",
        "process_id": 1,
        "sample_count": 1,
        "consistent": True,
        "cpus": [0],
    }
    (target / "capabilities/request.json").write_bytes(b"{}")
    (outputs / "report.json").write_bytes(b"{}")
    (target / "capabilities/worker-response.json").write_bytes(
        canonical_json_bytes({"child_affinity_observation": affinity})
    )
    sidecar_bytes = b"r" * (MAXIMUM_JSON_STRING_CHARACTERS + 4)
    sidecar_digest = sha256_bytes(sidecar_bytes)
    payloads = outputs / "payloads"
    payloads.mkdir()
    (payloads / sidecar_digest).write_bytes(sidecar_bytes)
    (outputs / "capability.json").write_bytes(
        canonical_json_bytes(
            {
                "executed_runtime_identity": "TEST_ONLY mechanism=pinned_sgemm threads=32",
                "prepared_build_roster": {
                    "path": f"payloads/{sidecar_digest}",
                    "byte_count": str(len(sidecar_bytes)),
                    "sha256": sidecar_digest,
                },
            }
        )
    )
    expected: JsonObject = {"mechanism": "pinned_sgemm", "threads": 32}
    (target / "blas-setting.json").write_bytes(canonical_json_bytes(expected))
    execution: JsonObject = {
        "engine_id": "julia",
        "backend_id": "cpu_blas",
        "provider_id": "julia_project_owned_blas",
        "device_id": "cpu",
    }
    calls: list[Path] = []

    def verified(directory: Path, _execution: JsonObject, binding: JsonObject) -> JsonObject:
        assert directory == target and binding["engine_id"] == execution["engine_id"]
        calls.append(directory)
        return {}

    monkeypatch.setattr(checked_threads, "verified_capabilities", verified)
    # When: the real post-authentication reader verifies the query and receipts are collected.
    receipts = launch_receipts(tmp_path)
    # Then: sidecars are retained in receipts and capability JSON needs no inline base64.
    assert (
        checked_threads._verify_query(position_root, execution, {"child_affinity": [0]}) == expected
    )
    assert calls == [target]
    first_files = require_object(receipts[0], "first receipt")["files"]
    assert {
        "path": f"run1/forward/checked-thread-probe/capabilities/outputs/payloads/{sidecar_digest}",
        "byte_count": str(len(sidecar_bytes)),
        "sha256": sidecar_digest,
    } in cast(list[JsonObject], first_files)


@pytest.fixture
def checked(tmp_path: Path, registered_source_git: None) -> tuple[Path, Path, JsonObject]:
    del registered_source_git
    query, cell, producer, _identity = registered_repository(tmp_path)
    directory = query.root / "build/checked-launch-controls"
    environment = query.environment | {
        "OPENBLAS_NUM_THREADS": "1",
        "FAKE_EXECUTED_RUNTIME": "julia 1.13.1 TEST_ONLY_cpu mechanism=pinned_sgemm threads=32",
    }
    for position in _POSITIONS:
        child = directory / position
        (child / "outputs").mkdir(parents=True)
        verb = "forward" if position.endswith("forward") else "backward-from-cache"
        request: JsonObject = {"verb": verb}
        report: JsonObject = {"provenance": {"snapshots": [{"producer_identity": producer}]}}
        process: JsonObject = {
            "process_id": 123,
            "child_affinity": cast(list[JsonValue], sorted(os.sched_getaffinity(0))),
            "timeout_milliseconds": 90_000,
            "argv": [
                str(query.interpreter),
                verb,
                "--request",
                "request.json",
                "--report",
                "outputs/report.json",
            ],
            "environment": cast(JsonObject, environment),
        }
        for name, record in (
            ("request.json", request),
            ("outputs/report.json", report),
            ("process.json", process),
        ):
            (child / name).write_bytes(canonical_json_bytes(record))
    return query.root, directory, cell.requested_execution


def test_should_capture_reported_not_inherited_threads_when_actual_capability_queries_run(
    checked: tuple[Path, Path, JsonObject],
) -> None:
    # Given: a Python stand-in that reports 32 threads while its environment says one.
    root, directory, execution = checked
    # When: all four real worker launches/query owners retain and replay their receipts.
    computation = capture_settings(root, directory, execution)
    assert computation is not None
    verify_checked_settings(directory, execution, computation, launch_receipts(directory))
    # Then: the selected count is read from actual capability artifacts, never producer fiction.
    assert require_object(computation["execution_settings"], "settings")[
        "engine_reported_threads"
    ] == {
        "mechanism": "pinned_sgemm",
        "threads": 32,
    }
    for position in _POSITIONS:
        response = load_json(
            directory / position / "checked-thread-probe/capabilities/worker-response.json", "query"
        )
        assert response["duration_ns"] is None


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("copy", id="thread-copy"),
        pytest.param("affinity", id="child-set"),
        pytest.param("receipt", id="missing-receipt"),
    ],
)
def test_should_refuse_rebound_metadata_when_checked_receipt_hashes_are_rebuilt(
    checked: tuple[Path, Path, JsonObject],
    fault: str,
) -> None:
    # Given: an explicitly synthetic complete query set and one adjacent mutation.
    root, directory, execution = checked
    computation = capture_settings(root, directory, execution)
    assert computation is not None
    if fault == "copy":
        path = directory / _POSITIONS[0] / "checked-thread-probe/blas-setting.json"
        path.write_bytes(canonical_json_bytes({"mechanism": "pinned_sgemm", "threads": 31}))
    elif fault == "affinity":
        path = directory / _POSITIONS[0] / "process.json"
        record = load_json(path, "child")
        record["child_affinity"] = [min(os.sched_getaffinity(0))]
        path.write_bytes(canonical_json_bytes(record))
    receipts = launch_receipts(directory)
    if fault == "receipt":
        receipts.pop()
    # When: actual evidence/setting joins are checked even after re-digesting metadata.
    # Then: the join refuses the mutated evidence.
    with pytest.raises(BenchmarkError):
        verify_checked_settings(directory, execution, computation, receipts)
    # Then: neither a copied count, a different child set nor a truncated denominator passes.
