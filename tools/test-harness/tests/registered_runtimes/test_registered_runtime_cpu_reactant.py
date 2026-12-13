"""Synthetic Julia Reactant CPU target-join authentication controls (defect 8)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_benchmark.runtime import registered_runtime_gpu

_CPU_HOST_TUPLE = '["x86_64-linux-gnu","znver5"]'
_CPU_EXECUTION: JsonObject = {
    "engine_id": "julia",
    "target_id": "native",
    "backend_id": "reactant_xla",
    "provider_id": "reactant_project_owned_cpu_optimizer",
    "device_id": "cpu",
}
_CPU_PREDICATE = "julia.reactant_xla.reactant_project_owned_cpu_optimizer.target_identity_observed"


def _cpu_reactant_fixture(
    tmp_path: Path,
) -> tuple[JsonObject, JsonObject, JsonObject, Path]:
    """Build a synthetic Reactant CPU identity, report, capability evidence, and library file."""
    lib_path = tmp_path / "libReactantExtra.so"
    lib_bytes = b"TEST_ONLY synthetic Reactant CPU native runtime bytes"
    lib_path.write_bytes(lib_bytes)
    producer: JsonObject = {
        "toolchain": [
            {"name": "Reactant.jl", "version": "0.2.312"},
            {"name": "Reactant_jll", "version": "0.0.451+0"},
            {"name": "julia", "version": "1.13.4"},
        ],
        "build_artifacts": {"files": [], "absence_reason": "in_process_reactant_cpu"},
    }
    identity: JsonObject = {
        "engine_id": "julia",
        "requested_execution": dict(_CPU_EXECUTION),
        "producer": producer,
    }
    device_key: JsonObject = {
        "engine_id": "julia",
        "backend_id": "reactant_xla",
        "provider_id": "reactant_project_owned_cpu_optimizer",
        "device_id": "cpu",
        "target_identity": {"scheme": "julia_machine_cpu_tuple", "value": _CPU_HOST_TUPLE},
    }
    predicate: JsonObject = {"predicate_id": _CPU_PREDICATE, "predicate_value": True}
    evidence: JsonObject = {
        "schema": "kamerton.julia_reactant_capability_evidence/v1",
        "device_key": device_key,
        "executed_runtime_identity": "Reactant 0.2.312 / PJRT CPU",
        "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer)),
        "provider_predicates": [predicate],
        "target_join": {
            "pjrt_local_hardware_id": "0",
            "target_value": _CPU_HOST_TUPLE,
            "runtime_path": str(lib_path),
            "runtime_sha256": sha256_bytes(lib_bytes),
        },
    }
    evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
    report: JsonObject = {
        "outputs": [{"path": "outputs/capability.json"}],
        "capabilities": {"device_rows": [device_key], "predicate_rows": [device_key | predicate]},
    }
    return identity, report, evidence, lib_path


def _rehash_evidence(evidence: JsonObject) -> JsonObject:
    updated = copy.deepcopy(evidence)
    updated.pop("assessment_identity", None)
    updated["assessment_identity"] = sha256_bytes(canonical_json_bytes(updated))
    return updated


def test_should_authenticate_reactant_cpu_join_when_library_matches(
    tmp_path: Path,
) -> None:
    # Given: a Reactant CPU observation bound to an existing libReactantExtra.so file.
    identity, report, evidence, lib_path = _cpu_reactant_fixture(tmp_path)
    # When: authenticating live bytes and then replaying offline after removing the live file.
    registered_runtime_gpu.verify_registered_gpu_observation(
        tmp_path, identity, report, evidence, authenticate_live_files=True
    )
    lib_path.unlink()
    registered_runtime_gpu.verify_registered_gpu_observation(
        tmp_path, identity, report, evidence, authenticate_live_files=False
    )
    # Then: live and offline verification both succeed without error.
    assert not lib_path.exists()


@pytest.mark.parametrize(
    ("fault", "expected_match"),
    [
        pytest.param(
            "wrong-hash", "actual observed Reactant CPU runtime digest differs", id="hash"
        ),
        pytest.param("wrong-path-relative", "Reactant CPU runtime path is invalid", id="rel-path"),
        pytest.param("wrong-path-soname", "Reactant CPU runtime path is invalid", id="bad-soname"),
        pytest.param("missing-join", "Reactant CPU actual target join is missing", id="no-join"),
        pytest.param(
            "replaced-library-same-path",
            "actual observed Reactant CPU runtime digest differs",
            id="replaced-file",
        ),
    ],
)
def test_should_refuse_reactant_cpu_observation_when_target_join_or_live_bytes_fail(
    tmp_path: Path, fault: str, expected_match: str
) -> None:
    # Given: an otherwise valid Reactant CPU capability observation with one planted defect.
    identity, report, evidence, lib_path = _cpu_reactant_fixture(tmp_path)
    if fault == "replaced-library-same-path":
        registered_runtime_gpu.verify_registered_gpu_observation(
            tmp_path, identity, report, evidence, authenticate_live_files=True
        )
        lib_path.write_bytes(b"TEST_ONLY replaced library bytes at the same path")
        mutated = evidence
    else:
        mutated = copy.deepcopy(evidence)
        if fault == "missing-join":
            del mutated["target_join"]
        else:
            join = mutated["target_join"]
            assert isinstance(join, dict)
            if fault == "wrong-hash":
                join["runtime_sha256"] = "0" * 64
            elif fault == "wrong-path-relative":
                join["runtime_path"] = "relative/libReactantExtra.so"
            elif fault == "wrong-path-soname":
                other = tmp_path / "libother.so"
                other.write_bytes(b"other library")
                join["runtime_path"] = str(other)
                join["runtime_sha256"] = sha256_bytes(b"other library")
        mutated = _rehash_evidence(mutated)
    # When: live Reactant CPU runtime observation authentication runs.
    with pytest.raises(BenchmarkError, match=expected_match) as failure:
        registered_runtime_gpu.verify_registered_gpu_observation(
            tmp_path, identity, report, mutated, authenticate_live_files=True
        )
    # Then: every tampered join, invalid path, missing join, or replaced file is refused.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"
