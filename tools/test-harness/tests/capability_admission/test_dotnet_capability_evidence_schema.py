"""Public schema validation controls for .NET capability evidence in measurement admission."""

from __future__ import annotations

from pathlib import Path

import pytest
from benchmark_capability_answer_support import write_capability_bundle
from benchmark_fake_engine import fake_capability_fixture
from benchmark_optimized_fake import optimized_capability_fixture
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.measurement.measurement_admission import verified_capabilities


def _write_dotnet_bundle(
    root: Path, *, optimized: bool, mutate: str | None = None
) -> tuple[JsonObject, JsonObject]:
    capabilities, evidence = (
        optimized_capability_fixture(lanes=8) if optimized else fake_capability_fixture()
    )
    execution: JsonObject = {
        "engine_id": "dotnet_optimized" if optimized else "dotnet_educational",
        "backend_id": "cpu_simd" if optimized else "cpu_scalar",
        "provider_id": "project_owned_simd" if optimized else "project_owned_scalar",
        "device_id": "host_cpu",
        "target_id": "cpu",
        "configuration_id": "synthetic_dotnet",
        "compute_dtype": "fp32",
        "storage_dtype": "fp32",
        "accumulation_dtype": "fp32",
        "master_dtype": "fp32",
        "materialization_permission": "forbid",
    }
    if mutate == "extra-field":
        evidence["undeclared_extra_field"] = True
    elif mutate == "wrong-schema":
        evidence["schema"] = "kamerton.foreign_capability_evidence/v1"
    elif mutate == "missing-battery":
        evidence.pop("battery_revision")
    binding, _request = write_capability_bundle(root, capabilities, evidence, execution)
    return execution, binding


@pytest.mark.parametrize(
    ("optimized", "mutate"),
    [
        pytest.param(False, "extra-field", id="edu-extra-field"),
        pytest.param(False, "wrong-schema", id="edu-wrong-schema"),
        pytest.param(False, "missing-battery", id="edu-missing-battery"),
        pytest.param(True, "extra-field", id="opt-extra-field"),
        pytest.param(True, "wrong-schema", id="opt-wrong-schema"),
    ],
)
def test_should_reject_malformed_dotnet_evidence_when_verified_capabilities_runs(
    tmp_path: Path, optimized: bool, mutate: str
) -> None:
    # Given: a .NET capability bundle whose capability.json violates the public evidence schema.
    execution, binding = _write_dotnet_bundle(tmp_path, optimized=optimized, mutate=mutate)
    # When: measurement admission verifies the .NET capability bundle.
    with pytest.raises(BenchmarkError) as failure:
        verified_capabilities(tmp_path, execution, binding)
    # Then: schema validation refuses malformed .NET evidence before accepting capability rows.
    assert failure.value.code == "BENCH_PUBLIC_SCHEMA"


@pytest.mark.parametrize(
    "optimized",
    [
        pytest.param(False, id="dotnet-educational"),
        pytest.param(True, id="dotnet-optimized"),
    ],
)
def test_should_accept_valid_dotnet_evidence_when_verified_capabilities_runs(
    tmp_path: Path, optimized: bool
) -> None:
    # Given: a schema-valid .NET capability bundle for either educational or optimized engine.
    execution, binding = _write_dotnet_bundle(tmp_path, optimized=optimized)
    # When: measurement admission verifies the .NET capability bundle.
    capabilities = verified_capabilities(tmp_path, execution, binding)
    # Then: schema and row verification accept the valid capability document.
    assert capabilities["dtype_denominator_id"] == "kamerton:engine_protocol:1.0"
