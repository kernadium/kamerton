"""Synthetic schema controls for the shared checker; no live hardware proof."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.publication.route_attestation import check_route_attestation

_ROOT = Path(__file__).resolve().parents[4]
_ENGINES = [
    str(require_object(row, "engine")["engine_id"])
    for row in require_array(
        load_json(_ROOT / "spec/engines.json", "engines")["engines"], "engines"
    )
]


def _observation(engine: str) -> tuple[JsonObject, JsonObject]:
    requested: JsonObject = {
        "engine_id": engine,
        "provider_id": "synthetic_provider",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
    }
    rows: list[JsonValue] = []
    for role in (
        "activations",
        "activation_gradients",
        "compute_parameters",
        "master_parameters",
        "weight_gradients",
        "optimizer_moments",
    ):
        dtype = (
            "bf16"
            if role in {"activations", "activation_gradients", "compute_parameters"}
            else "fp32"
        )
        rows.append(
            {
                "role": role,
                "declared_dtype": dtype,
                "observed_dtype": dtype,
                "element_byte_width": 2 if dtype == "bf16" else 4,
                "runtime_type_name": "synthetic_runtime_type",
                "basis": "runtime_query",
            }
        )
    return requested, {
        "schema": "kamerton.route-attestation/v1",
        "requested_execution": requested,
        "provider_id": "synthetic_provider",
        "producer_source_sha256": "a" * 64,
        "storage": rows,
        "accumulation_dtype": "fp32",
        "contraction": "separate_operations",
        "ftz_daz": "disabled",
        "upcast": "none",
    }


@pytest.mark.parametrize(
    "engine",
    [pytest.param(engine, id=engine) for engine in _ENGINES],
    ids=[
        "cpp_hip",
        "cpp_kokkos",
        "dotnet_educational",
        "dotnet_optimized",
        "julia",
        "mojo",
        "python_iree",
        "python_jax",
        "python_triton",
        "rust_burn",
        "rust_cubecl",
        "rust_educational",
        "rust_optimized",
    ],
)
def test_should_reject_fp32_storage_when_any_engine_labels_the_live_object_bf16(
    engine: str,
) -> None:
    # Given: a synthetic shape-compatible positive record for this registered engine.
    requested, record = _observation(engine)
    positive = check_route_attestation(record, requested)
    assert positive["status"] == "passed" and positive["hardware_observed_by_checker"] is False
    # When: the actual observed storage is FP32 under the unchanged BF16 declaration.
    row = require_object(require_array(record["storage"], "storage")[0], "role")
    row.update(observed_dtype="fp32", element_byte_width=4)
    negative = check_route_attestation(record, requested)
    # Then: every engine is subject to the same type/width predicate, with no native credit.
    assert negative["status"] == "failed" and "dtype_substitution" in require_array(
        negative["codes"], "codes"
    )
    assert negative["native_bf16_credit"] is False


@pytest.mark.parametrize(
    "mutation,code",
    [
        pytest.param("echo", "not_runtime_observation", id="echo-not-runtime"),
        pytest.param("width", "storage_width", id="wrong-width"),
        pytest.param("provider", "route_identity", id="provider-mismatch"),
        pytest.param("accumulation", "accumulation", id="low-precision-accumulator"),
        pytest.param("upcast", "no_native_credit_for_upcast", id="upcast-not-native"),
        pytest.param("ftz", "ftz_daz_undisclosed", id="ftz-missing"),
        pytest.param("missing", "storage_inventory", id="missing-role"),
        pytest.param("duplicate", "storage_inventory", id="duplicate-role"),
    ],
)
def test_should_keep_specific_refusal_when_a_storage_observation_is_incomplete(
    mutation: str, code: str
) -> None:
    # Given: a synthetic record with all mandatory storage roles.
    requested, record = _observation(_ENGINES[0])
    rows = require_array(record["storage"], "rows")
    first = require_object(rows[0], "first")
    # When: one required property is changed or omitted.
    if mutation == "echo":
        first["basis"] = "configuration_echo"
    elif mutation == "width":
        first["element_byte_width"] = 4
    elif mutation == "provider":
        record["provider_id"] = "other"
    elif mutation == "accumulation":
        record["accumulation_dtype"] = "bf16"
    elif mutation == "upcast":
        record["upcast"] = "disclosed_upcast"
    elif mutation == "ftz":
        record["ftz_daz"] = "unknown"
    elif mutation == "missing":
        rows.pop()
    else:
        rows.append(dict(first))
    result = check_route_attestation(record, requested)
    # Then: the corresponding diagnostic remains explicit and no publication authority exists.
    assert result["status"] == "failed" and code in require_array(result["codes"], "codes")
