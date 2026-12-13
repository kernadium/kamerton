"""Engine-neutral checking of live storage observations, not an engine producer."""

from __future__ import annotations

from ..jsonio import (
    JsonObject,
    JsonValue,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
)

_ROLES = frozenset(
    {
        "activations",
        "activation_gradients",
        "compute_parameters",
        "master_parameters",
        "weight_gradients",
        "optimizer_moments",
    }
)
_FIELDS = frozenset(
    {
        "schema",
        "requested_execution",
        "provider_id",
        "producer_source_sha256",
        "storage",
        "accumulation_dtype",
        "contraction",
        "ftz_daz",
        "upcast",
    }
)
_STORAGE = frozenset(
    {"role", "declared_dtype", "observed_dtype", "element_byte_width", "runtime_type_name", "basis"}
)
_SHA256_HEX_LENGTH = 64


def _storage_errors(row: JsonObject, expected: JsonValue) -> set[str]:
    errors: set[str] = set()
    dtype = require_string(row["observed_dtype"], "observed dtype")
    if row["declared_dtype"] != expected or dtype != expected:
        errors.add("dtype_substitution")
    if dtype not in {"bf16", "fp32"} or row["element_byte_width"] != {"bf16": 2, "fp32": 4}.get(
        dtype
    ):
        errors.add("storage_width")
    if (
        row["basis"] != "runtime_query"
        or not require_string(row["runtime_type_name"], "live runtime type").strip()
    ):
        errors.add("not_runtime_observation")
    return errors


def _policy_errors(record: JsonObject, requested: JsonObject) -> set[str]:
    errors: set[str] = set()
    accumulation = require_string(record["accumulation_dtype"], "accumulation dtype")
    if accumulation != requested.get("accumulation_dtype") or accumulation not in {"fp32", "fp64"}:
        errors.add("accumulation")
    if require_string(record["contraction"], "contraction") not in {
        "separate_operations",
        "fma_disclosed",
    }:
        errors.add("contraction_undisclosed")
    if require_string(record["ftz_daz"], "ftz_daz") not in {
        "disabled",
        "enabled_disclosed",
        "not_observable_disclosed",
    }:
        errors.add("ftz_daz_undisclosed")
    if record["upcast"] != "none":
        errors.add("no_native_credit_for_upcast")
    return errors


def check_route_attestation(record: JsonObject, requested: JsonObject) -> JsonObject:
    """A constant/echo or FP32 buffer under a BF16 label cannot earn native BF16 credit.

    The caller separately authenticates the producer and retained observation bytes. This
    checker alone cannot establish that an observation was actually made on hardware.
    """
    require_exact_fields(record, _FIELDS, "route attestation")
    errors: set[str] = set()
    if record["schema"] != "kamerton.route-attestation/v1":
        errors.add("schema")
    if record["requested_execution"] != requested or record["provider_id"] != requested.get(
        "provider_id"
    ):
        errors.add("route_identity")
    source = require_string(record["producer_source_sha256"], "producer source")
    if len(source) != _SHA256_HEX_LENGTH or any(
        character not in "0123456789abcdef" for character in source
    ):
        errors.add("producer_source")
    roles: set[str] = set()
    for value in require_array(record["storage"], "live storage observations"):
        row = require_object(value, "storage role")
        require_exact_fields(row, _STORAGE, "storage observation")
        role = require_string(row["role"], "role")
        if role in roles or role not in _ROLES:
            errors.add("storage_inventory")
        roles.add(role)
        expected = (
            requested.get("compute_dtype")
            if role in {"activations", "activation_gradients", "compute_parameters"}
            else "fp32"
        )
        if role == "optimizer_moments":
            # q8 has multiple typed buffers; only this FP32 attestation schema is implemented.
            expected = requested.get("optimizer_moment_dtype", "fp32")
        errors.update(_storage_errors(row, expected))
    if roles != _ROLES:
        errors.add("storage_inventory")
    errors.update(_policy_errors(record, requested))
    codes: list[JsonValue] = []
    codes.extend(sorted(errors))
    return {
        "status": "passed" if not errors else "failed",
        "codes": codes,
        "hardware_observed_by_checker": False,
        "native_bf16_credit": not errors and requested.get("compute_dtype") == "bf16",
    }
