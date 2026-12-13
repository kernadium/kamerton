"""Pure record projections over authenticated selftest fixture declarations and captures."""

from typing import Any, cast

from ..protocol.record_identity import payload_identity


def authenticated_selftest_template(
    inventory: dict[str, Any], fixture_id: str, numeric_mode: str
) -> dict[str, Any]:
    """Project one already authenticated declared row, without admitting an engine route."""

    return cast(
        dict[str, Any],
        next(
            row["row"]
            for row in inventory["route_templates"]
            if row["numeric_mode"] == numeric_mode and row["row"]["fixture_id"] == fixture_id
        ),
    )


SELFTEST_COMMON_ROLES = {
    "dtype_scalar_conversion_kat": (
        "scalar_conversion",
        "kamerton:engine_protocol:1.0",
        "application/octet-stream",
    ),
    "normal_random_numbers_kat": (
        "normal_random_numbers",
        "kamerton:engine_protocol:1.0",
        "application/octet-stream",
    ),
    "random_permutation_kat": (
        "random_permutation",
        "kamerton:engine_protocol:1.0",
        "application/octet-stream",
    ),
    "initialization_kat": (
        "initial_parameters",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    ),
}


def project_selftest_common_row(
    declared: dict[str, Any],
    fixture_id: str,
    input_sha256: str,
    payloads: tuple[bytes, bytes],
    passed: bool,
) -> dict[str, Any]:
    """Shape an engine-supplied exact-byte result without executing a fixture."""

    if (fixture_id, input_sha256) != (declared["fixture_id"], declared["input_sha256"]):
        raise ValueError("selftest common execution differs from declared fixture input")
    expected = payload_identity(*SELFTEST_COMMON_ROLES[fixture_id], payloads[0])
    observed = payload_identity(*SELFTEST_COMMON_ROLES[fixture_id], payloads[1])
    if expected["sha256"] != declared["comparison"]["expected_sha256"]:
        raise ValueError("selftest common expected bytes differ from retained answer")
    return {
        "fixture_id": fixture_id,
        "comparison_kind": "exact_bytes",
        "expected_identity": expected,
        "observed_identity": observed,
        "comparison_evidence": {
            "expected_sha256": expected["sha256"],
            "observed_sha256": observed["sha256"],
        },
        "verdict": "passed" if passed else "failed",
    }


__all__ = [
    "SELFTEST_COMMON_ROLES",
    "authenticated_selftest_template",
    "project_selftest_common_row",
]
