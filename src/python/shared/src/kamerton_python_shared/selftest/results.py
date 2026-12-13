"""Wire-only selftest identities and complete numerical row projection."""

from typing import Any

from kamerton_canonical.runner.protocol.record_identity import payload_identity

from ..runner.artifact_formats import TENSORPACK_CONTRACT, TENSORPACK_MEDIA_TYPE


def tensorpack_identity(name: str, payload: bytes) -> dict[str, Any]:
    return payload_identity(
        name,
        TENSORPACK_CONTRACT,
        TENSORPACK_MEDIA_TYPE,
        payload,
    )


def numerical_selftest_result(
    declaration: dict[str, Any],
    evidence: dict[str, Any],
    expected: list[dict[str, Any]],
    observed: list[dict[str, Any]],
    statuses: list[str],
) -> dict[str, Any]:
    if not statuses or any(status not in ("pass", "fail", "no_evidence") for status in statuses):
        raise ValueError("selftest numerical row has an empty or foreign canonical status")
    status = (
        "no_evidence"
        if "no_evidence" in statuses
        else ("pass" if all(status == "pass" for status in statuses) else "fail")
    )
    return {
        "fixture_id": declaration["fixture_id"],
        "comparison_kind": "numerical",
        "expected_identity": expected,
        "observed_identity": observed,
        "comparison_evidence": evidence,
        "verdict": status,
    }
