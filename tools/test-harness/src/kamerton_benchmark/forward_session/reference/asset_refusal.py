"""Structured TOL-001 asset refusal binding and smoke-line admission for forward answers."""

from __future__ import annotations

from typing import Final

from ...jsonio import (
    BenchmarkError,
    JsonObject,
    require_exact_fields,
    require_object,
    require_string,
)

BF16_NONDISCRIMINATING_REASON: Final = "bf16_nondiscriminating_at_extent"
UNTRACED_BATCH_REASON: Final = "tolerance_asset_not_derived_at_this_batch"
AUTO_SMOKE_REASONS: Final = frozenset({UNTRACED_BATCH_REASON, BF16_NONDISCRIMINATING_REASON})
_REFUSAL_FIELDS: Final = frozenset({"reason_id", "phase", "comparison_id"})


def is_bf16_nondiscriminating_args(args: tuple[object, ...]) -> bool:
    """Return True only when CanonicalReferenceError carries the exact nondiscriminating code."""
    return args == (BF16_NONDISCRIMINATING_REASON,)


def encode_asset_refusal(
    reason_id: str | None,
    *,
    has_asset: bool,
    phase: str,
    comparison_id: str,
) -> JsonObject | None:
    """Encode an admitted tolerance-asset refusal bound to a stored answer without an asset."""
    if reason_id is None:
        return None
    if has_asset:
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER",
            "stored answer cannot carry both a tolerance asset and an asset refusal",
        )
    if reason_id != BF16_NONDISCRIMINATING_REASON:
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER",
            f"unsupported tolerance asset refusal reason {reason_id!r}",
        )
    return {"reason_id": reason_id, "phase": phase, "comparison_id": comparison_id}


def decode_asset_refusal(
    document: JsonObject,
    *,
    has_asset: bool,
    phase: str,
    comparison_id: str,
) -> str | None:
    """Authenticate a stored answer's bound asset refusal, failing closed on any other reason."""
    raw_refusal = document.get("tolerance_asset_refusal")
    if raw_refusal is None:
        return None
    if has_asset:
        raise BenchmarkError(
            "BENCH_REFERENCE_ANSWER",
            "stored answer cannot carry both a tolerance asset and an asset refusal",
        )
    refusal = require_object(raw_refusal, "tolerance asset refusal")
    require_exact_fields(refusal, _REFUSAL_FIELDS, "tolerance asset refusal")
    reason_id = require_string(refusal["reason_id"], "tolerance asset refusal reason")
    if (
        refusal["phase"] != phase
        or refusal["comparison_id"] != comparison_id
        or reason_id != BF16_NONDISCRIMINATING_REASON
    ):
        raise BenchmarkError("BENCH_REFERENCE_ANSWER", "stored answer asset refusal differs")
    return reason_id


def smoke_only_tolerances(tolerances: list[JsonObject]) -> bool:
    """True when every row lacks a TOL-001 asset solely for an admitted smoke-only reason."""
    return bool(tolerances) and all(
        tol.get("status") == "no_evidence" and tol.get("reason_id") in AUTO_SMOKE_REASONS
        for tol in tolerances
    )


__all__ = [
    "AUTO_SMOKE_REASONS",
    "BF16_NONDISCRIMINATING_REASON",
    "UNTRACED_BATCH_REASON",
    "decode_asset_refusal",
    "encode_asset_refusal",
    "is_bf16_nondiscriminating_args",
    "smoke_only_tolerances",
]
