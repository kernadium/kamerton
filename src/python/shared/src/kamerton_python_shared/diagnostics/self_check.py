"""Python self-check adaptation of the one designated canonical judge.

The reference judges retained outputs; it does not produce engine results through
this leaf. Asset admission, resolution and NoEvidence have one implementation.
Engine capture, reset snapshot policy and verdict publication remain engine-owned.
"""

from dataclasses import dataclass
from typing import Literal, final

from kamerton_canonical.data_type.errors import DataTypeError
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_asset_codec import (
    decode_tolerance_asset as _decode_tolerance_asset,
)
from kamerton_canonical.diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
    resolve_effective_absolute_bounds,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_python_shared.diagnostics._reset_snapshot import (
    ResetSnapshotValidation,
    require_moment_snapshot,
    require_parameter_snapshot,
)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ComparisonNoEvidence:
    """Keep the existing report refusal shape without producing engine values."""

    status: Literal["no_evidence"]
    reason_id: str
    detail_ids: tuple[str, ...]


def decode_tolerance_asset(
    payload: bytes, *, expected_byte_count: int, expected_sha256: str
) -> GraphPhaseToleranceAsset:
    """Preserve the existing selftest numeric-mode refusal type and ordering."""

    try:
        return _decode_tolerance_asset(
            payload, expected_byte_count=expected_byte_count, expected_sha256=expected_sha256
        )
    except DataTypeError as error:
        raise CanonicalReferenceError(str(error)) from error


__all__ = [
    "ComparisonNoEvidence",
    "ElementaryRouteBinding",
    "NoEvidence",
    "ResetSnapshotValidation",
    "canonical_elementary_envelope_catalog",
    "decode_optimizer_tolerance_asset",
    "decode_tolerance_asset",
    "require_moment_snapshot",
    "require_parameter_snapshot",
    "resolve_effective_absolute_bounds",
]
