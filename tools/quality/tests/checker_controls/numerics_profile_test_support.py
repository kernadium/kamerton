"""Shared NUMERICS-001 profile test stub for release-verification unit tests."""

from __future__ import annotations

import pytest
from kamerton_quality.decision_contracts import numerics_profile_check

_PASSING_PROFILE = numerics_profile_check.InstalledNumericsProfile(
    implementation="cpython",
    profile_id="canonical_r32_pinned_numpy_2_5_5_v1",
    cpython="3.14",
    numpy="2.5.5",
    pylock_numpy="2.5.5",
    quality_lock_numpy="2.5.5",
    glibc="2.44",
    blas_build="OpenBLAS",
    blas_library_path="numpy.libs/libscipy_openblas64_.so",
    blas_library_byte_count=1,
    blas_library_sha256="0" * 64,
    blas_runtime="scipy-openblas",
    controls={},
    dispatch={},
)


def stub_passing_numerics_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the live NUMERICS-001 probe with a synthetic passing profile in unit tests."""

    monkeypatch.setattr(
        numerics_profile_check,
        "validate_numerics_generation_profile",
        lambda _root: _PASSING_PROFILE,
    )


__all__ = ["stub_passing_numerics_profile"]
