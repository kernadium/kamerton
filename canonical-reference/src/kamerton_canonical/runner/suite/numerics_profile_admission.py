"""Admit generation only under the CPython minor version committed by NUMERICS-001."""

from __future__ import annotations

import sys
from typing import Final

from ...errors import CanonicalReferenceError

# Contract: NUMERICS-001 pins CPython major.minor; the running patch is recorded, never compared.
_PYTHON_VERSION_COMPONENT_COUNT: Final = 2


def _running_interpreter_identity() -> tuple[str, tuple[int, int, int]]:
    return (
        sys.implementation.name,
        (sys.version_info.major, sys.version_info.minor, sys.version_info.micro),
    )


def _pinned_cpython_version(decision: dict[str, object]) -> tuple[int, int]:
    revision = decision.get("revision")
    if type(revision) is not int or revision < 1:
        raise CanonicalReferenceError("NUMERICS-001 revision is invalid")
    normative = decision.get("normative_value")
    if type(normative) is not dict:
        raise CanonicalReferenceError("NUMERICS-001 normative value is invalid")
    profile = normative.get("pinned_generation_profile")
    if type(profile) is not dict:
        raise CanonicalReferenceError("NUMERICS-001 pinned generation profile is invalid")
    version = profile.get("cpython")
    if type(version) is not str:
        raise CanonicalReferenceError("NUMERICS-001 CPython pin is invalid")
    parts = version.split(".")
    if (
        len(parts) != _PYTHON_VERSION_COMPONENT_COUNT
        or any(not part.isascii() or not part.isdecimal() for part in parts)
        or any(len(part) > 1 and part.startswith("0") for part in parts)
    ):
        raise CanonicalReferenceError("NUMERICS-001 CPython pin is invalid")
    return (int(parts[0]), int(parts[1]))


def require_pinned_cpython(decision: dict[str, object]) -> None:
    """Require CPython with the pinned minor version; every patch of it is admitted."""

    expected = _pinned_cpython_version(decision)
    implementation, observed = _running_interpreter_identity()
    if implementation != "cpython" or observed[:_PYTHON_VERSION_COMPONENT_COUNT] != expected:
        expected_text = ".".join(str(part) for part in expected)
        observed_text = ".".join(str(part) for part in observed)
        raise CanonicalReferenceError(
            f"pinned generation requires CPython {expected_text}; "
            f"found {implementation} {observed_text}"
        )


__all__ = ["require_pinned_cpython"]
