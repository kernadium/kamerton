"""Engine-owned precision proposals, never runtime qualification.

Required stores and the compiler are unchanged. Characterised BF16 subnormal
flush and its narrow characterization scope are disclosed in
tools/docs-site/content/include/numerics.md; no unpublished hardware predicate or
repeatability assessment is implied.
"""

from dataclasses import dataclass
from typing import Literal

from .errors import EngineError, EngineErrorCode

type ProfileDtype = Literal["fp32", "bf16"]


@dataclass(frozen=True, slots=True)
class PrivateExecutionProfile:
    """One source proposal; these values neither register nor qualify a provider."""

    compute_dtype: ProfileDtype


PRIVATE_EXECUTION_PROFILES = (
    PrivateExecutionProfile("fp32"),
    PrivateExecutionProfile("bf16"),
)


def private_execution_profile(dtype: str) -> PrivateExecutionProfile | None:
    """Select only an exact owner precision proposal."""
    return next(
        (item for item in PRIVATE_EXECUTION_PROFILES if item.compute_dtype == dtype),
        None,
    )


def require_native_graph_profile(dtype: str) -> None:
    """Require an offered precision before graph work; conversion is a separate KAT."""
    profile = private_execution_profile(dtype)
    if profile is None:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_EXECUTION_PROFILE, "native graph profile is absent"
        )
