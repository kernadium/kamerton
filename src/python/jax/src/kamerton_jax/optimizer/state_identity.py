"""Separate optimizer-state producer provenance from OPT-STATE-001 continuation authority."""

import hashlib
from dataclasses import dataclass
from functools import partial

from kamerton_canonical.configuration import (
    OptimizerStateCompatibility,
    derive_optimizer_state_compatibility,
    optimizer_state_compatibility_bytes,
)
from kamerton_python_shared.configuration.identity_metadata import require_lower_sha256
from kamerton_python_shared.optimizer.state.values import require_compatible_state_identity

from kamerton_jax.configuration import ConfigurationRecord, serialize_configuration

from .errors import OptimizerStateError, OptimizerStateErrorCode


@dataclass(frozen=True, slots=True)
class OptimizerStateIdentity:
    """Retain the producing configuration and the complete closed state projection."""

    configuration_sha256: str
    compatibility: OptimizerStateCompatibility

    def __post_init__(self) -> None:
        require_lower_sha256(
            self.configuration_sha256,
            ValueError,
            "optimizer state producer must be lowercase SHA-256",
        )
        optimizer_state_compatibility_bytes(self.compatibility)


def state_identity(configuration: ConfigurationRecord) -> OptimizerStateIdentity:
    """Derive a state identity from revalidated configuration-owned representation."""

    return OptimizerStateIdentity(
        hashlib.sha256(serialize_configuration(configuration)).hexdigest(),
        derive_optimizer_state_compatibility(configuration),
    )


def require_compatible_identity(
    source: OptimizerStateIdentity, target: OptimizerStateIdentity
) -> None:
    """Require the whole projection, allowing unrelated workload and learning-rate changes."""

    require_compatible_state_identity(
        source,
        target,
        OptimizerStateIdentity,
        partial(OptimizerStateError, OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH),
    )
