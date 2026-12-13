"""OPT-STATE-001 compatibility admission and retained producer provenance."""

from dataclasses import dataclass
from functools import partial

from kamerton_canonical.configuration import (
    OptimizerStateCompatibility,
    derive_optimizer_state_compatibility,
    optimizer_state_compatibility_bytes,
    parse_configuration,
    validate_configuration,
)
from kamerton_python_shared.configuration.identity_metadata import require_lower_sha256
from kamerton_python_shared.optimizer.state.values import require_compatible_state_identity

from kamerton_triton.configuration import AdmittedConfiguration

from .errors import OptimizerStateError, OptimizerStateErrorCode


@dataclass(frozen=True, slots=True)
class OptimizerStateIdentity:
    """Keep the producing configuration distinct from reusable state compatibility."""

    configuration_sha256: str
    compatibility: OptimizerStateCompatibility

    def __post_init__(self) -> None:
        require_lower_sha256(
            self.configuration_sha256,
            ValueError,
            "optimizer state producer identity must be lowercase SHA-256",
        )
        optimizer_state_compatibility_bytes(self.compatibility)


def state_identity(configuration: AdmittedConfiguration) -> OptimizerStateIdentity:
    """Derive compatibility solely from a reauthenticated target configuration."""

    payload = configuration.serialize()
    parsed = parse_configuration(
        payload,
        expected_byte_count=configuration.byte_count,
        expected_sha256=configuration.configuration_sha256,
    )
    return OptimizerStateIdentity(
        configuration.configuration_sha256,
        derive_optimizer_state_compatibility(validate_configuration(parsed)),
    )


def require_compatible_identity(
    source: OptimizerStateIdentity,
    target: OptimizerStateIdentity,
) -> None:
    """Compare the full projection; producer configuration equality is not admission."""

    require_compatible_state_identity(
        source,
        target,
        OptimizerStateIdentity,
        partial(OptimizerStateError, OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH),
    )
