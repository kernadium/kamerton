"""JAX reset-material composition using the pending family-owned host mechanism.

Only backend-free configuration, lineage, PRNG and seam records are shared. No
canonical engine, optimizer numerical codec, or runner implementation is consumed.
"""

from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialProviderPort,
)
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_python_shared.initialization.lineage import authenticate_initialization_record
from kamerton_python_shared.neuron_reset.material_provider import snapshot_reset_material_provider

from kamerton_jax.configuration import (
    ConfigurationRecord,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)


def optimizer_reset_material_provider(
    configuration: ConfigurationRecord, initialization_record: InitializationRecord
) -> OptimizerResetMaterialProviderPort:
    """Snapshot current configuration and separate lineage before admitting requests."""

    return snapshot_reset_material_provider(
        configuration,
        initialization_record,
        (
            serialize_configuration,
            lambda payload, digest: validate_configuration(
                parse_configuration(
                    payload, expected_byte_count=len(payload), expected_sha256=digest
                )
            ),
        ),
        authenticate_initialization_record,
        require_optimizer_configuration=False,
    )


__all__ = ["optimizer_reset_material_provider"]
