"""Runner composition for python_jax's optimizer-owned state allocation port."""

from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads

from kamerton_jax._internal.optimizer_device_adapter import (
    JaxOptimizerDeviceOperations,
    ParameterRegistrySource,
)
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.engine import ParameterRegistry
from kamerton_jax.optimizer import (
    OptimizerState,
    OptimizerStateAndLedger,
    OptimizerStateDump,
    create_state,
    dump_state,
    load_state,
)


def compose_optimizer_state(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
) -> OptimizerState:
    """Wire engine state to optim-owned ports without interpreting policy."""

    return create_state(
        configuration,
        ParameterRegistrySource(parameters),
        JaxOptimizerDeviceOperations(),
    )


def compose_optimizer_state_load(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    payloads: OptimizerStateArtifactPayloads,
    descriptor_identity: PayloadIdentity,
) -> OptimizerStateAndLedger:
    """Wire one authenticated checkpoint to the engine upload adapter."""

    return load_state(
        configuration,
        ParameterRegistrySource(parameters),
        payloads,
        descriptor_identity,
        JaxOptimizerDeviceOperations(),
    )


def compose_optimizer_state_dump(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    candidate: OptimizerStateAndLedger,
) -> OptimizerStateDump:
    """Wire one resident optimizer snapshot to the checkpoint-only download adapter."""

    return dump_state(
        configuration,
        ParameterRegistrySource(parameters),
        candidate,
        JaxOptimizerDeviceOperations(),
    )


__all__ = [
    "compose_optimizer_state",
    "compose_optimizer_state_dump",
    "compose_optimizer_state_load",
]
