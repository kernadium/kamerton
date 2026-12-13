"""Runner-owned adapter from the engine registry to the optimizer port."""

from collections.abc import Mapping
from typing import Final, final

from ...data_type import FloatTensor
from ...engine.registry import ParameterRegistry, parameter_fingerprint, parameter_generation_id
from ...errors import CanonicalReferenceError
from ...optimizer.ports import (
    OptimizerParameterRegistryPort,
    OptimizerRegistryError,
    OptimizerStorageSpec,
)


@final
class CanonicalOptimizerParameterRegistryAdapter:
    """Adapt engine-owned registry behavior to the optimizer-owned consumer port."""

    __slots__ = ()

    def specifications(
        self, registry: Mapping[str, FloatTensor]
    ) -> tuple[OptimizerStorageSpec, ...]:
        return tuple(
            OptimizerStorageSpec(name=name, shape=tensor.shape) for name, tensor in registry.items()
        )

    def fingerprint(self, registry: Mapping[str, FloatTensor]) -> str:
        try:
            if type(registry) is ParameterRegistry:
                return registry.parameter_fingerprint_sha256
            return parameter_fingerprint(registry)
        except CanonicalReferenceError as error:
            raise OptimizerRegistryError(str(error)) from error

    def generation_id(self, registry: Mapping[str, FloatTensor], fingerprint: str) -> str:
        try:
            if (
                type(registry) is not ParameterRegistry
                and parameter_fingerprint(registry) != fingerprint
            ):
                raise OptimizerRegistryError("parameter bytes changed during authentication")
            return parameter_generation_id(registry, authenticated_fingerprint=fingerprint)
        except CanonicalReferenceError as error:
            raise OptimizerRegistryError(str(error)) from error

    def bind_generation(
        self, registry: Mapping[str, FloatTensor], generation_id: str, fingerprint: str
    ) -> Mapping[str, FloatTensor]:
        try:
            return ParameterRegistry._from_authenticated_snapshot(
                registry, generation_id, fingerprint
            )
        except CanonicalReferenceError as error:
            raise OptimizerRegistryError(str(error)) from error


_CANONICAL_OPTIMIZER_PARAMETER_REGISTRY: Final[OptimizerParameterRegistryPort] = (
    CanonicalOptimizerParameterRegistryAdapter()
)


def canonical_optimizer_parameter_registry_port() -> OptimizerParameterRegistryPort:
    """Return the stateless runner composition behind the optimizer-owned port."""

    return _CANONICAL_OPTIMIZER_PARAMETER_REGISTRY
