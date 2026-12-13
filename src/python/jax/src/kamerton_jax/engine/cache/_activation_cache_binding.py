"""Process-local parameter ownership for one python_jax activation cache."""

from typing import Self, final

from kamerton_python_shared.data_type.storage import identical_view_owners

from kamerton_jax.data_type import TensorView, TensorViewDescriptor
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from ..parameters.parameter_registry import ParameterRegistry

_STORAGE_OPERATIONS = tensor_storage_operations()


def _descriptors(views: tuple[TensorView, ...]) -> tuple[TensorViewDescriptor, ...]:
    for view in views:
        _STORAGE_OPERATIONS.reauthenticate_view(view)
    return tuple(view.descriptor for view in views)


@final
class _GraphCacheScope:
    """Retain exact parameter owners separately from serialized cache metadata."""

    __slots__ = (
        "_parameter_descriptors",
        "_parameter_registry",
        "_parameter_views",
        "batch_identity",
        "configuration_sha256",
        "parameter_generation_id",
    )

    def __init__(
        self,
        configuration_sha256: str,
        parameter_generation_id: str,
        batch_identity: str,
        parameter_registry: ParameterRegistry,
        parameter_views: tuple[TensorView, ...],
    ) -> None:
        self.configuration_sha256 = configuration_sha256
        self.parameter_generation_id = parameter_generation_id
        self.batch_identity = batch_identity
        self._parameter_registry = parameter_registry
        self._parameter_views = parameter_views
        self._parameter_descriptors = _descriptors(parameter_views)

    @classmethod
    def create(
        cls,
        configuration_sha256: str,
        parameter_generation_id: str,
        batch_identity: str,
        parameter_registry: ParameterRegistry,
        parameter_views: tuple[TensorView, ...],
    ) -> Self:
        if (
            type(parameter_registry) is not ParameterRegistry
            or type(parameter_views) is not tuple
            or not parameter_views
            or parameter_generation_id != parameter_registry.parameter_generation_id
        ):
            raise ValueError("activation cache lacks its exact parameter owner")
        registry_views = tuple(entry.tensor_view for entry in parameter_registry.entries)
        if not identical_view_owners(registry_views, parameter_views):
            raise ValueError("activation cache parameter views differ from their registry owner")
        return cls(
            configuration_sha256,
            parameter_generation_id,
            batch_identity,
            parameter_registry,
            parameter_views,
        )

    def matches(
        self,
        configuration_sha256: str,
        parameter_registry: ParameterRegistry,
        batch_identity: str,
    ) -> bool:
        try:
            parameter_views = tuple(entry.tensor_view for entry in parameter_registry.entries)
            return (
                self.configuration_sha256 == configuration_sha256
                and self._parameter_registry is parameter_registry
                and self.parameter_generation_id == parameter_registry.parameter_generation_id
                and self.batch_identity == batch_identity
                and identical_view_owners(parameter_views, self._parameter_views)
                and _descriptors(parameter_views) == self._parameter_descriptors
            )
        except AttributeError, RuntimeError, TypeError, ValueError:
            return False


__all__ = []
