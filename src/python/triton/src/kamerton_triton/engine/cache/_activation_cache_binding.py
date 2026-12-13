"""Process-local owner and mutation bindings for one python_triton activation cache."""

from typing import Never, Self, final

from kamerton_python_shared.data_type.storage import identical_view_owners

from kamerton_triton.data_type import TensorView, TensorViewDescriptor
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.kernels.cache import OneUseCacheCustody

from .._owned_tensor import EngineDeviceOperations
from ..parameters.parameter_registry import ParameterRegistry

type _ObservedScope = tuple[str, KernelExecutionScope, ParameterRegistry]


def _descriptors(
    views: tuple[TensorView, ...], operations: EngineDeviceOperations
) -> tuple[TensorViewDescriptor, ...]:
    for view in views:
        operations.reauthenticate_view(view)
    return tuple(view.descriptor for view in views)


def _versions(views: tuple[TensorView, ...], operations: EngineDeviceOperations) -> tuple[int, ...]:
    for view in views:
        operations.reauthenticate_view(view)
    return tuple(operations.mutation_version(view) for view in views)


@final
class _GraphCacheScope:
    """Retain exact parameter owners separately from reusable scope labels."""

    __slots__ = (
        "_parameter_descriptors",
        "_parameter_registry",
        "_parameter_versions",
        "_parameter_views",
        "configuration_sha256",
        "execution_scope",
    )

    def __init__(
        self,
        configuration_sha256: str,
        execution_scope: KernelExecutionScope,
        parameter_registry: ParameterRegistry,
        parameter_views: tuple[TensorView, ...],
    ) -> None:
        self.configuration_sha256 = configuration_sha256
        self.execution_scope = execution_scope
        self._parameter_registry = parameter_registry
        self._parameter_views = parameter_views
        operations = parameter_registry.device_operations
        self._parameter_descriptors = _descriptors(parameter_views, operations)
        self._parameter_versions = _versions(parameter_views, operations)

    @property
    def device_operations(self) -> EngineDeviceOperations:
        """The operations of the backend adapter that admitted the owning parameters."""

        return self._parameter_registry.device_operations

    @classmethod
    def create(
        cls,
        configuration_sha256: str,
        execution_scope: KernelExecutionScope,
        parameter_registry: ParameterRegistry,
        parameter_views: tuple[TensorView, ...],
    ) -> Self:
        if (
            type(parameter_registry) is not ParameterRegistry
            or type(execution_scope) is not KernelExecutionScope
            or type(parameter_views) is not tuple
            or not parameter_views
            or execution_scope.parameter_generation_id != parameter_registry.parameter_generation_id
        ):
            raise ValueError("activation cache lacks its exact parameter owner")
        registry_views = tuple(entry.tensor_view for entry in parameter_registry.entries)
        if not identical_view_owners(registry_views, parameter_views):
            raise ValueError("activation cache parameter views differ from their registry owner")
        return cls(
            configuration_sha256,
            execution_scope,
            parameter_registry,
            parameter_views,
        )

    def matches(
        self,
        configuration_sha256: str,
        execution_scope: KernelExecutionScope,
        parameter_registry: ParameterRegistry,
    ) -> bool:
        try:
            parameter_views = tuple(entry.tensor_view for entry in parameter_registry.entries)
            return (
                self.configuration_sha256 == configuration_sha256
                and self.execution_scope == execution_scope
                and self._parameter_registry is parameter_registry
                and execution_scope.parameter_generation_id
                == parameter_registry.parameter_generation_id
                and identical_view_owners(parameter_views, self._parameter_views)
                and _descriptors(parameter_views, self.device_operations)
                == self._parameter_descriptors
                and _versions(parameter_views, self.device_operations) == self._parameter_versions
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False


def _refuse_stale_cache() -> Never:
    raise ValueError("activation cache is stale, foreign, or consumed")


class _GraphCacheBinding(OneUseCacheCustody[TensorView, _ObservedScope]):
    """Authenticate exact graph and parameter owners under one-use authority."""

    _binding_sealed_message = "graph activation cache binding was already sealed"
    _stale_cache_failure = staticmethod(_refuse_stale_cache)

    __slots__ = ("_retained", "_scope", "_versions")

    def __init__(
        self,
        cache: object,
        scope: _GraphCacheScope,
        retained: tuple[TensorView, ...],
    ) -> None:
        super().__init__()
        self._retained = retained
        self._scope = scope
        self._versions = _versions(retained, scope.device_operations)
        self.bind(cache)

    def _matches(
        self,
        cache: object,
        observed_scope: _ObservedScope,
        retained: tuple[TensorView, ...],
    ) -> bool:
        configuration_sha256, execution_scope, parameter_registry = observed_scope
        return (
            self._cache is cache
            and self._scope.matches(
                configuration_sha256,
                execution_scope,
                parameter_registry,
            )
            and identical_view_owners(retained, self._retained)
            and _versions(retained, self._scope.device_operations) == self._versions
        )


__all__ = []
