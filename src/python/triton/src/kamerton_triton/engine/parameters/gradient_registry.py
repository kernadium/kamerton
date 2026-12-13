"""Complete canonical GRAPH-001 gradient registry publication."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import ClassVar, final

from kamerton_python_shared.parameters.registry_storage import (
    GradientPublication,
    GradientRegistryEntries,
    GradientRegistryValue,
    gradient_parameter_views,
    publish_gradient_entries,
    source_parameter_entries,
)

from kamerton_triton.configuration import ParameterName
from kamerton_triton.data_type import TensorView
from kamerton_triton.kernels import KernelExecutionScope

from .._owned_tensor import (
    EngineDevice,
    storage_identities,
    validate_finite_outputs,
    validate_fresh_fp32_output,
)
from .parameter_registry import ParameterRegistry, ParameterRegistryEntry

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_CONSTRUCTION_TOKEN = object()


class GradientRegistryAuthenticationError(ValueError):
    """A partial, malformed, aliased, or nonfinite gradient set was refused."""


@dataclass(frozen=True, slots=True)
class _GradientRegistryCandidate:
    """One named private gradient awaiting complete registry validation."""

    canonical_name: str
    tensor_view: TensorView


@final
class GradientRegistryEntry(GradientRegistryValue[ParameterName, TensorView]):
    """One canonical parameter name paired with its fresh owned gradient."""

    __slots__ = ("_name", "_tensor_view")
    _immutability_message: ClassVar[str] = "GradientRegistryEntry is immutable"

    _accept_construction_token = staticmethod(lambda token: token is _CONSTRUCTION_TOKEN)
    _construction_message = "gradient entries are created only by their registry owner"


@final
class GradientRegistry(GradientRegistryEntries[GradientRegistryEntry, ParameterName]):
    """One complete ordered gradient set bound to its source parameter generation."""

    __slots__ = (
        "_batch_identity",
        "_configuration_sha256",
        "_entries",
        "_entry_indices",
        "_source_parameter_generation_id",
    )
    _immutability_message: ClassVar[str] = "GradientRegistry is immutable"
    _entry_indices: MappingProxyType[str, int]

    _accept_construction_token = staticmethod(lambda token: token is _CONSTRUCTION_TOKEN)
    _construction_message = "gradient registries are created only by their authenticated owner"
    _scope_before_indices = False

    @classmethod
    def restore(
        cls,
        source_parameters: ParameterRegistry,
        tensors: tuple[tuple[str, TensorView], ...],
        configuration_sha256: str,
        scope: KernelExecutionScope,
    ) -> GradientRegistry:
        """Authenticate a complete fresh upload through the same owner as graph gradients."""

        return cls._create(
            source_parameters,
            tuple(_GradientRegistryCandidate(name, view) for name, view in tensors),
            tuple(item.tensor_view for item in source_parameters),
            configuration_sha256,
            scope,
        )

    @classmethod
    def _create(
        cls,
        source_parameters: ParameterRegistry,
        candidates: tuple[_GradientRegistryCandidate, ...],
        borrowed_views: tuple[TensorView, ...],
        configuration_sha256: str,
        scope: KernelExecutionScope,
    ) -> GradientRegistry:
        entries = _build_entries(source_parameters, candidates, borrowed_views)
        if (
            type(configuration_sha256) is not str
            or _LOWER_SHA256.fullmatch(configuration_sha256) is None
            or type(scope) is not KernelExecutionScope
            or scope.parameter_generation_id != source_parameters.parameter_generation_id
        ):
            raise GradientRegistryAuthenticationError("gradient execution scope is invalid")
        return cls(
            entries,
            configuration_sha256,
            scope.batch_identity,
            source_parameters.parameter_generation_id,
            _CONSTRUCTION_TOKEN,
        )

    @property
    def configuration_sha256(self) -> str:
        """Return the authenticated configuration consumed by graph backward."""

        return self._configuration_sha256

    @property
    def batch_identity(self) -> str:
        """Return the caller-owned identity binding the actual input and target transaction."""

        return self._batch_identity

    _parse_name = staticmethod(ParameterName)


def _build_entries(
    source_parameters: ParameterRegistry,
    candidates: tuple[_GradientRegistryCandidate, ...],
    borrowed_views: tuple[TensorView, ...],
) -> tuple[GradientRegistryEntry, ...]:
    expected_entries = source_parameter_entries(
        source_parameters, ParameterRegistry, GradientRegistryAuthenticationError
    )
    operations = source_parameters.device_operations
    parameter_views = gradient_parameter_views(
        expected_entries, candidates, GradientRegistryAuthenticationError
    )
    occupied = storage_identities((*borrowed_views, *parameter_views), operations)
    device = EngineDevice(parameter_views[0], operations)

    def validate_view(view: TensorView, dimensions: tuple[int, ...], role: str) -> None:
        validate_fresh_fp32_output(view, dimensions, device, occupied, role)

    complete = publish_gradient_entries(
        expected_entries,
        candidates,
        GradientPublication(
            ParameterRegistryEntry,
            _GradientRegistryCandidate,
            validate_view,
            partial(GradientRegistryEntry, token=_CONSTRUCTION_TOKEN),
        ),
        GradientRegistryAuthenticationError,
    )
    try:
        validate_finite_outputs(
            tuple(entry.tensor_view for entry in complete),
            "gradient registry",
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise GradientRegistryAuthenticationError(
            "gradient registry failed complete finite authentication"
        ) from error
    return tuple(complete)
