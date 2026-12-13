"""Complete canonical GRAPH-001 JAX gradient registry publication."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import ClassVar, final

from kamerton_canonical.configuration import ParameterName
from kamerton_python_shared.parameters.registry_storage import (
    GradientPublication,
    GradientRegistryEntries,
    GradientRegistryValue,
    gradient_parameter_views,
    publish_gradient_entries,
    source_parameter_entries,
)

from kamerton_jax.data_type import TensorView

from .._owned_tensor import (
    BatchOutputFiniteStatus,
    OutputAuthentication,
    storage_identities,
    validate_fresh_fp32_output,
)
from .parameter_registry import ParameterRegistry, ParameterRegistryEntry

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_BATCH_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", flags=re.ASCII)
_CONSTRUCTION_TOKEN = object()


class GradientRegistryAuthenticationError(ValueError):
    """A partial, malformed, aliased, or nonfinite gradient set was refused."""


@dataclass(frozen=True, slots=True)
class _GradientRegistryCandidate:
    """One named private graph gradient awaiting complete registry validation."""

    canonical_name: str
    tensor_view: TensorView


@dataclass(frozen=True, slots=True)
class _GradientPublicationScope:
    """Bind borrowed storage to the exact configuration and batch transaction."""

    borrowed_views: tuple[TensorView, ...]
    configuration_sha256: str
    batch_identity: str
    batch_finite_status: BatchOutputFiniteStatus | None = None

    def __post_init__(self) -> None:
        if (
            type(self.borrowed_views) is not tuple
            or any(type(view) is not TensorView for view in self.borrowed_views)
            or type(self.configuration_sha256) is not str
            or _LOWER_SHA256.fullmatch(self.configuration_sha256) is None
            or type(self.batch_identity) is not str
            or _BATCH_IDENTITY.fullmatch(self.batch_identity) is None
            or (
                self.batch_finite_status is not None
                and type(self.batch_finite_status) is not BatchOutputFiniteStatus
            )
        ):
            raise GradientRegistryAuthenticationError(
                "gradient publication scope is not authenticated"
            )


@final
class GradientRegistryEntry(GradientRegistryValue[ParameterName, TensorView]):
    """One canonical parameter name paired with its fresh owned gradient."""

    __slots__ = ("_name", "_tensor_view")
    _immutability_message: ClassVar[str] = "GradientRegistryEntry is immutable"

    _accept_construction_token = staticmethod(lambda token: token is _CONSTRUCTION_TOKEN)
    _construction_message = "gradient entries are created only by engine.backward"


@final
class GradientRegistry(GradientRegistryEntries[GradientRegistryEntry, ParameterName]):
    """A complete ordered gradient set bound to its source parameter generation."""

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
    _construction_message = "gradient registries are created only by engine.backward"
    _scope_before_indices = True

    @classmethod
    def _create(
        cls,
        source_parameters: ParameterRegistry,
        candidates: tuple[_GradientRegistryCandidate, ...],
        scope: _GradientPublicationScope,
    ) -> GradientRegistry:
        if type(scope) is not _GradientPublicationScope:
            raise GradientRegistryAuthenticationError("gradient publication scope is foreign")
        entries = _build_entries(source_parameters, candidates, scope)
        return cls(
            entries,
            scope.configuration_sha256,
            scope.batch_identity,
            source_parameters.parameter_generation_id,
            _CONSTRUCTION_TOKEN,
        )

    _parse_name = staticmethod(ParameterName)


def _build_entries(
    source_parameters: ParameterRegistry,
    candidates: tuple[_GradientRegistryCandidate, ...],
    scope: _GradientPublicationScope,
) -> tuple[GradientRegistryEntry, ...]:
    expected_entries = source_parameter_entries(
        source_parameters, ParameterRegistry, GradientRegistryAuthenticationError
    )
    parameter_views = gradient_parameter_views(
        expected_entries, candidates, GradientRegistryAuthenticationError
    )
    authentication = OutputAuthentication(
        parameter_views[0],
        storage_identities((*scope.borrowed_views, *parameter_views)),
        scope.batch_finite_status,
    )

    def validate_view(view: TensorView, dimensions: tuple[int, ...], role: str) -> None:
        validate_fresh_fp32_output(view, dimensions, authentication, role)

    return publish_gradient_entries(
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
