"""Optimizer-owned ports and immutable boundary value types."""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from types import MappingProxyType
from typing import Final, Literal, Protocol, cast, final, overload, runtime_checkable

import numpy as np

from ..configuration import (
    GraphParameterRole,
    ParameterKind,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from ..configuration.consumed_versions import current_consumed_versions
from ..data_type import (
    DataTypeError,
    FloatTensor,
    immutable_float_tensor,
    require_finite,
    require_tensor,
)
from ..errors import CanonicalReferenceError
from .artifact_ports import OptimizerBoundedByteSource

type OptimizerParameterKind = ParameterKind
type OptimizerParameterRole = GraphParameterRole
type OptimizerParameterPlan = ParameterShapePlan
type OptimizerResetTensorAxis = Literal[0, 1]
OPTIMIZER_RESET_CONFIGURATION_IDENTITY: Final = "kamerton:configuration:1.0"
OPTIMIZER_RESET_PROVIDER_IDENTITY: Final = "kamerton:reset-material-provider:1.0"
OPTIMIZER_RESET_ROUTE_IDENTITY: Final = "kamerton:prng:neuron-reset-weight-slices:1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


def optimizer_reset_prng_semantics_id() -> str:
    """Read the reset address/distribution law from the common semantic declaration."""
    try:
        return dict(current_consumed_versions().spec_versions)["neuron_reset_prng"]
    except KeyError as error:
        raise CanonicalReferenceError("reset PRNG semantic declaration is missing") from error


class OptimizerError(CanonicalReferenceError):
    """Refuse an invalid optimizer request, state, or arithmetic result."""


class OptimizerRegistryError(OptimizerError):
    """Refuse a provider value that violates the optimizer-owned registry port."""


class OptimizerResetMaterialError(OptimizerError):
    """Refuse unauthenticated or malformed reset material before state mutation."""


class OptimizerParameterMetadata(Protocol):
    """Describe the immutable metadata accepted by optimizer helper laws."""

    @property
    def name(self) -> str:
        """Return the authenticated parameter name."""
        ...

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the authenticated logical shape."""
        ...

    @property
    def kind(self) -> OptimizerParameterKind:
        """Return the optimizer-relevant parameter kind."""
        ...

    @property
    def graph_role(self) -> OptimizerParameterRole:
        """Return the optimizer-relevant parameter role."""
        ...

    @property
    def block_ordinal(self) -> int | None:
        """Return the owning block number when the role is block-local."""
        ...


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerParameterSpec:
    """Carry only parameter metadata the optimizer is permitted to consume."""

    name: str
    shape: tuple[int, ...]
    kind: OptimizerParameterKind
    graph_role: OptimizerParameterRole
    block_ordinal: int | None


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStorageSpec:
    """Carry only provider-owned storage identity admitted through the optimizer port."""

    name: str
    shape: tuple[int, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetSelection:
    """Bind one selected optimizer cohort to its optimizer-derived next generation."""

    block_number: int
    intermediate_index: int
    update_cohort_ordinal: int
    neuron_reset_generation: int


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetTensorMaterial:
    """Carry one bounded little-endian binary32 reset slice across the provider seam."""

    parameter_name: str
    axis: OptimizerResetTensorAxis
    fixed_index: int
    extent: int
    element_count: int
    little_endian_fp32_source: OptimizerBoundedByteSource
    payload_sha256: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetSliceMaterial:
    """Carry the complete three-tensor reset material for one authenticated selection."""

    selection: OptimizerResetSelection
    up_projection_row: OptimizerResetTensorMaterial
    gate_projection_row: OptimizerResetTensorMaterial
    down_projection_column: OptimizerResetTensorMaterial


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetMaterialRequest:
    """Bind reset sampling to configuration, lineage, seed, and PRNG authorities."""

    configuration_identity: str
    configuration_digest: str
    current_parameter_generation_id: str
    parameter_seed_identity: str
    initialization_lineage_identity_sha256: str
    selections: tuple[OptimizerResetSelection, ...]
    prng_semantics_id: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetMaterialResult:
    """Return an exact request echo plus operation-lifetime bounded reset sources."""

    request: OptimizerResetMaterialRequest
    provider_identity: str
    seed_identity: str
    route_identity: str
    initialization_lineage_identity_sha256: str
    slices: tuple[OptimizerResetSliceMaterial, ...]


@runtime_checkable
class OptimizerResetMaterialProviderPort(Protocol):
    """Materialize complete bounded reset sources without exposing provider types."""

    def materialize_reset_material(
        self, request: OptimizerResetMaterialRequest
    ) -> OptimizerResetMaterialResult:
        """Return all requested slices or raise before publishing a partial result."""
        ...


@runtime_checkable
class OptimizerParameterRegistryPort(Protocol):
    """Expose actual bounded storage metadata and its authenticated byte identity."""

    def specifications(
        self, registry: Mapping[str, FloatTensor]
    ) -> tuple[OptimizerStorageSpec, ...]:
        """Return ordered names and shapes from the supplied read-only storage."""
        ...

    def fingerprint(self, registry: Mapping[str, FloatTensor]) -> str:
        """Return the authenticated identity of the supplied read-only storage."""
        ...

    def generation_id(self, registry: Mapping[str, FloatTensor], fingerprint: str) -> str:
        """Authenticate the native generation against the independently measured fingerprint."""
        ...

    def bind_generation(
        self, registry: Mapping[str, FloatTensor], generation_id: str, fingerprint: str
    ) -> Mapping[str, FloatTensor]:
        """Publish an immutable registry carrying an authenticated generation/content pair."""
        ...


@runtime_checkable
class OptimizerGradientRegistryPort(Protocol):
    """Expose bounded gradient entries and their exact source generation."""

    @property
    def entries(self) -> Mapping[str, FloatTensor]:
        """Return ordered borrowed gradients for optimizer-owned authentication."""
        ...

    @property
    def source_parameter_generation_id(self) -> str:
        """Return the exact parameter generation from which the gradients derive."""
        ...


def _bounded_ordered_mapping_names(
    keys: Iterable[object], expected_count: int
) -> tuple[object, ...]:
    """Read at most one key beyond the authenticated inventory bound."""

    return tuple(islice(iter(keys), expected_count + 1))


def _require_sha256(value: object, role: str, error_type: type[OptimizerError]) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise error_type(f"{role} must be a 64-character lowercase SHA-256")
    return value


def _optimizer_parameter_specification(
    descriptor: ParameterShapeDescriptor,
) -> OptimizerParameterSpec:
    return OptimizerParameterSpec(
        name=descriptor.name.canonical_name,
        shape=descriptor.shape.dimensions,
        kind=descriptor.kind,
        graph_role=descriptor.graph_role,
        block_ordinal=descriptor.block_ordinal,
    )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _OptimizerParameterSpecifications(Sequence[OptimizerParameterSpec]):
    """Project configuration descriptors lazily without duplicating a large plan."""

    descriptors: Sequence[ParameterShapeDescriptor]

    def __len__(self) -> int:
        return len(self.descriptors)

    @overload
    def __getitem__(self, index: int) -> OptimizerParameterSpec: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[OptimizerParameterSpec]: ...

    def __getitem__(
        self, index: int | slice
    ) -> OptimizerParameterSpec | Sequence[OptimizerParameterSpec]:
        descriptor = self.descriptors[index]
        if type(index) is slice:
            return _OptimizerParameterSpecifications(
                descriptors=cast(Sequence[ParameterShapeDescriptor], descriptor)
            )
        return _optimizer_parameter_specification(cast(ParameterShapeDescriptor, descriptor))


def optimizer_parameter_specifications(
    parameter_plan: OptimizerParameterPlan,
) -> Sequence[OptimizerParameterSpec]:
    """Lazily project one exact configuration-owned plan into optimizer metadata."""

    if type(parameter_plan) is not ParameterShapePlan:
        raise OptimizerRegistryError("parameter_plan must be an exact ParameterShapePlan")
    return _OptimizerParameterSpecifications(descriptors=parameter_plan)


def _mapping_names_match_specifications(
    keys: Iterable[object], specifications: Sequence[OptimizerParameterSpec]
) -> bool:
    """Compare ordered keys in one bounded pass without materializing expected names."""

    observed_names = iter(keys)
    for specification in specifications:
        try:
            observed_name = next(observed_names)
        except StopIteration:
            return False
        if type(observed_name) is not str or observed_name != specification.name:
            return False
    try:
        next(observed_names)
    except StopIteration:
        return True
    return False


def _immutable_registry_snapshot(
    *,
    parameter_plan: OptimizerParameterPlan,
    registry: Mapping[str, FloatTensor],
    role: str,
    error_type: type[OptimizerError],
) -> Mapping[str, FloatTensor]:
    specifications = optimizer_parameter_specifications(parameter_plan)
    if not isinstance(registry, Mapping) or not _mapping_names_match_specifications(
        registry, specifications
    ):
        raise error_type(f"{role} names or order do not match the parameter plan")
    captured: dict[str, FloatTensor] = {}
    for specification in specifications:
        try:
            tensor = require_tensor(
                registry[specification.name],
                np.float32,
                specification.shape,
                f"{role} {specification.name}",
            )
            snapshot = immutable_float_tensor(tensor)
            require_finite(snapshot, f"{role} {specification.name}")
        except DataTypeError as error:
            raise error_type(str(error)) from error
        captured[specification.name] = snapshot
    return MappingProxyType(captured)


def authenticate_optimizer_parameter_registry(
    *,
    parameter_plan: OptimizerParameterPlan,
    registry: Mapping[str, FloatTensor],
    registry_port: OptimizerParameterRegistryPort,
) -> tuple[Mapping[str, FloatTensor], str, Sequence[OptimizerParameterSpec]]:
    """Authenticate actual immutable storage against plan before requesting its fingerprint."""

    specifications = optimizer_parameter_specifications(parameter_plan)
    snapshot = _immutable_registry_snapshot(
        parameter_plan=parameter_plan,
        registry=registry,
        role="parameter registry",
        error_type=OptimizerRegistryError,
    )
    if not isinstance(registry_port, OptimizerParameterRegistryPort):
        raise OptimizerRegistryError(
            "parameter_registry_port must implement OptimizerParameterRegistryPort"
        )
    observed_storage = registry_port.specifications(snapshot)
    if (
        type(observed_storage) is not tuple
        or len(observed_storage) != len(specifications)
        or any(type(value) is not OptimizerStorageSpec for value in observed_storage)
        or any(
            observed.name != expected.name or observed.shape != expected.shape
            for observed, expected in zip(observed_storage, specifications, strict=True)
        )
    ):
        raise OptimizerRegistryError(
            "provider storage metadata differs from configuration-owned descriptor truth"
        )
    fingerprint = _require_sha256(
        registry_port.fingerprint(snapshot),
        "parameter fingerprint",
        OptimizerRegistryError,
    )
    generation = _require_sha256(
        registry_port.generation_id(registry, fingerprint),
        "parameter generation",
        OptimizerRegistryError,
    )
    return (
        registry_port.bind_generation(snapshot, generation, fingerprint),
        generation,
        specifications,
    )


def authenticated_optimizer_gradients(
    *,
    parameter_plan: OptimizerParameterPlan,
    gradient_registry: OptimizerGradientRegistryPort,
    current_parameter_generation_id: str,
) -> Mapping[str, FloatTensor]:
    """Authenticate generation before copying and validating any gradient entry."""

    if not isinstance(gradient_registry, OptimizerGradientRegistryPort):
        raise OptimizerError("gradient_registry must implement OptimizerGradientRegistryPort")
    current_generation = _require_sha256(
        current_parameter_generation_id,
        "current parameter generation",
        OptimizerError,
    )
    source_generation = _require_sha256(
        gradient_registry.source_parameter_generation_id,
        "gradient source parameter generation",
        OptimizerError,
    )
    if source_generation != current_generation:
        raise OptimizerError("gradient source_parameter_generation_id does not match parameters")
    return _immutable_registry_snapshot(
        parameter_plan=parameter_plan,
        registry=gradient_registry.entries,
        role="gradient registry",
        error_type=OptimizerError,
    )


def publish_optimizer_parameter_registry(
    *,
    parameter_plan: OptimizerParameterPlan,
    registry: Mapping[str, FloatTensor],
    registry_port: OptimizerParameterRegistryPort,
    generation: str,
) -> Mapping[str, FloatTensor]:
    """Authenticate candidate bytes and verify the port adopts their transaction identity."""

    snapshot, _, _ = authenticate_optimizer_parameter_registry(
        parameter_plan=parameter_plan, registry=registry, registry_port=registry_port
    )
    fingerprint = registry_port.fingerprint(registry)
    published = registry_port.bind_generation(snapshot, generation, fingerprint)
    published_snapshot = _immutable_registry_snapshot(
        parameter_plan=parameter_plan,
        registry=published,
        role="published parameter registry",
        error_type=OptimizerRegistryError,
    )
    if registry_port.fingerprint(published_snapshot) != fingerprint:
        raise OptimizerRegistryError("parameter publication changed authenticated bytes")
    if registry_port.generation_id(published, fingerprint) != generation:
        raise OptimizerRegistryError("parameter publication did not adopt derived generation")
    return published
