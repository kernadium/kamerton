"""Ordered GRAPH-001 parameter registry and byte identity."""

import hashlib
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, final

import numpy as np

from ..configuration import GraphParameterRole, ModelConfiguration, plan_parameter_shapes
from ..configuration import ParameterKind as _ParameterKind
from ..data_type import (
    FloatTensor,
    ParameterMap,
    immutable_float_tensor,
    require_finite,
    require_tensor,
)
from ..errors import CanonicalReferenceError

type ParameterRole = GraphParameterRole
type ParameterKind = _ParameterKind

_SHA256_TEXT: Final = re.compile(r"^[0-9a-f]{64}$")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterRegistry(Mapping[str, FloatTensor]):
    """Retain native lineage separately from independently authenticated parameter bytes.

    Construction is an adoption boundary: the caller supplies an authenticated pair, not a
    generation inferred from a checkpoint's parameter payload. Plain mappings retain only the
    explicit initial-publication convention; later transactions return this immutable registry.
    """

    entries: Mapping[str, FloatTensor]
    parameter_generation_id: str
    parameter_fingerprint_sha256: str

    def __post_init__(self) -> None:
        for value in (self.parameter_generation_id, self.parameter_fingerprint_sha256):
            if type(value) is not str or _SHA256_TEXT.fullmatch(value) is None:
                raise CanonicalReferenceError("parameter identity must be lowercase SHA-256")
        if not isinstance(self.entries, Mapping):
            raise CanonicalReferenceError("parameter registry entries must be a mapping")
        captured: ParameterMap = {}
        for name, tensor in self.entries.items():
            if type(name) is not str or not isinstance(tensor, np.ndarray):
                raise CanonicalReferenceError("parameter registry requires named NumPy tensors")
            require_tensor(tensor, np.float32, tensor.shape, name)
            require_finite(tensor, name)
            captured[name] = immutable_float_tensor(tensor)
        if parameter_fingerprint(captured) != self.parameter_fingerprint_sha256:
            raise CanonicalReferenceError(
                "parameter fingerprint does not match authenticated bytes"
            )
        object.__setattr__(self, "entries", MappingProxyType(captured))

    def __getitem__(self, name: str) -> FloatTensor:
        return self.entries[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def _from_authenticated_snapshot(
        cls, entries: Mapping[str, FloatTensor], generation: str, fingerprint: str
    ) -> ParameterRegistry:
        """Publish optimizer-owned immutable storage after its complete port authentication.

        This internal handoff consumes an already copied/verified snapshot. Checkpoint adoption
        must use the ordinary constructor with its independently supplied expected fingerprint.
        """

        for value in (generation, fingerprint):
            if type(value) is not str or _SHA256_TEXT.fullmatch(value) is None:
                raise CanonicalReferenceError("parameter identity must be lowercase SHA-256")
        if type(entries) is ParameterRegistry:
            entries = entries.entries
        if type(entries) is not MappingProxyType:
            raise CanonicalReferenceError("authenticated snapshot must use an immutable mapping")
        for tensor in entries.values():
            backing: object = tensor
            while isinstance(backing, np.ndarray):
                backing = backing.base
            if tensor.flags.writeable or type(backing) is not bytes:
                raise CanonicalReferenceError(
                    "authenticated snapshot must use immutable tensor bytes"
                )
        result = object.__new__(cls)
        object.__setattr__(result, "entries", entries)
        object.__setattr__(result, "parameter_generation_id", generation)
        object.__setattr__(result, "parameter_fingerprint_sha256", fingerprint)
        return result


def parameter_generation_id(
    parameters: Mapping[str, FloatTensor], *, authenticated_fingerprint: str | None = None
) -> str:
    """Authenticate native lineage, or apply only the raw initial-mapping convention."""

    actual = (
        parameter_fingerprint(parameters)
        if authenticated_fingerprint is None
        else authenticated_fingerprint
    )
    if type(parameters) is ParameterRegistry:
        if actual != parameters.parameter_fingerprint_sha256:
            raise CanonicalReferenceError(
                "parameter fingerprint does not match authenticated bytes"
            )
        return parameters.parameter_generation_id
    return actual


def block_prefix(block_number: int) -> str:
    """Return the eight-digit GRAPH-001 prefix for a validated block number."""

    return f"blocks.{block_number:08d}"


@final
@dataclass(frozen=True, slots=True)
class ParameterSpec:
    """Record one GRAPH-001 parameter's name, shape, kind, role, and optional block number."""

    name: str
    shape: tuple[int, ...]
    kind: ParameterKind
    role: ParameterRole
    block_number: int | None

    @property
    def graph_role(self) -> ParameterRole:
        """Return the graph-owned role under its architecture-facing name."""

        return self.role

    @property
    def block_ordinal(self) -> int | None:
        """Return the graph-owned block ordinal under its architecture-facing name."""

        return self.block_number


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GradientRegistry:
    """Bind immutable ordered gradients to the exact parameter generation they derive from."""

    entries: Mapping[str, FloatTensor]
    source_parameter_generation_id: str

    def __post_init__(self) -> None:
        if (
            type(self.source_parameter_generation_id) is not str
            or _SHA256_TEXT.fullmatch(self.source_parameter_generation_id) is None
        ):
            raise CanonicalReferenceError(
                "source_parameter_generation_id must be lowercase SHA-256"
            )
        if not isinstance(self.entries, Mapping):
            raise CanonicalReferenceError("gradient registry entries must be a mapping")
        captured: dict[str, FloatTensor] = {}
        for name, tensor in self.entries.items():
            if type(name) is not str:
                raise CanonicalReferenceError("gradient registry names must be strings")
            captured[name] = immutable_float_tensor(tensor)
        object.__setattr__(self, "entries", MappingProxyType(captured))


def parameter_specs(configuration: ModelConfiguration) -> tuple[ParameterSpec, ...]:
    """Project configuration-owned descriptor truth into the reviewed registry record."""

    return tuple(
        ParameterSpec(
            descriptor.name.canonical_name,
            descriptor.shape.dimensions,
            descriptor.kind,
            descriptor.graph_role,
            descriptor.block_ordinal,
        )
        for descriptor in plan_parameter_shapes(configuration)
    )


def validate_parameters(
    configuration: ModelConfiguration, parameters: Mapping[str, FloatTensor]
) -> Mapping[str, FloatTensor]:
    """Return a GRAPH-001 registry or refuse name, order, shape, dtype, or finiteness mismatch."""

    specs = parameter_specs(configuration)
    expected_names = tuple(spec.name for spec in specs)
    if tuple(parameters) != expected_names:
        raise CanonicalReferenceError(
            "parameter names or order do not match the canonical registry"
        )
    validated: ParameterMap = {}
    for spec in specs:
        tensor = require_tensor(parameters[spec.name], np.float32, spec.shape, spec.name)
        require_finite(tensor, spec.name)
        validated[spec.name] = tensor
    if type(parameters) is ParameterRegistry:
        parameter_generation_id(parameters)
        return parameters
    return validated


def parameter_fingerprint(parameters: Mapping[str, FloatTensor]) -> str:
    """Return the byte identity of one validated canonical parameter registry."""

    digest = hashlib.sha256()
    for name, tensor in parameters.items():
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(",".join(str(dimension) for dimension in tensor.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()
