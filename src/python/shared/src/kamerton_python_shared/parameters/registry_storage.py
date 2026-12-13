"""Common immutable registry fields and operations, with native type/token/parser bindings."""

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar, Never, Protocol, cast, overload

from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.data_type.storage import ConstructionTokenPredicate

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


class _NamedRegistryEntry(Protocol):
    @property
    def name(self) -> _RegistryName: ...


class _RegistryName(Protocol):
    @property
    def canonical_name(self) -> str: ...


class _RegistryNameParser(Protocol):
    def __call__(self, name: str, /) -> _RegistryName: ...


def registry_lookup_name(
    key: str | _RegistryName, parse_name: Callable[[str], _RegistryName]
) -> str:
    """Retain the original string/name distinction using the native caller's own parser."""

    return parse_name(key).canonical_name if isinstance(key, str) else key.canonical_name


class _SourceParameterRegistry[Entry](Protocol):
    @property
    def entries(self) -> tuple[Entry, ...]: ...

    @property
    def parameter_generation_id(self) -> str: ...


def source_parameter_entries[Entry](
    registry: _SourceParameterRegistry[Entry],
    registry_type: type[_SourceParameterRegistry[Entry]],
    refusal: Callable[[str], Exception],
) -> tuple[Entry, ...]:
    """Read the exact native registry's retained fields with the original closed refusals."""

    if type(registry) is not registry_type:
        raise refusal("source parameters are not an exact registry")
    try:
        entries = registry.entries
        generation = registry.parameter_generation_id
    except AttributeError as error:
        raise refusal("source parameter registry is incomplete") from error
    if (
        type(entries) is not tuple
        or not entries
        or type(generation) is not str
        or _LOWER_SHA256.fullmatch(generation) is None
    ):
        raise refusal("source parameter registry identity is invalid")
    return entries


class _ParameterEntry[Name: _RegistryName, View](Protocol):
    @property
    def name(self) -> Name: ...

    @property
    def descriptor(self) -> ParameterDescriptor: ...

    @property
    def tensor_view(self) -> View: ...


class _GradientCandidate[View](Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def tensor_view(self) -> View: ...


def gradient_parameter_views[Name: _RegistryName, View](
    expected_entries: tuple[_ParameterEntry[Name, View], ...],
    candidates: tuple[_GradientCandidate[View], ...],
    refusal: Callable[[str], Exception],
) -> tuple[View, ...]:
    """Check candidate arity before native device/fresh-storage authentication."""

    if type(candidates) is not tuple or len(candidates) != len(expected_entries):
        raise refusal("gradient count differs from the source parameter registry")
    return tuple(entry.tensor_view for entry in expected_entries)


@dataclass(frozen=True, slots=True)
class GradientPublication[Name: _RegistryName, View, Entry]:
    """Native validation and sealing callbacks; this value carries no device or token."""

    parameter_entry_type: type[_ParameterEntry[Name, View]]
    candidate_type: type[_GradientCandidate[View]]
    validate_view: Callable[[View, tuple[int, ...], str], None]
    create_entry: Callable[[Name, View], Entry]


def publish_gradient_entries[Name: _RegistryName, View, Entry](
    expected_entries: tuple[_ParameterEntry[Name, View], ...],
    candidates: tuple[_GradientCandidate[View], ...],
    publication: GradientPublication[Name, View, Entry],
    refusal: Callable[[str], Exception],
) -> tuple[Entry, ...]:
    """Join ordered metadata; native callbacks authenticate storage and construct entries."""

    complete: list[Entry] = []
    for expected, candidate in zip(expected_entries, candidates, strict=True):
        if (
            type(expected) is not publication.parameter_entry_type
            or type(candidate) is not publication.candidate_type
            or candidate.canonical_name != expected.name.canonical_name
        ):
            raise refusal("gradient name or order differs from the parameter registry")
        try:
            publication.validate_view(
                candidate.tensor_view,
                expected.descriptor.shape.dimensions,
                f"gradient {candidate.canonical_name}",
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as error:
            raise refusal(
                f"gradient {candidate.canonical_name} failed publication authentication"
            ) from error
        complete.append(publication.create_entry(expected.name, candidate.tensor_view))
    return tuple(complete)


def registry_entry_indices(entries: Iterable[_NamedRegistryEntry]) -> MappingProxyType[str, int]:
    """Build the original immutable name/index map; native callers validate the entry set."""

    return MappingProxyType(
        {entry.name.canonical_name: index for index, entry in enumerate(entries)}
    )


def build_parameter_entries[Descriptor, View, Entry](
    plan: Iterable[Descriptor],
    views: tuple[View, ...],
    construct: Callable[[Descriptor, View], Entry],
) -> tuple[Entry, ...]:
    """Build ordered entries through the native validator's own private-token constructor."""

    return tuple(construct(descriptor, view) for descriptor, view in zip(plan, views, strict=True))


@dataclass(frozen=True, slots=True)
class ParameterRegistryAdmission[Registry, Plan, View]:
    """Native registry/plan callbacks with one common graph error translation."""

    authenticate: Callable[[Registry, Plan], tuple[View, ...]]
    authentication_error: type[Exception]
    refusal: Callable[[str], Exception]
    message: str

    def require(self, registry: Registry, read_plan: Callable[[], Plan]) -> tuple[View, ...]:
        try:
            return self.authenticate(registry, read_plan())
        except (self.authentication_error, TypeError, ValueError) as error:
            raise self.refusal(self.message) from error


def parameter_physical_plan[Descriptor: ParameterDescriptor](
    plan: Iterable[Descriptor], refusal: Callable[[str], Exception]
) -> tuple[tuple[int, Descriptor], ...]:
    """Order admitted ASCII graph names for the physical TensorPack inventory."""

    try:
        return tuple(
            sorted(
                enumerate(plan), key=lambda indexed: indexed[1].name.canonical_name.encode("utf-8")
            )
        )
    except MemoryError as error:
        raise refusal("engine-state physical inventory allocation failed") from error


class ImmutableRegistryValue:
    """Reject field writes using the exact native class's existing refusal text."""

    __slots__ = ()
    _immutability_message: ClassVar[str]

    def __setattr__(self, name: str, value: object) -> Never:
        raise AttributeError(self._immutability_message)


class ParameterRegistryValue[Descriptor: ParameterDescriptor, View, Name = _RegistryName](
    ImmutableRegistryValue
):
    """Retain descriptor/view fields only after the bound native token predicate succeeds."""

    __slots__ = ()
    _descriptor: Descriptor
    _tensor_view: View
    _accept_construction_token: ClassVar[ConstructionTokenPredicate]
    _construction_message: ClassVar[str]

    def __init__(
        self, descriptor: Descriptor, tensor_view: View, construction_token: object
    ) -> None:
        if not type(self)._accept_construction_token(construction_token):
            raise TypeError(self._construction_message)
        object.__setattr__(self, "_descriptor", descriptor)
        object.__setattr__(self, "_tensor_view", tensor_view)

    @property
    def descriptor(self) -> Descriptor:
        return self._descriptor

    @property
    def name(self) -> Name:
        """Return the descriptor's retained native name without parsing or substitution."""

        return cast(Name, self._descriptor.name)

    @property
    def tensor_view(self) -> View:
        return self._tensor_view


class GradientRegistryValue[Name: _RegistryName, View](ImmutableRegistryValue):
    """Read the name/view of an already-native-sealed gradient entry."""

    __slots__ = ()
    _name: Name
    _tensor_view: View
    _accept_construction_token: ClassVar[ConstructionTokenPredicate]
    _construction_message: ClassVar[str]

    def __init__(self, name: Name, tensor_view: View, token: object) -> None:
        if not type(self)._accept_construction_token(token):
            raise TypeError(self._construction_message)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_tensor_view", tensor_view)

    @property
    def name(self) -> Name:
        return self._name

    @property
    def tensor_view(self) -> View:
        return self._tensor_view


class ImmutableRegistryEntries[Entry, Name](ImmutableRegistryValue, Sequence[Entry]):
    """Share iteration and typed result arity without admission or storage policy."""

    __slots__ = ()
    _entries: tuple[Entry, ...]
    _entry_indices: Mapping[str, int]
    _parse_name: ClassVar[_RegistryNameParser]

    @property
    def entries(self) -> tuple[Entry, ...]:
        return self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[Entry]:
        return iter(self._entries)

    @overload
    def __getitem__(self, key: int) -> Entry: ...

    @overload
    def __getitem__(self, key: slice) -> tuple[Entry, ...]: ...

    @overload
    def __getitem__(self, key: str | Name) -> Entry: ...

    def __getitem__(self, key: int | slice | str | Name) -> Entry | tuple[Entry, ...]:
        return self._registry_item(key)

    def _registry_item(self, key: int | slice | str | Name) -> Entry | tuple[Entry, ...]:
        if isinstance(key, (int, slice)):
            return self._entries[key]
        canonical_name = self._registry_name(key)
        try:
            return self._entries[self._entry_indices[canonical_name]]
        except KeyError as error:
            raise KeyError(canonical_name) from error

    def _registry_name(self, key: str | Name) -> str:
        return registry_lookup_name(cast(str | _RegistryName, key), type(self)._parse_name)


class ParameterRegistryEntries[Entry, Name](ImmutableRegistryEntries[Entry, Name]):
    """Read a native parameter transaction generation without admitting it."""

    __slots__ = ()
    _parameter_generation_id: str
    _accept_construction_token: ClassVar[ConstructionTokenPredicate]
    _construction_message: ClassVar[str]

    def _retain_parameter_fields(
        self,
        entries: tuple[Entry, ...],
        generation: str,
        construction_token: object,
    ) -> None:
        """Retain the common fields after the same native token check, in original order."""

        if not type(self)._accept_construction_token(construction_token):
            raise TypeError(self._construction_message)
        object.__setattr__(self, "_entries", entries)
        object.__setattr__(
            self,
            "_entry_indices",
            registry_entry_indices(cast(Iterable[_NamedRegistryEntry], entries)),
        )
        object.__setattr__(self, "_parameter_generation_id", generation)

    @property
    def parameter_generation_id(self) -> str:
        return self._parameter_generation_id


class GradientRegistryEntries[Entry, Name](ImmutableRegistryEntries[Entry, Name]):
    """Read a native gradient's authenticated publication scope without obtaining authority."""

    __slots__ = ()
    _configuration_sha256: str
    _batch_identity: str
    _source_parameter_generation_id: str
    _accept_construction_token: ClassVar[ConstructionTokenPredicate]
    _construction_message: ClassVar[str]
    _scope_before_indices: ClassVar[bool]

    def __init__(
        self,
        entries: tuple[Entry, ...],
        configuration_sha256: str,
        batch_identity: str,
        source_parameter_generation_id: str,
        token: object,
    ) -> None:
        """Preserve the bound native token and each engine's original assignment order."""

        if not type(self)._accept_construction_token(token):
            raise TypeError(self._construction_message)
        object.__setattr__(self, "_entries", entries)
        if self._scope_before_indices:
            object.__setattr__(self, "_configuration_sha256", configuration_sha256)
            object.__setattr__(self, "_batch_identity", batch_identity)
        object.__setattr__(
            self,
            "_entry_indices",
            registry_entry_indices(cast(Iterable[_NamedRegistryEntry], entries)),
        )
        object.__setattr__(self, "_source_parameter_generation_id", source_parameter_generation_id)
        if not self._scope_before_indices:
            object.__setattr__(self, "_configuration_sha256", configuration_sha256)
            object.__setattr__(self, "_batch_identity", batch_identity)

    @property
    def configuration_sha256(self) -> str:
        return self._configuration_sha256

    @property
    def batch_identity(self) -> str:
        return self._batch_identity

    @property
    def source_parameter_generation_id(self) -> str:
        return self._source_parameter_generation_id


def require_exact_registry_plan(
    registry: object,
    plan: object,
    exact_types: tuple[type[object], type[object]],
    refusal: Callable[[str], Exception],
) -> None:
    """Preserve exact local registry/plan admission before reading either retained object."""

    registry_type, plan_type = exact_types
    if type(registry) is not registry_type or type(plan) is not plan_type:
        raise refusal("graph execution requires an exact registry and parameter plan")
