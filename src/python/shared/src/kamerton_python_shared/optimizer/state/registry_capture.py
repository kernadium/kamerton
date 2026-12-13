"""Ordered optimizer registry metadata capture; native construction and validation stay local."""

import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import ClassVar, Protocol, cast

from kamerton_python_shared.data_type.storage import SourceSnapshotFailure, capture_source_snapshot

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_BATCH_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", flags=re.ASCII)


@dataclass(frozen=True, slots=True)
class ParameterBindingFields[Descriptor, View]:
    descriptor: Descriptor
    tensor_view: View
    _descriptor_type: ClassVar[type[object]]
    _view_type: ClassVar[type[object]]
    _source_error: ClassVar[type[Exception]]
    _view_message: ClassVar[str] = "parameter binding view is not admitted"
    _descriptor_message: ClassVar[str] = "parameter binding descriptor is not admitted"

    def __post_init__(self) -> None:
        if type(self.descriptor) is not self._descriptor_type:
            raise self._source_error(self._descriptor_message)
        if type(self.tensor_view) is not self._view_type:
            raise self._source_error(self._view_message)


@dataclass(frozen=True, slots=True)
class ParameterSnapshotFields[Binding]:
    parameter_generation_id: str
    bindings: tuple[Binding, ...]
    _binding_type: ClassVar[type[object]]
    _source_error: ClassVar[type[Exception]]

    def __post_init__(self) -> None:
        if type(self.parameter_generation_id) is not str:
            raise self._source_error("parameter generation identity must be text")
        if type(self.bindings) is not tuple or any(
            type(binding) is not self._binding_type for binding in self.bindings
        ):
            raise self._source_error("parameter bindings must be an immutable tuple")


@dataclass(frozen=True, slots=True)
class GradientSnapshotFields[Binding]:
    configuration_sha256: str
    batch_identity: str
    source_parameter_generation_id: str
    bindings: tuple[Binding, ...]
    _binding_type: ClassVar[type[object]]
    _source_error: ClassVar[type[Exception]]
    _identity_message: ClassVar[str]

    def __post_init__(self) -> None:
        if any(
            type(value) is not str
            for value in (
                self.configuration_sha256,
                self.batch_identity,
                self.source_parameter_generation_id,
            )
        ):
            raise self._source_error(self._identity_message)
        if type(self.bindings) is not tuple or any(
            type(binding) is not self._binding_type for binding in self.bindings
        ):
            raise self._source_error("gradient bindings must be an immutable tuple")


class _ParameterGeneration(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...


class ConfigurationOptimizerReader[Configuration, Optimizer](Protocol):
    def __call__(self, configuration: Configuration, /) -> Optimizer | None: ...


@dataclass(frozen=True, slots=True)
class OptimizerConfigurationReader[Configuration, Optimizer]:
    """Share the reauthentication transaction; native parsing and immutable-copy rules remain."""

    configuration_type: type[Configuration]
    serialize: Callable[[Configuration], bytes]
    reparse: Callable[[Configuration, bytes, str], Configuration]
    clone_optimizer: Callable[[Optimizer], Optimizer]
    error_type: type[Exception]
    invalid: SourceSnapshotFailure
    not_configured: Callable[[str], Exception]
    exact_message: str
    read_optimizer: ConfigurationOptimizerReader[Configuration, Optimizer]

    def require(self, configuration: Configuration) -> tuple[Configuration, Optimizer, str]:
        if type(configuration) is not self.configuration_type:
            raise self.invalid.refusal(self.exact_message)
        try:
            payload = self.serialize(configuration)
            digest = hashlib.sha256(payload).hexdigest()
            admitted = self.reparse(configuration, payload, digest)
            optimizer = self.read_optimizer(admitted)
            if optimizer is None:
                raise self.not_configured(
                    "optim.create_state requires a training optimizer configuration"
                )
            return admitted, self.clone_optimizer(optimizer), digest
        except self.error_type:
            raise
        except self.invalid.caught_errors as error:
            raise self.invalid.refusal(self.invalid.message) from error


def capture_exact_source_snapshot[Snapshot](
    read_source: Callable[[], Snapshot],
    snapshot_type: type[Snapshot],
    failure: SourceSnapshotFailure,
    foreign_message: str,
) -> Snapshot:
    """Native exact-class admission remains outside the original source-call catch boundary."""

    snapshot = capture_source_snapshot(read_source, failure)
    if type(snapshot) is not snapshot_type:
        raise failure.refusal(foreign_message)
    return snapshot


class GradientSnapshotSource[Registry, Plan, Snapshot]:
    """Project native registry metadata inside the engine's exact source-call boundary."""

    __slots__ = ("_registry",)
    _plan_type: ClassVar[type[object]]
    _source_error: ClassVar[type[Exception]]
    _snapshot_failure: ClassVar[SourceSnapshotFailure]
    _binding_readers: ClassVar[object]
    _snapshot_constructor: ClassVar[object]

    def __init__(self, registry: Registry) -> None:
        self._registry = registry

    def snapshot(self, parameter_plan: Plan) -> Snapshot:
        if type(parameter_plan) is not self._plan_type:
            raise self._source_error("parameter plan must be exact")
        readers = cast(
            GradientBindingReaders[_NamedGradientDescriptor, object, object], self._binding_readers
        )
        construct = cast(
            Callable[[str, str, str, tuple[object, ...]], Snapshot], self._snapshot_constructor
        )
        return capture_source_snapshot(
            lambda: project_gradient_snapshot(
                cast(_GradientScope[_TensorViewGradientEntry[object]], self._registry),
                cast(Iterable[_NamedGradientDescriptor], parameter_plan),
                readers,
                construct,
            ),
            self._snapshot_failure,
        )


class _ParameterSnapshotProjector[Registry, Plan, Snapshot](Protocol):
    def project(self, registry: Registry, plan: Plan) -> Snapshot: ...


class ParameterSnapshotSource[Registry, Plan, Snapshot]:
    """One parameter-source port transaction through engine-owned exact bindings."""

    __slots__ = ("_registry",)
    _plan_type: ClassVar[type[object]]
    _source_error: ClassVar[type[Exception]]
    _snapshot_failure: ClassVar[SourceSnapshotFailure]
    _snapshot_readers: ClassVar[object]

    def __init__(self, registry: Registry) -> None:
        self._registry = registry

    def snapshot(self, parameter_plan: Plan) -> Snapshot:
        if type(parameter_plan) is not self._plan_type:
            raise self._source_error("parameter plan must be exact")
        readers = cast(
            _ParameterSnapshotProjector[Registry, Plan, Snapshot], self._snapshot_readers
        )
        try:
            return readers.project(self._registry, parameter_plan)
        except self._source_error:
            raise
        except self._snapshot_failure.caught_errors as error:
            raise self._snapshot_failure.refusal(self._snapshot_failure.message) from error


class _StorageIdentity(Protocol):
    @property
    def storage_identity(self) -> object: ...


class _StoredView(Protocol):
    @property
    def descriptor(self) -> _StorageIdentity: ...


class _ParameterBinding(Protocol):
    @property
    def descriptor(self) -> object: ...

    @property
    def tensor_view(self) -> _StoredView: ...


class _ParameterSnapshot(_ParameterGeneration, Protocol):
    @property
    def bindings(self) -> tuple[_ParameterBinding, ...]: ...


def parameter_snapshots_match(expected: _ParameterSnapshot, observed: _ParameterSnapshot) -> bool:
    """Compare original retained signatures; native callers separately require exact owners."""

    expected_bindings = tuple(
        (binding.descriptor, binding.tensor_view.descriptor.storage_identity)
        for binding in expected.bindings
    )
    observed_bindings = tuple(
        (binding.descriptor, binding.tensor_view.descriptor.storage_identity)
        for binding in observed.bindings
    )
    return (
        observed.parameter_generation_id == expected.parameter_generation_id
        and observed_bindings == expected_bindings
    )


def capture_parameter_generation[Registry: _ParameterGeneration, Plan, View](
    registry: Registry,
    plan: Plan,
    authenticate: Callable[[Registry, Plan], tuple[View, ...]],
    refusal: Callable[[str], Exception],
) -> tuple[str, tuple[View, ...]]:
    """Capture both generation reads around the caller's actual native authentication."""

    initial_generation = registry.parameter_generation_id
    views = authenticate(registry, plan)
    final_generation = registry.parameter_generation_id
    if final_generation != initial_generation:
        raise refusal("parameter generation changed during optimizer authentication")
    return initial_generation, views


@dataclass(frozen=True, slots=True)
class GradientBindingReaders[Descriptor: _NamedGradientDescriptor, View, Binding]:
    authenticate_view: Callable[[View], None]
    construct_binding: Callable[[Descriptor, View], Binding]
    refusal: Callable[[str], Exception]


class _NamedGradientDescriptor(Protocol):
    @property
    def name(self) -> object: ...


class _TensorViewGradientEntry[View](_NamedGradientDescriptor, Protocol):
    @property
    def tensor_view(self) -> View: ...


def capture_gradient_bindings[Descriptor: _NamedGradientDescriptor, View, Binding](
    entries: tuple[_TensorViewGradientEntry[View], ...],
    descriptors: tuple[Descriptor, ...],
    readers: GradientBindingReaders[Descriptor, View, Binding],
) -> tuple[Binding, ...]:
    """Preserve exact count/name/validate/construct order; never produce or convert gradients."""

    if len(entries) != len(descriptors):
        raise readers.refusal("gradient entry count differs from parameter plan")
    bindings: list[Binding] = []
    for descriptor, entry in zip(descriptors, entries, strict=True):
        if entry.name != descriptor.name:
            raise readers.refusal("gradient entry names differ from parameter plan")
        readers.authenticate_view(entry.tensor_view)
        bindings.append(readers.construct_binding(descriptor, entry.tensor_view))
    return tuple(bindings)


class _GradientLineage(Protocol):
    @property
    def configuration_sha256(self) -> str: ...

    @property
    def batch_identity(self) -> str: ...

    @property
    def source_parameter_generation_id(self) -> str: ...


class _GradientScope[Entry](_GradientLineage, Protocol):
    @property
    def entries(self) -> tuple[Entry, ...]: ...


def require_gradient_scope(
    gradients: _GradientLineage,
    configuration_digest: Callable[[], str],
    parameter_generation: Callable[[], str],
    refusal: Callable[[], Exception],
) -> None:
    """Validate retained scope syntax and lineage with the original lazy field-read order."""

    if (
        _LOWER_SHA256.fullmatch(gradients.configuration_sha256) is None
        or _BATCH_IDENTITY.fullmatch(gradients.batch_identity) is None
        or _LOWER_SHA256.fullmatch(gradients.source_parameter_generation_id) is None
        or gradients.configuration_sha256 != configuration_digest()
        or gradients.source_parameter_generation_id != parameter_generation()
    ):
        raise refusal()


def project_gradient_snapshot[Descriptor: _NamedGradientDescriptor, View, Binding, Snapshot](
    registry: _GradientScope[_TensorViewGradientEntry[View]],
    plan: Iterable[Descriptor],
    readers: GradientBindingReaders[Descriptor, View, Binding],
    construct_snapshot: Callable[[str, str, str, tuple[Binding, ...]], Snapshot],
) -> Snapshot:
    """Project the captured native scope inside its engine-owned exception boundary."""

    entries = registry.entries
    descriptors = tuple(plan)
    bindings = capture_gradient_bindings(entries, descriptors, readers)
    return construct_snapshot(
        registry.configuration_sha256,
        registry.batch_identity,
        registry.source_parameter_generation_id,
        bindings,
    )


@dataclass(frozen=True, slots=True)
class ParameterSnapshotReaders[
    Registry: _ParameterGeneration,
    Descriptor,
    Plan,
    View,
    Binding,
    Snapshot,
]:
    authenticate: Callable[[Registry, Plan], tuple[View, ...]]
    read_descriptors: Callable[[Plan], Iterable[Descriptor]]
    construct_binding: Callable[[Descriptor, View], Binding]
    construct_snapshot: Callable[[str, tuple[Binding, ...]], Snapshot]
    refusal: Callable[[str], Exception]

    def project(self, registry: Registry, plan: Plan) -> Snapshot:
        """Keep generation/view/binding order, without constructing an engine authority itself."""

        generation, views = capture_parameter_generation(
            registry, plan, self.authenticate, self.refusal
        )
        bindings = tuple(
            self.construct_binding(descriptor, view)
            for descriptor, view in zip(self.read_descriptors(plan), views, strict=True)
        )
        return self.construct_snapshot(generation, bindings)


def parameter_snapshot_owners_match(
    expected: _ParameterSnapshot, observed: _ParameterSnapshot
) -> bool:
    """Mutable native storage retains exact view owners, not just equal captured metadata."""

    return parameter_snapshots_match(expected, observed) and all(
        actual.tensor_view is prior.tensor_view
        for actual, prior in zip(observed.bindings, expected.bindings, strict=True)
    )


@dataclass(frozen=True, slots=True)
class RetainedParameterSourceCheck:
    matches: Callable[[_ParameterSnapshot, _ParameterSnapshot], bool]
    refusal: Callable[[str], Exception]


def require_retained_parameter_source(
    expected: _ParameterSnapshot,
    read_observed: Callable[[], _ParameterSnapshot],
    check: RetainedParameterSourceCheck,
) -> None:
    """Re-read the native source and preserve each engine's retained-owner requirement."""

    observed = read_observed()
    if not check.matches(expected, observed):
        raise check.refusal("optimizer parameter source changed during reset")


def gradient_registry_snapshot_failure(
    authentication_error: type[Exception], source_error: Callable[[str], Exception]
) -> SourceSnapshotFailure:
    """Bind native registry errors to the original shared adapter snapshot catch set."""

    return SourceSnapshotFailure(
        (AttributeError, authentication_error, MemoryError, RuntimeError, TypeError, ValueError),
        source_error,
        "engine gradient registry authentication failed",
    )
