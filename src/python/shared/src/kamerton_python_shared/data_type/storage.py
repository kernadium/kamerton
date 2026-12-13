"""Native storage signatures and original binary32 scalar admission; data_type family ownership."""

import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, StrEnum
from threading import Lock
from typing import Literal, Never, Protocol, assert_never


class ConstructionTokenPredicate(Protocol):
    """A static native token binding, not an instance-method descriptor."""

    def __call__(self, token: object, /) -> bool: ...


@dataclass(frozen=True, slots=True)
class SourceSnapshotFailure:
    """The native source-reader catch set and typed refusal, never an expanded fallback."""

    caught_errors: tuple[type[Exception], ...]
    refusal: Callable[[str], Exception]
    message: str


def capture_source_snapshot[Snapshot](
    read_source: Callable[[], Snapshot], failure: SourceSnapshotFailure
) -> Snapshot:
    """Perform the original port lookup/call inside its native-selected exception scope."""

    try:
        return read_source()
    except failure.caught_errors as error:
        raise failure.refusal(failure.message) from error


def canonical_row_major_strides(
    dimensions: tuple[int, ...], multiply: Callable[[int, int], int]
) -> tuple[int, ...]:
    """Derive the same physical stride order; native code owns its overflow refusal."""

    strides = [0] * len(dimensions)
    next_stride = 1
    for axis in range(len(dimensions) - 1, -1, -1):
        strides[axis] = next_stride
        next_stride = multiply(next_stride, dimensions[axis])
    return tuple(strides)


class _ViewTransform(Protocol):
    @property
    def is_identity(self) -> bool: ...

    @property
    def has_nonidentity_permutation(self) -> bool: ...


class TensorViewClass(StrEnum):
    """The four ordered LAYOUT-001 view classes, shared by every Python engine."""

    CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR = "contiguous_zero_offset_row_major"
    TRANSPOSED_OR_PERMUTED_ZERO_OFFSET = "transposed_or_permuted_zero_offset"
    OFFSET_CONTIGUOUS = "offset_contiguous"
    STRIDED_NONCONTIGUOUS = "strided_noncontiguous"


def tensor_view_class_value(
    rank: int,
    canonical: bool,
    storage_offset: int,
    axis_order: tuple[int, ...],
    transform: _ViewTransform,
) -> Literal[
    "contiguous_zero_offset_row_major",
    "transposed_or_permuted_zero_offset",
    "offset_contiguous",
    "strided_noncontiguous",
]:
    """Classify LAYOUT-001 metadata only; positive stepping is not a permutation."""

    identity_axes = axis_order == tuple(range(rank))
    if storage_offset == 0 and canonical and identity_axes and transform.is_identity:
        return "contiguous_zero_offset_row_major"
    if storage_offset == 0 and (not identity_axes or transform.has_nonidentity_permutation):
        return "transposed_or_permuted_zero_offset"
    if storage_offset != 0 and canonical and transform.is_identity:
        return "offset_contiguous"
    return "strided_noncontiguous"


class CacheCustodyOperation(Enum):
    VALIDATE = "validate"
    CLAIM = "claim"


class _CacheConsumptionState(Protocol):
    _consumed: bool
    _lock: Lock


def access_single_use_cache(
    state: _CacheConsumptionState,
    matches: Callable[[], bool],
    refusal: Callable[[], Never],
    operation: CacheCustodyOperation,
) -> None:
    """Serialize the common one-shot transition; native code authenticates all cache bindings."""

    with state._lock:
        if state._consumed or not matches():
            refusal()
        match operation:
            case CacheCustodyOperation.CLAIM:
                state._consumed = True
            case CacheCustodyOperation.VALIDATE:
                pass
            case _ as unknown:
                assert_never(unknown)


class TensorViewMetadataError[Code](ValueError):
    """Store an engine-owned code and message; native subclasses retain exception identity."""

    def __init__(self, code: Code, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class TensorViewAdmission[View]:
    """Exact native view and callback admission with the unchanged conversion refusal."""

    view_type: type[View]
    authenticate: Callable[[View], None]
    view_error: type[Exception]
    refusal: Callable[[str], Exception]

    def require_conversion_source(self, source: View) -> None:
        if type(source) is not self.view_type:
            raise TypeError("source must be an exact admitted TensorView")
        try:
            self.authenticate(source)
        except self.view_error as error:
            raise self.refusal(
                "dtype_conversion source no longer matches its admitted view"
            ) from error


class _GraphViewDescriptor(Protocol):
    @property
    def shape_dimensions(self) -> tuple[int, ...]: ...

    @property
    def element_dtype(self) -> object: ...

    @property
    def view_class(self) -> object: ...


class _GraphView(Protocol):
    @property
    def descriptor(self) -> _GraphViewDescriptor: ...


@dataclass(frozen=True, slots=True)
class GraphViewAdmission[View: _GraphView]:
    """Common cache-view metadata admission, with native device predicates and typed errors."""

    view_type: type[View]
    authenticate: Callable[[View], None]
    native_route_matches: Callable[[View], bool]
    refusal: Callable[[str], Exception]

    def require(
        self, view: View, shape: tuple[int, ...], dtype: object, view_class: object, role: str
    ) -> None:
        if type(view) is not self.view_type:
            raise self.refusal(f"{role} is not an exact TensorView")
        self.authenticate(view)
        descriptor = view.descriptor
        if (
            descriptor.shape_dimensions != shape
            or descriptor.element_dtype is not dtype
            or descriptor.view_class is not view_class
            or not self.native_route_matches(view)
        ):
            raise self.refusal(f"{role} differs from its graph route")


def borrowed_storage_identities[View, Identity](
    views: tuple[View, ...],
    view_type: type[View],
    authenticate: Callable[[View], None],
    read_identity: Callable[[View], Identity],
    refusal: Callable[[str], Exception],
) -> set[Identity]:
    """Authenticate each borrowed native owner before reading its storage identity."""

    identities: set[Identity] = set()
    for view in views:
        if type(view) is not view_type:
            raise refusal("borrowed publication input is not a TensorView")
        authenticate(view)
        identities.add(read_identity(view))
    return identities


@dataclass(frozen=True, slots=True)
class LayoutTransformFields:
    """The two immutable transform vectors; each native engine retains its own guards."""

    source_axis_for_logical_axis: tuple[int, ...]
    step_elements: tuple[int, ...]

    def require_metadata(
        self, maximum_rank: int, maximum_step: int, refusal: Callable[[str], Exception]
    ) -> None:
        """Validate portable axis/step metadata; native callers retain error and value types."""

        if (
            type(self.source_axis_for_logical_axis) is not tuple
            or type(self.step_elements) is not tuple
        ):
            raise refusal("layout transform vectors must be exact immutable tuples")
        rank = len(self.source_axis_for_logical_axis)
        if (
            rank != len(self.step_elements)
            or rank > maximum_rank
            or any(type(axis) is not int for axis in self.source_axis_for_logical_axis)
            or tuple(sorted(self.source_axis_for_logical_axis)) != tuple(range(rank))
            or any(
                type(step) is not int or not 1 <= step <= maximum_step
                for step in self.step_elements
            )
        ):
            raise refusal("layout transform must contain one exact permutation and positive steps")

    @property
    def is_identity(self) -> bool:
        return self.source_axis_for_logical_axis == tuple(
            range(len(self.source_axis_for_logical_axis))
        ) and all(step == 1 for step in self.step_elements)

    @property
    def has_nonidentity_permutation(self) -> bool:
        return self.source_axis_for_logical_axis != tuple(
            range(len(self.source_axis_for_logical_axis))
        )


class ParameterStorage(Protocol):
    @property
    def shape_dimensions(self) -> tuple[int, ...]: ...

    @property
    def storage_extent_elements(self) -> int: ...

    @property
    def element_dtype(self) -> object: ...

    @property
    def view_class(self) -> object: ...


class ExpectedParameterShape(Protocol):
    @property
    def dimensions(self) -> tuple[int, ...]: ...

    @property
    def checked_element_count(self) -> int: ...


class ParameterPlanDimensions(Protocol):
    """The six fields this data-type storage query reads; no configuration dependency."""

    @property
    def input_width(self) -> int: ...

    @property
    def model_width(self) -> int: ...

    @property
    def intermediate_width(self) -> int: ...

    @property
    def block_count(self) -> int: ...

    @property
    def output_width(self) -> int: ...

    @property
    def output_bias(self) -> bool: ...


def parameter_plan_extent(model: ParameterPlanDimensions) -> tuple[int, int]:
    """Count the original model plan and its FP32-master bytes without allocating tensors."""

    count = 4 * model.block_count + 3 + int(model.output_bias)
    scalars = (
        model.model_width * model.input_width
        + 3 * model.block_count * model.model_width * model.intermediate_width
        + model.output_width * model.model_width
        + (model.block_count + 1) * model.model_width
        + (model.output_width if model.output_bias else 0)
    )
    return count, scalars * 4


def identical_view_owners(retained: tuple[object, ...], observed: tuple[object, ...]) -> bool:
    """Compare exact retained objects, never equal numerical contents or synthesized aliases."""

    return len(retained) == len(observed) and all(
        actual is expected for actual, expected in zip(retained, observed, strict=True)
    )


def require_generation_owners(
    generations: tuple[str, str],
    views: tuple[tuple[object, ...], tuple[object, ...]],
    refusal: Callable[[], Exception],
) -> None:
    """Join an actual retained generation and exact view owners; no native construction."""

    if generations[0] != generations[1] or not identical_view_owners(*views):
        raise refusal()


def parameter_storage_matches(
    actual: ParameterStorage,
    expected: ExpectedParameterShape,
    expected_dtype: object,
    expected_view_class: object,
) -> bool:
    """Preserve lazy field-check order; engine adapters own dtype/layout admission."""
    return (
        actual.shape_dimensions == expected.dimensions
        and actual.storage_extent_elements == expected.checked_element_count
        and actual.element_dtype is expected_dtype
        and actual.view_class is expected_view_class
    )


def require_positive_binary32_parameter(value: object, refusal: Callable[[], Exception]) -> float:
    """Reuse the original RMS epsilon cast/guard, including bool rejection and error causes."""

    try:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("epsilon is not numeric")
        epsilon = float(value)
        compute_epsilon = float(struct.unpack("<f", struct.pack("<f", epsilon))[0])
    except (OverflowError, TypeError, struct.error) as error:
        raise refusal() from error
    if (
        not math.isfinite(epsilon)
        or epsilon <= 0.0
        or not math.isfinite(compute_epsilon)
        or compute_epsilon <= 0.0
    ):
        raise refusal()
    return compute_epsilon


def retain_fresh_storage[Identity](
    identity: Identity, occupied: set[Identity], refusal: Callable[[], Exception]
) -> None:
    """Reject a reused native identity before retaining the newly admitted storage owner."""

    if identity in occupied:
        raise refusal()
    occupied.add(identity)


def require_unchanged_parameter_generation[View](
    read_views: Callable[[], tuple[View, ...]],
    read_generation: Callable[[], str],
    expected: tuple[tuple[View, ...], str],
    refusal: Callable[[], Exception],
) -> None:
    """Reauthenticate native views before reading generation and checking retained owners."""

    observed = read_views()
    views, generation = expected
    require_generation_owners((read_generation(), generation), (observed, views), refusal)
