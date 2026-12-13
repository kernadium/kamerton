"""Reset upload/execution custody; native ports, exact receipts and catch sets remain bound."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal, Protocol, TypedDict, TypeGuard, Unpack, cast

from kamerton_python_shared.configuration.metadata import ParameterShape
from kamerton_python_shared.data_type.storage import (
    SourceSnapshotFailure,
    TensorViewClass,
    capture_source_snapshot,
    parameter_storage_matches,
)
from kamerton_python_shared.optimizer.reset.metadata import touched_q8_blocks
from kamerton_python_shared.optimizer.state._custody_protocols import (
    _BlockwiseMoment,
    _IdentifiedView,
    _IdentifiedViewOwner,
    _MomentPair,
)
from kamerton_python_shared.optimizer.state.custody import (
    OptimizerStateTypes,
    StateStorageDescriptor,
)
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode

# Every uploaded reset material tensor is a contiguous zero-offset row-major view.
_VIEW_CLASS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


class _View[Identity](Protocol):
    @property
    def descriptor(self) -> StateStorageDescriptor[Identity]: ...


class _UploadRequest(Protocol):
    @property
    def shape(self) -> ParameterShape: ...

    @property
    def element_dtype(self) -> object: ...

    @property
    def request_identity(self) -> object: ...


class _UploadReceipt[View](Protocol):
    @property
    def tensor_view(self) -> View: ...

    @property
    def completed(self) -> bool: ...

    @property
    def request_identity(self) -> object: ...


class _UploadFields[View, Shape, DType](TypedDict):
    device_anchor: View
    payload: bytes
    shape: Shape
    byte_extent: int
    element_dtype: DType
    purpose: Literal["optimizer_reset_material"]


class _UploadConstructor[View, Shape, DType, Request](Protocol):
    def __call__(self, **fields: Unpack[_UploadFields[View, Shape, DType]]) -> Request: ...


def _is_exact[Target](value: object, expected: type[Target]) -> TypeGuard[Target]:
    return type(value) is expected


@dataclass(frozen=True, slots=True)
class ResetUploadReader[
    View: _View[object],
    Shape: ParameterShape,
    DType,
    Request: _UploadRequest,
    Receipt: _UploadReceipt[object],
]:
    construct: _UploadConstructor[View, Shape, DType, Request]
    receipt_type: type[Receipt]
    view_type: type[View]
    error_type: type[Exception]
    mismatch: Callable[[str], Exception]
    operation_catch: tuple[type[Exception], ...]
    operation_failed: Callable[[str], Exception]

    def upload(
        self,
        anchor: View,
        material: tuple[bytes, Shape, DType, str],
        operation_lookup: Callable[[], Callable[[Request], Receipt]],
        custody: tuple[set[object], Callable[[Receipt], None]],
    ) -> View:
        """Keep construction, port call, exact receipt, signature and alias checks in order."""

        payload, shape, dtype, role = material
        occupied, retain = custody
        request = self.construct(
            device_anchor=anchor,
            payload=payload,
            shape=shape,
            byte_extent=len(payload),
            element_dtype=dtype,
            purpose="optimizer_reset_material",
        )
        receipt = capture_source_snapshot(
            lambda: operation_lookup()(request),
            SourceSnapshotFailure(
                self.operation_catch,
                self.operation_failed,
                f"optimizer reset material upload failed for {role}",
            ),
        )
        if type(receipt) is not self.receipt_type:
            raise self.mismatch("optimizer reset material upload returned a foreign receipt")
        try:
            view = receipt.tensor_view
            if not _is_exact(view, self.view_type):
                raise self.mismatch(
                    "optimizer reset material upload differs from its exact request"
                )
            descriptor = view.descriptor
            if (
                receipt.completed is not True
                or receipt.request_identity is not request.request_identity
                or not parameter_storage_matches(descriptor, request.shape, dtype, _VIEW_CLASS)
                or descriptor.storage_identity in occupied
            ):
                raise self.mismatch(
                    "optimizer reset material upload differs from its exact request"
                )
            occupied.add(descriptor.storage_identity)
            retain(receipt)
            return view
        except self.error_type:
            raise
        except (AttributeError, TypeError, ValueError) as error:
            raise self.mismatch("optimizer reset material upload receipt is incomplete") from error

    def bind_uploader(
        self,
        anchor: View,
        operation_lookup: Callable[[], Callable[[Request], Receipt]],
        occupied: set[object],
    ) -> Callable[[bytes, Shape, DType, str], View]:
        """Bind anchor, live occupied storage and receipt retention into one upload callable."""

        receipts: list[Receipt] = []

        def upload_material(payload: bytes, shape: Shape, element_dtype: DType, role: str) -> View:
            return self.upload(
                anchor,
                (payload, shape, element_dtype, role),
                operation_lookup,
                (occupied, receipts.append),
            )

        return upload_material


@dataclass(frozen=True, slots=True)
class ResetProgramFailure:
    """Read the native program name only on failure, as in the original exception handler."""

    caught_errors: tuple[type[Exception], ...]
    refusal: Callable[[str], Exception]
    message: Callable[[], str]


def execute_reset_program[Request, Receipt](
    request: Request,
    operation_lookup: Callable[[], Callable[[Request], Receipt]],
    receipt_type: type[Receipt],
    failure: ResetProgramFailure,
    custody: tuple[
        Callable[[str], Exception],
        Callable[[Receipt, Request], None],
        Callable[[Receipt], None],
    ],
) -> Receipt:
    """Execute once, authenticate its exact native echo and retain mandatory lifetime custody."""

    mismatch, require, retain = custody
    try:
        receipt = operation_lookup()(request)
    except failure.caught_errors as error:
        raise failure.refusal(failure.message()) from error
    if type(receipt) is not receipt_type:
        raise mismatch("optimizer reset adapter returned a foreign program receipt")
    require(receipt, request)
    retain(receipt)
    return receipt


def require_q8_moment_pair[Moment](
    state: _MomentPair[object], moment_type: type[Moment], refusal: Callable[[str], Exception]
) -> tuple[Moment, Moment]:
    """Read both native moments only after the unchanged exact-representation guard."""

    first, second = state.first_moment, state.second_moment
    if not _is_exact(first, moment_type) or not _is_exact(second, moment_type):
        raise refusal("optimizer q8 reset requires a complete q8 moment pair")
    return first, second


class _Q8ResetTensor[View, Shape](Protocol):
    @property
    def tensor_view(self) -> View: ...

    @property
    def shape(self) -> Shape: ...


class _Q8ResetMoment[View, Shape](Protocol):
    @property
    def moment_code(self) -> _Q8ResetTensor[View, Shape]: ...

    @property
    def moment_scale(self) -> _Q8ResetTensor[View, Shape]: ...


class _Q8ResetDescriptor(Protocol):
    @property
    def shape(self) -> ParameterShape: ...


class _Q8ResetParameterState(Protocol):
    @property
    def descriptor(self) -> object: ...

    @property
    def first_moment(self) -> object: ...

    @property
    def second_moment(self) -> object: ...


class _Q8ResetRequestFields[View, Shape](TypedDict):
    first_moment_code: View
    first_moment_scale: View
    second_moment_code: View
    second_moment_scale: View
    shape: Shape
    scale_shape: Shape
    axis: Literal[0, 1]
    fixed_indices: tuple[int, ...]
    touched_blocks: tuple[int, ...]


class _Q8ResetRequestFactory[View, Shape, Request](Protocol):
    def __call__(self, **fields: Unpack[_Q8ResetRequestFields[View, Shape]]) -> Request: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class Q8ResetSelection:
    """Selected matrix axis and sorted slice indices for one grouped q8 moment reset."""

    axis: Literal[0, 1]
    fixed_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Q8MomentResetter[
    View: _IdentifiedView[object],
    Descriptor: _Q8ResetDescriptor,
    Tensor: _IdentifiedViewOwner[object],
    Receipt,
    Moment,
    ParameterState: _Q8ResetParameterState,
]:
    """Shared grouped q8 moment reset orchestration; native requests and seals stay bound."""

    state_types: OptimizerStateTypes[View, Tensor, Receipt, Moment]
    parameter_state_type: Callable[[Descriptor, Moment, Moment], ParameterState]

    def reset[Shape: ParameterShape, Request, ResetReceipt](
        self,
        previous: ParameterState,
        *,
        selection: Q8ResetSelection,
        construct_request: _Q8ResetRequestFactory[View, Shape, Request],
        execute: Callable[[Request], ResetReceipt],
    ) -> ParameterState:
        """Reset every selected slice, then encode each touched q8 block once."""

        first, second = require_q8_moment_pair(
            previous,
            cast(type[_Q8ResetMoment[View, Shape]], self.state_types.blockwise_moment),
            partial(self.state_types.build_error, OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH),
        )
        descriptor = cast(Descriptor, previous.descriptor)
        shape = cast(Shape, descriptor.shape)
        touched_blocks = touched_q8_blocks(
            shape.dimensions, selection.axis, selection.fixed_indices
        )
        request = construct_request(
            first_moment_code=first.moment_code.tensor_view,
            first_moment_scale=first.moment_scale.tensor_view,
            second_moment_code=second.moment_code.tensor_view,
            second_moment_scale=second.moment_scale.tensor_view,
            shape=shape,
            scale_shape=first.moment_scale.shape,
            axis=selection.axis,
            fixed_indices=selection.fixed_indices,
            touched_blocks=touched_blocks,
        )
        receipt = execute(request)
        moments = self.state_types.moment_factory().blockwise_pair(
            cast(_BlockwiseMoment[Tensor], first),
            cast(_BlockwiseMoment[Tensor], second),
            cast(Receipt, receipt),
            first_output=0,
        )
        return self.parameter_state_type(descriptor, *moments)
