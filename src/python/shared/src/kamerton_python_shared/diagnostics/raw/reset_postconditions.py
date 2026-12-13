"""Parameter, moment, material, and cohort postconditions for completed resets."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

from kamerton_canonical.configuration import ParameterShapeDescriptor, ParameterShapePlan
from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.neuron_reset.material import (
    ResetMaterialError,
    require_binary32_reset_image,
)

from .errors import (
    CompletedResetValidationRule,
    DiagnosticError,
    completed_reset_failure,
)
from .reset_primitives import (
    BINARY32_REPRESENTATION,
    BLOCKWISE_Q8_BLOCK_SIZE,
    BLOCKWISE_Q8_REPRESENTATION,
    find_parameter,
    positive_one_bits,
    require_binary32_payload,
    require_byte_payload,
    selected_elements,
)
from .reset_records import (
    CompletedResetBinary32Payload,
    CompletedResetCohortSnapshot,
    CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot,
    CompletedResetMaterialSlice,
    CompletedResetMomentKind,
    CompletedResetMomentSnapshot,
    CompletedResetParameterSnapshot,
    CompletedResetQ8ReplayRequest,
    CompletedResetStateSnapshot,
    CompletedResetValidationContext,
)


class _ResetImageSource(Protocol):
    @property
    def before(self) -> CompletedResetStateSnapshot: ...

    @property
    def after(self) -> CompletedResetStateSnapshot: ...

    @property
    def reset_event(self) -> CompletedResetEventSnapshot: ...


class _ParameterSliceShape(Protocol):
    @property
    def dimensions(self) -> tuple[int, ...]: ...


class _ParameterSliceDescriptor(Protocol):
    @property
    def shape(self) -> _ParameterSliceShape: ...

    @property
    def graph_role(self) -> str: ...


def require_parameter_reset_images[Descriptor: ParameterDescriptor](
    context: _ResetImageSource,
    plan: Iterable[Descriptor],
    material: tuple[CompletedResetMaterialSlice, ...],
) -> None:
    """Check captured images in the original order with native selection/lookup functions."""

    for index, descriptor in enumerate(plan):
        before = context.before.parameters[index].parameter.bits
        after = context.after.parameters[index].parameter.bits
        selected = selected_elements(descriptor, context.reset_event.selected_slices)
        require_untouched_parameter_bits(selected, before, after)

    def find(role: str, block: int) -> tuple[int, Descriptor]:
        return find_parameter(plan, role, block)

    require_selected_material(
        context.after.parameters,
        context.reset_event.selected_slices,
        material,
        find,
        selected_parameter_slice,
    )


def require_optimizer_reset_images[Descriptor: ParameterDescriptor](
    context: _ResetImageSource,
    plan: Iterable[Descriptor],
    binary32: Callable[
        [tuple[bool, ...], CompletedResetMomentSnapshot, CompletedResetMomentSnapshot], None
    ],
    q8: Callable[
        [
            Descriptor,
            tuple[bool, ...],
            tuple[CompletedResetMomentSnapshot, CompletedResetMomentSnapshot],
            CompletedResetMomentKind,
        ],
        None,
    ],
) -> None:
    """Dispatch actual captured moments; each consumer retains its native replay boundary."""

    entries = (
        (
            descriptor,
            selected_elements(descriptor, context.reset_event.selected_slices),
            context.before.parameters[index],
            context.after.parameters[index],
        )
        for index, descriptor in enumerate(plan)
    )
    require_parameter_moment_images(entries, binary32, q8)


def require_untouched_parameter_bits(
    selected: tuple[bool, ...],
    before: tuple[int, ...],
    after: tuple[int, ...],
) -> None:
    """Require the identical raw bit image outside selected coordinates."""

    if any(
        not chosen and old != new for chosen, old, new in zip(selected, before, after, strict=True)
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.UNTOUCHED_PARAMETER,
            "an unselected parameter element changed during reset",
        )


def require_selected_material[Descriptor](
    parameters: tuple[CompletedResetParameterSnapshot, ...],
    selections: tuple[CompletedResetEventSliceSnapshot, ...],
    material: tuple[CompletedResetMaterialSlice, ...],
    find: Callable[[str, int], tuple[int, Descriptor]],
    slice_bits: Callable[[Descriptor, tuple[int, ...], int], tuple[int, ...]],
) -> None:
    """Share selected-image checking; native descriptor lookup and evidence stay owned."""

    for item, replayed in zip(selections, material, strict=True):
        for role, expected in (
            ("block_up_projection_weight", replayed.up_projection_row),
            ("block_gate_projection_weight", replayed.gate_projection_row),
            ("block_down_projection_weight", replayed.down_projection_column),
        ):
            index, descriptor = find(role, item.block_number)
            actual = parameters[index].parameter.bits
            if slice_bits(descriptor, actual, item.intermediate_index) != expected.bits:
                raise completed_reset_failure(
                    CompletedResetValidationRule.SELECTED_PARAMETER_MATERIAL,
                    "post-reset parameter slice differs from deterministic material",
                )


def require_parameter_moment_images[Descriptor](
    entries: Iterable[
        tuple[
            Descriptor,
            tuple[bool, ...],
            CompletedResetParameterSnapshot,
            CompletedResetParameterSnapshot,
        ]
    ],
    binary32: Callable[
        [tuple[bool, ...], CompletedResetMomentSnapshot, CompletedResetMomentSnapshot], None
    ],
    q8: Callable[
        [
            Descriptor,
            tuple[bool, ...],
            tuple[CompletedResetMomentSnapshot, CompletedResetMomentSnapshot],
            CompletedResetMomentKind,
        ],
        None,
    ],
) -> None:
    """Share only ordered dispatch to each consumer's existing replay/checking boundaries."""

    for descriptor, selected, before, after in entries:
        for kind, old, new in (
            (CompletedResetMomentKind.FIRST, before.first_moment, after.first_moment),
            (CompletedResetMomentKind.SECOND, before.second_moment, after.second_moment),
        ):
            if old.representation_id == BINARY32_REPRESENTATION:
                binary32(selected, old, new)
            else:
                q8(descriptor, selected, (old, new), kind)


def selected_parameter_slice(
    descriptor: _ParameterSliceDescriptor,
    values: tuple[int, ...],
    intermediate_index: int,
) -> tuple[int, ...]:
    if descriptor.graph_role in (
        "block_up_projection_weight",
        "block_gate_projection_weight",
    ):
        row_width = descriptor.shape.dimensions[1]
        start = intermediate_index * row_width
        return values[start : start + row_width]
    row_count, column_count = descriptor.shape.dimensions
    return tuple(
        values[row_number * column_count + intermediate_index] for row_number in range(row_count)
    )


def require_parameter_postconditions(
    context: CompletedResetValidationContext,
    plan: ParameterShapePlan,
    material: tuple[CompletedResetMaterialSlice, ...],
) -> None:
    """Require untouched peers and exact deterministic selected parameter bits."""

    require_parameter_reset_images(context, plan, material)


def require_binary32_moment_image(
    selected: tuple[bool, ...],
    before: CompletedResetMomentSnapshot,
    after: CompletedResetMomentSnapshot,
) -> None:
    old_bits, new_bits = binary32_moment_bits(before, after)
    try:
        require_binary32_reset_image(selected, old_bits, new_bits)
    except ResetMaterialError as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.BINARY32_MOMENT_IMAGE, str(error)
        ) from error


def binary32_moment_bits(
    before: CompletedResetMomentSnapshot, after: CompletedResetMomentSnapshot
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Require the saved binary32 carrier schema before either consumer checks its reset image."""

    if before.binary32 is None or after.binary32 is None:
        raise completed_reset_failure(
            CompletedResetValidationRule.BINARY32_MOMENT_IMAGE,
            "binary32 optimizer moment schema is incomplete",
        )
    return before.binary32.bits, after.binary32.bits


def _require_q8_moment(
    context: CompletedResetValidationContext,
    descriptor: ParameterShapeDescriptor,
    selected: tuple[bool, ...],
    moments: tuple[CompletedResetMomentSnapshot, CompletedResetMomentSnapshot],
    kind: CompletedResetMomentKind,
) -> None:
    require_q8_replay_image(
        descriptor,
        selected,
        moments,
        kind,
        Q8ReplayPorts(
            context.q8_replay.replay,
            CompletedResetQ8ReplayRequest,
            (AttributeError, IndexError, RuntimeError, TypeError, ValueError),
            require_binary32_payload,
        ),
    )


@dataclass(frozen=True, slots=True)
class Q8ReplayPorts[Descriptor, Request]:
    """Bind the native Q8 replay request, exception policy and payload authentication."""

    replay: Callable[[Request], CompletedResetMomentSnapshot]
    construct_request: Callable[
        [Descriptor, CompletedResetMomentKind, CompletedResetMomentSnapshot, tuple[bool, ...]],
        Request,
    ]
    caught_errors: tuple[type[Exception], ...]
    authenticate_binary32: Callable[
        [CompletedResetBinary32Payload, int, str, CompletedResetValidationRule], None
    ]


def require_q8_replay_image[Descriptor: ParameterDescriptor, Request](
    descriptor: Descriptor,
    selected: tuple[bool, ...],
    moments: tuple[CompletedResetMomentSnapshot, CompletedResetMomentSnapshot],
    kind: CompletedResetMomentKind,
    ports: Q8ReplayPorts[Descriptor, Request],
) -> None:
    """Join the native replay request/result to one image check, with its original catch set."""

    before, after = moments
    try:
        replayed = ports.replay(ports.construct_request(descriptor, kind, before, selected))
    except DiagnosticError:
        raise
    except ports.caught_errors as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.Q8_MOMENT_REPLAY,
            "q8 optimizer replay failed before publishing a complete image",
        ) from error
    require_q8_moment_image(
        replayed, after, descriptor.shape.checked_element_count, ports.authenticate_binary32
    )


def require_optimizer_postconditions(
    context: CompletedResetValidationContext,
    plan: ParameterShapePlan,
) -> None:
    """Dispatch captured moment images to the existing native replay/checking boundaries."""

    def check_q8(
        descriptor: ParameterShapeDescriptor,
        selected: tuple[bool, ...],
        moments: tuple[CompletedResetMomentSnapshot, CompletedResetMomentSnapshot],
        kind: CompletedResetMomentKind,
    ) -> None:
        _require_q8_moment(context, descriptor, selected, moments, kind)

    check_optimizer_postconditions(context, plan, check_q8)


def check_optimizer_postconditions[Descriptor: ParameterDescriptor](
    context: _ResetImageSource,
    plan: Iterable[Descriptor],
    check_q8: Callable[
        [
            Descriptor,
            tuple[bool, ...],
            tuple[CompletedResetMomentSnapshot, CompletedResetMomentSnapshot],
            CompletedResetMomentKind,
        ],
        None,
    ],
) -> None:
    """The sole optimizer postcondition dispatch over authenticated captured images."""

    require_optimizer_reset_images(context, plan, require_binary32_moment_image, check_q8)


def require_cohort_postconditions(context: _ResetImageSource) -> None:
    """Require selected products reset to one and peer products unchanged."""

    before = context.before.cohorts
    after = context.after.cohorts
    require_cohort_images(
        before,
        after,
        {item.update_cohort_ordinal for item in context.reset_event.selected_slices},
        positive_one_bits(),
    )


def require_q8_moment_image(
    replayed: CompletedResetMomentSnapshot,
    after: CompletedResetMomentSnapshot,
    element_count: int,
    authenticate_binary32: Callable[
        [CompletedResetBinary32Payload, int, str, CompletedResetValidationRule], None
    ] = require_binary32_payload,
) -> None:
    """Authenticate the same returned Q8 image after each native replay."""

    scale_count = (element_count + BLOCKWISE_Q8_BLOCK_SIZE - 1) // BLOCKWISE_Q8_BLOCK_SIZE
    if (
        type(replayed) is not CompletedResetMomentSnapshot
        or replayed.representation_id != BLOCKWISE_Q8_REPRESENTATION
        or replayed.binary32 is not None
        or replayed.codes is None
        or replayed.scales is None
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.Q8_MOMENT_REPLAY,
            "q8 optimizer replay returned the wrong representation",
        )
    require_byte_payload(
        replayed.codes,
        element_count,
        "replayed q8 code",
        CompletedResetValidationRule.Q8_MOMENT_REPLAY,
    )
    authenticate_binary32(
        replayed.scales,
        scale_count,
        "replayed q8 scale",
        CompletedResetValidationRule.Q8_MOMENT_REPLAY,
    )
    if (
        after.codes is None
        or after.scales is None
        or replayed.codes.payload != after.codes.payload
        or replayed.scales.bits != after.scales.bits
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.Q8_MOMENT_IMAGE,
            "q8 optimizer codes and scales differ from the exact reset image",
        )


def require_cohort_images(
    before: CompletedResetCohortSnapshot,
    after: CompletedResetCohortSnapshot,
    selected: set[int],
    one_bits: int,
) -> None:
    """Share exact inventory, update receipt, and beta-product bit checks."""

    if (
        len(before.first_beta_product.bits) != len(after.first_beta_product.bits)
        or len(before.second_beta_product.bits) != len(after.second_beta_product.bits)
        or before.update_count != after.update_count
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.COHORT_INVENTORY,
            "reset changed the cohort inventory or independent update receipt",
        )
    products = zip(
        before.first_beta_product.bits,
        before.second_beta_product.bits,
        after.first_beta_product.bits,
        after.second_beta_product.bits,
        strict=True,
    )
    for ordinal, (old_first, old_second, new_first, new_second) in enumerate(products):
        expected_first = one_bits if ordinal in selected else old_first
        expected_second = one_bits if ordinal in selected else old_second
        if new_first != expected_first or new_second != expected_second:
            raise completed_reset_failure(
                CompletedResetValidationRule.COHORT_VALUES,
                "selected cohort products were not reset to one or untouched cohorts re-aged",
            )
