"""Same-mechanism Python TensorPack extent bounds, never caller-declared allocation limits."""

import sys
from collections.abc import Iterable
from typing import Protocol

from kamerton_canonical.tensorpack import TensorPackResourceBudget, tensorpack_extent
from kamerton_python_shared.data_type.storage import ParameterPlanDimensions, parameter_plan_extent

# Existing ordinary adapter limit; dynamic payload/file extents do not enlarge it.
ORDINARY_MAXIMUM_TENSOR_COUNT = 65_536
type RecordLayout = tuple[str, int, tuple[int, ...]]


class _StateTensorShape(Protocol):
    @property
    def dimensions(self) -> tuple[int, ...]: ...


class _StateTensorSpecification(Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def element_byte_count(self) -> int: ...

    @property
    def shape(self) -> _StateTensorShape: ...


def require_record_budget(budget: TensorPackResourceBudget) -> TensorPackResourceBudget:
    """Keep writer and reader under the same unchanged record/file ceilings."""
    if budget.maximum_tensor_count > ORDINARY_MAXIMUM_TENSOR_COUNT:
        raise ValueError("artifact exceeds its implementation record-count resource budget")
    if budget.maximum_file_byte_count > sys.maxsize:
        raise ValueError("artifact extent is not representable")
    return budget


def require_parameter_extent(model: ParameterPlanDimensions) -> None:
    """Reject impossible plans before materializing their descriptor sequence."""
    count, payload = parameter_plan_extent(model)
    if count > (1 << 32) - 1 or payload > sys.maxsize:
        raise ValueError("parameter plan extent is not representable")
    if count > ORDINARY_MAXIMUM_TENSOR_COUNT:
        raise ValueError("parameter plan exceeds its implementation record-count resource budget")


def record_extent(layout: Iterable[RecordLayout]) -> tuple[int, int, int]:
    """Compute the exact codec extent; all shape/integer/overflow guards remain codec-owned."""
    extent = tensorpack_extent(layout)
    file_bytes, count, payload_bytes = extent
    budget = TensorPackResourceBudget(
        maximum_file_byte_count=file_bytes,
        maximum_tensor_count=count,
        maximum_total_payload_byte_count=payload_bytes,
    )
    require_record_budget(budget)
    return extent


def record_budget(layout: Iterable[RecordLayout]) -> TensorPackResourceBudget:
    """Adapt the shared extent to the designated canonical-format budget value."""
    file_bytes, count, payload_bytes = record_extent(layout)
    return TensorPackResourceBudget(
        maximum_file_byte_count=file_bytes,
        maximum_tensor_count=count,
        maximum_total_payload_byte_count=payload_bytes,
    )


def optimizer_record_budget(
    specifications: Iterable[_StateTensorSpecification],
) -> TensorPackResourceBudget:
    """The identical native optimizer-state wire layout, including its update scalar."""
    layout = tuple(
        (spec.canonical_name, spec.element_byte_count, spec.shape.dimensions)
        for spec in specifications
    )
    return record_budget((*layout, ("optimizer_state.update_count", 8, ())))


def graph_record_layout(
    model: ParameterPlanDimensions,
    batch_size: int,
    loss_identity: str | None,
    compute_byte_count: int,
    role: str,
) -> tuple[RecordLayout, ...]:
    """The existing exact source/output layout, independent of backend and step ordinal."""
    if role.startswith("step_"):
        role = role.rsplit("_", 1)[-1]
    if role == "input":
        return ((role, 4, (batch_size, model.input_width)),)
    if role == "target":
        shape = (
            (batch_size,)
            if loss_identity == "softmax_cross_entropy"
            else (batch_size, model.output_width)
        )
        return ((role, 4, shape),)
    if role == "output":
        return ((role, compute_byte_count, (batch_size, model.output_width)),)
    if role == "loss":
        return ((role, 4, ()),)
    if role == "backward_output":
        return (
            ("input_gradient", compute_byte_count, (batch_size, model.input_width)),
            ("loss", 4, ()),
        )
    raise ValueError("ordinary TensorPack role has no configured resource budget")
