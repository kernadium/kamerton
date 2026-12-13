"""Constant-memory TensorPack resource budgets for complete optimizer state."""

from math import prod

from ...configuration import OptimizerVariant
from ...errors import CanonicalReferenceError
from ...tensorpack import TensorPackResourceBudget
from ..ports import OptimizerParameterPlan, optimizer_parameter_specifications
from .state_records import (
    _age_state_layout_entries,
    _parameter_state_layout_entries,
    _StateLayoutEntry,
    _variant,
)

_UINT32_MAXIMUM = (1 << 32) - 1
_UINT64_MAXIMUM = (1 << 64) - 1
_TENSORPACK_FILE_HEADER_BYTES = 32
_TENSORPACK_RECORD_HEADER_BYTES = 32
_TENSORPACK_ALIGNMENT_BYTES = 64
# GRAPH-001 fixes four descriptors per block and three/four terminal descriptors.
_PARAMETER_DESCRIPTORS_PER_BLOCK = 4
_TERMINAL_DESCRIPTOR_COUNT_WITHOUT_BIAS = 3
_TERMINAL_DESCRIPTOR_COUNT_WITH_BIAS = 4


def _resource_layout(
    parameter_plan: OptimizerParameterPlan,
    optimizer_variant: OptimizerVariant,
) -> tuple[tuple[_StateLayoutEntry, ...], tuple[_StateLayoutEntry, ...], int]:
    specifications = optimizer_parameter_specifications(parameter_plan)
    descriptor_count = len(specifications)
    terminal_count = (
        _TERMINAL_DESCRIPTOR_COUNT_WITH_BIAS
        if descriptor_count % _PARAMETER_DESCRIPTORS_PER_BLOCK == 0
        else _TERMINAL_DESCRIPTOR_COUNT_WITHOUT_BIAS
    )
    block_count = (descriptor_count - terminal_count) // _PARAMETER_DESCRIPTORS_PER_BLOCK
    if block_count < 1 or descriptor_count % _PARAMETER_DESCRIPTORS_PER_BLOCK not in (
        0,
        _TERMINAL_DESCRIPTOR_COUNT_WITHOUT_BIAS,
    ):
        raise CanonicalReferenceError("parameter plan has an invalid GRAPH-001 inventory")
    block_entries = tuple(
        sorted(
            (
                entry
                for specification in specifications[1:5]
                for entry in _parameter_state_layout_entries(specification, optimizer_variant)
            ),
            key=lambda entry: entry[0].encode("utf-8"),
        )
    )
    fixed_specifications = (
        specifications[0],
        specifications[1 + _PARAMETER_DESCRIPTORS_PER_BLOCK * block_count],
        specifications[2 + _PARAMETER_DESCRIPTORS_PER_BLOCK * block_count],
        *((specifications[-1],) if terminal_count == _TERMINAL_DESCRIPTOR_COUNT_WITH_BIAS else ()),
    )
    fixed_entries = tuple(
        sorted(
            (
                *(
                    entry
                    for specification in fixed_specifications
                    for entry in _parameter_state_layout_entries(specification, optimizer_variant)
                ),
                *_age_state_layout_entries(parameter_plan),
            ),
            key=lambda entry: entry[0].encode("utf-8"),
        )
    )
    return block_entries, fixed_entries, block_count


def _advance_records(offset: int, entries: tuple[_StateLayoutEntry, ...]) -> int:
    for name, tensor_dtype, shape in entries:
        payload_bytes = prod(shape) * tensor_dtype.byte_count
        offset += _TENSORPACK_RECORD_HEADER_BYTES + len(shape) * 8 + len(name.encode("utf-8"))
        offset += -offset % _TENSORPACK_ALIGNMENT_BYTES
        offset += payload_bytes
    return offset


def _advance_repeated_blocks(
    offset: int, block_entries: tuple[_StateLayoutEntry, ...], block_count: int
) -> int:
    completed_blocks = 0
    seen_remainders: dict[int, tuple[int, int]] = {}
    while completed_blocks < block_count:
        remainder = offset % _TENSORPACK_ALIGNMENT_BYTES
        if remainder in seen_remainders:
            prior_count, prior_offset = seen_remainders[remainder]
            cycle_length = completed_blocks - prior_count
            jump_count = (block_count - completed_blocks) // cycle_length
            if jump_count:
                offset += (offset - prior_offset) * jump_count
                completed_blocks += cycle_length * jump_count
                continue
        else:
            seen_remainders[remainder] = (completed_blocks, offset)
        offset = _advance_records(offset, block_entries)
        completed_blocks += 1
    return offset


def _payload_byte_count(entries: tuple[_StateLayoutEntry, ...]) -> int:
    return sum(prod(shape) * tensor_dtype.byte_count for _name, tensor_dtype, shape in entries)


def optimizer_state_resource_budget(
    parameter_plan: OptimizerParameterPlan, optimizer_variant: OptimizerVariant
) -> TensorPackResourceBudget:
    """Derive the exact state TensorPack work bound without materializing the plan."""

    variant = _variant(optimizer_variant)
    block_entries, fixed_entries, block_count = _resource_layout(parameter_plan, variant)
    tensor_count = len(block_entries) * block_count + len(fixed_entries)
    if tensor_count > _UINT32_MAXIMUM:
        raise CanonicalReferenceError("optimizer state TensorPack tensor count exceeds uint32")
    offset = _advance_repeated_blocks(_TENSORPACK_FILE_HEADER_BYTES, block_entries, block_count)
    offset = _advance_records(offset, fixed_entries)
    total_payload = _payload_byte_count(block_entries) * block_count + _payload_byte_count(
        fixed_entries
    )
    if offset > _UINT64_MAXIMUM or total_payload > _UINT64_MAXIMUM:
        raise CanonicalReferenceError("optimizer state TensorPack size exceeds uint64")
    return TensorPackResourceBudget(
        maximum_file_byte_count=offset,
        maximum_tensor_count=tensor_count,
        maximum_total_payload_byte_count=total_payload,
    )


__all__ = ["optimizer_state_resource_budget"]
