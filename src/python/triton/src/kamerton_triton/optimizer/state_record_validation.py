"""python_triton-owned OPT-STATE-001 record layout, TensorPack budget and persisted-value rules.

Optimizer state construction and load/adoption stay engine-owned under ARCH-001 section 4, so the
complete persisted-state checks run here over Triton's own inventory instead of borrowing canonical
optimizer implementation. The shared contract leaves still own the outer artifact identity.
"""

from collections.abc import Mapping, Sequence
from typing import Final, Literal, Never

from kamerton_canonical.tensorpack import tensorpack_extent
from kamerton_python_shared.optimizer.state.persisted_values import (
    validate_beta_product,
    validate_binary32_moment,
    validate_blockwise_moment,
)

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import ResourceBudget, TensorRecord

from .errors import OptimizerStateError, OptimizerStateErrorCode
from .inventory import (
    MomentInventory,
    OptimizerStateInventory,
)

UPDATE_COUNT_NAME: Final = "optimizer_state.update_count"
_BINARY32_SIGN_BIT: Final = 0x8000_0000  # contract: IEEE binary32 sign bit.
_BINARY32_EXPONENT_MASK: Final = 0x7F80_0000  # contract: all-ones exponent marks non-finite.
_BINARY32_MAGNITUDE_MASK: Final = 0x7FFF_FFFF  # contract: IEEE binary32 magnitude bits.
# contract: OPT-STATE-001 dynamic-map endpoints; an absmax-scaled nonzero block must reach one.
_SIGNED_Q8_ENDPOINT_CODES: Final = (0, 255)
_UNSIGNED_Q8_ENDPOINT_CODES: Final = (255,)

type StateRecordLayout = tuple[tuple[str, ElementDataType, tuple[int, ...]], ...]
type _MomentRole = Literal["first_moment", "second_moment"]


def _refuse(message: str) -> Never:
    raise OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, message)


def state_record_layout(inventory: OptimizerStateInventory) -> StateRecordLayout:
    """Return the exact name-ordered persisted record inventory, including the age receipt."""

    entries = [
        (spec.canonical_name, spec.element_dtype, spec.shape.dimensions)
        for spec in inventory.tensor_specs()
    ]
    entries.append((UPDATE_COUNT_NAME, ElementDataType.UINT64, ()))
    return tuple(sorted(entries, key=lambda entry: entry[0].encode("utf-8")))


def optimizer_state_resource_budget(inventory: OptimizerStateInventory) -> ResourceBudget:
    """Derive the existing wire budget through the shared family extent owner."""
    try:
        return ResourceBudget(
            *tensorpack_extent(
                (name, dtype.byte_count, shape)
                for name, dtype, shape in state_record_layout(inventory)
            )
        )
    except ValueError as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE, str(error)
        ) from error


def _validate_binary32_moment(record: TensorRecord, role: _MomentRole) -> None:
    try:
        validate_binary32_moment(record.name, record.payload, role)
    except ValueError as error:
        _refuse(str(error))


def _validate_blockwise_moment(
    codes: TensorRecord, scales: TensorRecord, role: _MomentRole
) -> None:
    try:
        validate_blockwise_moment(codes.name, codes.payload, scales.name, scales.payload, role)
    except ValueError as error:
        _refuse(str(error))


def _validate_moment(
    moment: MomentInventory, role: _MomentRole, by_name: Mapping[str, TensorRecord]
) -> None:
    if moment.storage_kind == "binary32":
        _validate_binary32_moment(by_name[moment.tensors[0].canonical_name], role)
    else:
        codes, scales = (by_name[spec.canonical_name] for spec in moment.tensors)
        _validate_blockwise_moment(codes, scales, role)


def _validate_beta_product(record: TensorRecord) -> None:
    try:
        validate_beta_product(record.name, record.payload)
    except ValueError as error:
        _refuse(str(error))


def validate_state_records(
    inventory: OptimizerStateInventory, records: Sequence[TensorRecord]
) -> None:
    """Refuse any persisted state outside the exact inventory or OPT-STATE-001 value rules."""

    observed = tuple((record.name, record.element_data_type, record.shape) for record in records)
    if observed != state_record_layout(inventory):
        _refuse("optimizer state TensorPack inventory is incomplete, unexpected or mistyped")
    by_name = {record.name: record for record in records}
    for parameter in inventory.parameter_moments:
        _validate_moment(parameter.first_moment, "first_moment", by_name)
        _validate_moment(parameter.second_moment, "second_moment", by_name)
    for product in (inventory.first_beta_product, inventory.second_beta_product):
        _validate_beta_product(by_name[product.canonical_name])


__all__ = [
    "UPDATE_COUNT_NAME",
    "StateRecordLayout",
    "optimizer_state_resource_budget",
    "state_record_layout",
    "validate_state_records",
]
