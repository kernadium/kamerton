"""Exact byte, layout, cohort, and selection laws for reset validation."""

from __future__ import annotations

import hashlib
import math
import re
import struct
import sys
from collections.abc import Iterable

from kamerton_canonical.configuration import (
    ModelConfiguration,
)
from kamerton_python_shared.configuration.metadata import ModelDimensions, ParameterDescriptor
from kamerton_python_shared.neuron_reset.material import intermediate_cohort_ordinal
from kamerton_python_shared.optimizer.state.inventory import eligible_blockwise_q8
from kamerton_python_shared.optimizer.state.persisted_values import cohort_product_count
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant

from .errors import CompletedResetValidationRule, completed_reset_failure
from .reset_records import (
    CompletedResetBinary32Payload,
    CompletedResetBytePayload,
    CompletedResetEventSliceSnapshot,
    CompletedResetLedgerEntrySnapshot,
)

BINARY32_REPRESENTATION = "binary32"
BLOCKWISE_Q8_REPRESENTATION = "blockwise_q8"
# Contract: OPT-STATE-001 block extent and hybrid selection threshold; changing
# either changes persisted Q8 inventory, not merely diagnostic presentation.
BLOCKWISE_Q8_BLOCK_SIZE = 256
# Contract: PRNG-001's exact reset-generation domain; a larger bound would admit
# generation values outside the existing reset stream allocation.
MAXIMUM_RESET_GENERATION = 30_023_997
_SIGNED_INT32_MINIMUM = -(1 << 31)
_SIGNED_INT32_MAXIMUM = (1 << 31) - 1
_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


def is_lower_sha256(value: object) -> bool:
    """Return whether a value is one exact lowercase SHA-256 spelling."""

    return type(value) is str and _LOWER_SHA256.fullmatch(value) is not None


def hash_binary32(bits: tuple[int, ...]) -> str:
    """Hash signed int32 carriers as their canonical little-endian bytes."""

    digest = hashlib.sha256()
    for value in bits:
        if type(value) is not int or not _SIGNED_INT32_MINIMUM <= value <= _SIGNED_INT32_MAXIMUM:
            raise completed_reset_failure(
                CompletedResetValidationRule.SNAPSHOT_PAYLOAD,
                "binary32 payload contains a value outside signed 32-bit storage",
            )
        digest.update(struct.pack("<i", value))
    return digest.hexdigest()


def hash_bytes(payload: bytes) -> str:
    """Return the lowercase identity of exact bytes."""

    return hashlib.sha256(payload).hexdigest()


def binary32_value(bits: int) -> float:
    """Interpret one checked signed carrier as a little-endian binary32 value."""

    if type(bits) is not int or not _SIGNED_INT32_MINIMUM <= bits <= _SIGNED_INT32_MAXIMUM:
        raise completed_reset_failure(
            CompletedResetValidationRule.SNAPSHOT_PAYLOAD,
            "binary32 payload contains a value outside signed 32-bit storage",
        )
    return float(struct.unpack("<f", struct.pack("<i", bits))[0])


def positive_one_bits() -> int:
    """Return the signed carrier for exact positive binary32 one."""

    return int(struct.unpack("<i", struct.pack("<f", 1.0))[0])


def require_finite_binary32(
    bits: tuple[int, ...],
    *,
    nonnegative: bool,
    role: str,
) -> None:
    """Check the saved finite domain using canonical signed int32 carriers."""

    for word in bits:
        value = binary32_value(word)
        if not math.isfinite(value) or (nonnegative and value < 0.0):
            raise completed_reset_failure(
                CompletedResetValidationRule.SNAPSHOT_FINITE_DOMAIN,
                f"completed-reset {role} payload is outside its finite domain",
            )


def require_closed_unit_products(
    products: tuple[tuple[int, ...], ...],
    role: str,
) -> None:
    """Preserve the exact finite, positive-zero, closed-unit cohort product law."""

    for product in products:
        for word in product:
            value = binary32_value(word)
            if not math.isfinite(value) or word == -(1 << 31) or not 0.0 <= value <= 1.0:
                raise completed_reset_failure(
                    CompletedResetValidationRule.SNAPSHOT_FINITE_DOMAIN,
                    f"the {role} cohort product leaves its exact closed-unit domain",
                )


def require_ledger_entry_domain(
    entries: Iterable[CompletedResetLedgerEntrySnapshot],
    model: ModelDimensions,
    role: str,
) -> None:
    """Check one ordered ledger with exact entry and integer field types."""

    previous: tuple[int, int] | None = None
    for entry in entries:
        if type(entry) is not CompletedResetLedgerEntrySnapshot:
            raise completed_reset_failure(
                CompletedResetValidationRule.LEDGER_DOMAIN,
                f"the {role} reset ledger entry structure is invalid",
            )
        coordinate = (entry.block_number, entry.intermediate_index)
        if (
            (previous is not None and coordinate <= previous)
            or type(entry.block_number) is not int
            or type(entry.intermediate_index) is not int
            or type(entry.reset_generation) is not int
            or not 0 <= entry.block_number < model.block_count
            or not 0 <= entry.intermediate_index < model.intermediate_width
            or not 1 <= entry.reset_generation <= MAXIMUM_RESET_GENERATION
        ):
            raise completed_reset_failure(
                CompletedResetValidationRule.LEDGER_DOMAIN,
                f"the {role} reset ledger extent or domain is invalid",
            )
        previous = coordinate


def require_binary32_payload(
    payload: CompletedResetBinary32Payload,
    expected_count: int,
    role: str,
    rule: CompletedResetValidationRule,
) -> None:
    """Authenticate one bounded binary32 payload and digest."""

    valid = (
        type(payload) is CompletedResetBinary32Payload
        and type(payload.bits) is tuple
        and len(payload.bits) == expected_count
        and all(
            type(value) is int and _SIGNED_INT32_MINIMUM <= value <= _SIGNED_INT32_MAXIMUM
            for value in payload.bits
        )
        and is_lower_sha256(payload.sha256)
    )
    if not valid:
        raise completed_reset_failure(
            rule,
            f"the {role} binary32 fields and canonical payload digest disagree",
        )
    if hash_binary32(payload.bits) != payload.sha256:
        raise completed_reset_failure(
            rule,
            f"the {role} binary32 fields and canonical payload digest disagree",
        )


def require_byte_payload(
    payload: CompletedResetBytePayload,
    expected_count: int,
    role: str,
    rule: CompletedResetValidationRule,
) -> None:
    """Authenticate one bounded raw-byte payload and digest."""

    if (
        type(payload) is not CompletedResetBytePayload
        or type(payload.payload) is not bytes
        or len(payload.payload) != expected_count
        or not is_lower_sha256(payload.sha256)
        or hash_bytes(payload.payload) != payload.sha256
    ):
        raise completed_reset_failure(
            rule,
            f"the {role} byte fields and canonical payload digest disagree",
        )


def require_canonical_payload_digest(
    payload: bytes,
    expected_sha256: str,
    role: str,
    rule: CompletedResetValidationRule,
) -> None:
    """Bind a source-authenticated canonical representation to its digest."""

    if (
        type(payload) is not bytes
        or not is_lower_sha256(expected_sha256)
        or hash_bytes(payload) != expected_sha256
    ):
        raise completed_reset_failure(
            rule,
            f"the {role} canonical bytes and payload digest disagree",
        )


def selected_elements(
    descriptor: ParameterDescriptor,
    slices: tuple[CompletedResetEventSliceSnapshot, ...],
) -> tuple[bool, ...]:
    """Return the complete OPT-AGE-001 element mask selected for one parameter."""

    selected = [False] * descriptor.shape.checked_element_count
    for item in slices:
        if descriptor.block_ordinal != item.block_number:
            continue
        if descriptor.graph_role in (
            "block_up_projection_weight",
            "block_gate_projection_weight",
        ):
            row_width = descriptor.shape.dimensions[1]
            start = item.intermediate_index * row_width
            selected[start : start + row_width] = [True] * row_width
        elif descriptor.graph_role == "block_down_projection_weight":
            row_count, column_count = descriptor.shape.dimensions
            for row_number in range(row_count):
                selected[row_number * column_count + item.intermediate_index] = True
    return tuple(selected)


def find_parameter[Descriptor: ParameterDescriptor](
    plan: Iterable[Descriptor],
    role: str,
    block_number: int,
) -> tuple[int, Descriptor]:
    """Find one exact reset-bearing graph descriptor."""

    for parameter_index, descriptor in enumerate(plan):
        if descriptor.graph_role == role and descriptor.block_ordinal == block_number:
            return parameter_index, descriptor
    raise completed_reset_failure(
        CompletedResetValidationRule.SELECTED_PARAMETER_MATERIAL,
        "reset event names a parameter slice outside the graph plan",
    )


def expected_representation(
    optimizer_variant_id: str,
    descriptor: ParameterDescriptor,
) -> str:
    """Return the OPT-STATE representation required for one parameter moment."""

    uses_q8 = eligible_blockwise_q8(
        OptimizerVariant(optimizer_variant_id).uses_blockwise_q8(), descriptor
    )
    return BLOCKWISE_Q8_REPRESENTATION if uses_q8 else BINARY32_REPRESENTATION


def expected_cohort_count(configuration: ModelConfiguration) -> int:
    """Derive the complete OPT-AGE-001 cohort-vector extent."""

    # Runtime_query: the host's maximum byte extent divided by the exact FP32
    # word width; a smaller host limit refuses an unrepresentable cohort vector.
    return cohort_product_count(configuration, sys.maxsize // struct.calcsize("<f"))


__all__ = ["intermediate_cohort_ordinal"]
