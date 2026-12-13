"""Optimizer-owned TensorPack record mapping for complete state snapshots."""

from collections.abc import Mapping, Sequence
from math import prod
from types import MappingProxyType
from typing import cast

import numpy as np

from ...configuration import OptimizerVariant
from ...configuration.optimizer import _is_muon_variant
from ...data_type import FloatTensor
from ...errors import CanonicalReferenceError
from ...tensorpack import TensorDType, TensorRecord
from ..cohorts import cohort_count, muon_cohort_ordinals
from ..muon.payload import MuonHybridPayload
from ..muon.state_tensors import (
    muon_parameter_layout,
    muon_payload_from_tensors,
    muon_payload_tensors,
)
from ..ports import (
    OptimizerParameterPlan,
    OptimizerParameterSpec,
    optimizer_parameter_specifications,
)
from ..update.core import (
    OptimizerState,
    UpdateCohortAgeState,
    _snapshot_optimizer_state,
    _snapshot_update_cohort_age_state,
)
from ..update.core import OptimizerStepResult as _OptimizerStepResult
from .codec import BlockwiseMomentEncoding, MomentKind, optimizer_storage_eligibility
from .storage import (
    AdamW32Payload,
    HybridBlockwiseAdamW8bitPayload,
    OptimizerPayload,
    StoredMoment,
    authenticate_optimizer_payload,
)

_UINT64_MAXIMUM = (1 << 64) - 1

OptimizerStepResult = _OptimizerStepResult  # DTO re-export only; no copied definition or behavior.

type _StateLayoutEntry = tuple[str, TensorDType, tuple[int, ...]]


def _variant(value: object) -> OptimizerVariant:
    if type(value) is not str or value not in (
        "adamw32",
        "hybrid_blockwise_adamw8bit",
        "muon_hybrid32",
        "muon_hybrid_blockwise8bit",
    ):
        raise CanonicalReferenceError("optimizer_variant is outside OPT-STATE-001")
    return cast(OptimizerVariant, value)


def readonly_tensor(value: np.ndarray, dtype: np.dtype[np.generic]) -> np.ndarray:
    """Snapshot a contiguous tensor into immutable storage of the requested dtype."""
    captured = np.asarray(value, dtype=dtype, order="C")
    return np.frombuffer(captured.tobytes(order="C"), dtype=dtype).reshape(captured.shape)


def tensor_record(
    name: str, value: np.ndarray, dtype: TensorDType, shape: tuple[int, ...]
) -> TensorRecord:
    """Encode one shape-checked finite FP32 or unsigned-integer semantic tensor."""
    if not isinstance(value, np.ndarray) or value.shape != shape:
        raise CanonicalReferenceError(f"{name} must be a NumPy tensor with shape {shape}")
    if dtype is TensorDType.FP32:
        if value.dtype != np.dtype(np.float32) or not bool(np.isfinite(value).all()):
            raise CanonicalReferenceError(f"{name} must contain finite fp32 values")
        payload = value.astype("<f4", copy=False).tobytes(order="C")
    elif dtype is TensorDType.UINT8:
        if value.dtype != np.dtype(np.uint8):
            raise CanonicalReferenceError(f"{name} must contain uint8 values")
        payload = value.tobytes(order="C")
    elif dtype is TensorDType.UINT64:
        if value.dtype != np.dtype(np.uint64):
            raise CanonicalReferenceError(f"{name} must contain uint64 values")
        payload = value.astype("<u8", copy=False).tobytes(order="C")
    else:
        raise CanonicalReferenceError("unsupported optimizer-state TensorPack dtype")
    return TensorRecord(name=name, dtype=dtype, shape=shape, payload=payload)


def tensor_array(
    record: TensorRecord,
    dtype: TensorDType,
    shape: tuple[int, ...],
    *,
    unsupported_dtype_message: str = "unsupported optimizer-state TensorPack dtype",
) -> np.ndarray:
    """Decode one shape-checked finite FP32 or unsigned-integer TensorPack record."""
    if record.dtype is not dtype or record.shape != shape:
        raise CanonicalReferenceError(f"{record.name} has the wrong TensorPack dtype or shape")
    if dtype is TensorDType.FP32:
        value = readonly_tensor(
            np.frombuffer(record.payload, dtype="<f4").reshape(shape), np.dtype(np.float32)
        )
    elif dtype is TensorDType.UINT8:
        value = readonly_tensor(
            np.frombuffer(record.payload, dtype=np.uint8).reshape(shape), np.dtype(np.uint8)
        )
    elif dtype is TensorDType.UINT64:
        value = readonly_tensor(
            np.frombuffer(record.payload, dtype="<u8").reshape(shape), np.dtype(np.uint64)
        )
    else:
        raise CanonicalReferenceError(unsupported_dtype_message)
    if dtype is TensorDType.FP32 and not bool(np.isfinite(value).all()):
        raise CanonicalReferenceError(f"{record.name} contains a non-finite value")
    return value


def _parameter_state_layout_entries(
    specification: OptimizerParameterSpec, optimizer_variant: OptimizerVariant
) -> tuple[_StateLayoutEntry, ...]:
    if type(specification) is not OptimizerParameterSpec:
        raise CanonicalReferenceError("optimizer parameter specification has the wrong type")
    if _is_muon_variant(optimizer_variant):
        return muon_parameter_layout(specification, optimizer_variant)
    entries: list[_StateLayoutEntry] = []
    for moment_name in ("first_moment", "second_moment"):
        prefix = f"{specification.name}.{moment_name}"
        if optimizer_storage_eligibility(optimizer_variant, specification) == (
            "blockwise_q8_moment"
        ):
            entries.append((f"{prefix}.moment_code", TensorDType.UINT8, specification.shape))
            entries.append(
                (
                    f"{prefix}.moment_scale",
                    TensorDType.FP32,
                    ((prod(specification.shape) + 255) // 256,),
                )
            )
        else:
            entries.append((prefix, TensorDType.FP32, specification.shape))
    return tuple(entries)


def _age_state_layout_entries(
    parameter_plan: OptimizerParameterPlan,
) -> tuple[_StateLayoutEntry, ...]:
    product_shape = (cohort_count(parameter_plan),)
    return (
        ("optimizer_state.first_beta_product", TensorDType.FP32, product_shape),
        ("optimizer_state.second_beta_product", TensorDType.FP32, product_shape),
        ("optimizer_state.update_count", TensorDType.UINT64, ()),
    )


def optimizer_state_layout(
    parameter_plan: OptimizerParameterPlan, optimizer_variant: OptimizerVariant
) -> dict[str, tuple[TensorDType, tuple[int, ...]]]:
    """Return the exact ordered semantic record layout for one closed variant."""

    checked_variant = _variant(optimizer_variant)
    layout: dict[str, tuple[TensorDType, tuple[int, ...]]] = {}
    for specification in optimizer_parameter_specifications(parameter_plan):
        for name, tensor_dtype, shape in _parameter_state_layout_entries(
            specification, checked_variant
        ):
            layout[name] = (tensor_dtype, shape)
    for name, tensor_dtype, shape in _age_state_layout_entries(parameter_plan):
        layout[name] = (tensor_dtype, shape)
    return layout


def _validated_ages(
    parameter_plan: OptimizerParameterPlan,
    ages: UpdateCohortAgeState,
    variant: OptimizerVariant,
) -> UpdateCohortAgeState:
    ages = _snapshot_update_cohort_age_state(ages)
    expected_shape = (cohort_count(parameter_plan),)
    snapshots: list[FloatTensor] = []
    for name, product in (
        ("optimizer_state.first_beta_product", ages.first_beta_product),
        ("optimizer_state.second_beta_product", ages.second_beta_product),
    ):
        if not isinstance(product, np.ndarray) or product.shape != expected_shape:
            raise CanonicalReferenceError(
                f"{name} must be a NumPy tensor with shape {expected_shape}"
            )
        if product.dtype != np.dtype(np.float32):
            raise CanonicalReferenceError(f"{name} must contain finite fp32 values")
        snapshot = cast(FloatTensor, readonly_tensor(product, np.dtype(np.float32)))
        tensor_record(name, snapshot, TensorDType.FP32, expected_shape)
        if bool(((snapshot < np.float32(0.0)) | (snapshot > np.float32(1.0))).any()):
            raise CanonicalReferenceError(f"{name} entries must be in [0,1]")
        if bool(((snapshot == np.float32(0.0)) & np.signbit(snapshot)).any()):
            raise CanonicalReferenceError(f"{name} must use positive zero")
        if _is_muon_variant(variant) and not bool(
            (snapshot[list(muon_cohort_ordinals(parameter_plan))] == np.float32(1.0)).all()
        ):
            raise CanonicalReferenceError("Muon cohort products must be exactly positive one")
        snapshots.append(snapshot)
    if type(ages.update_count) is not int or not 0 <= ages.update_count <= _UINT64_MAXIMUM:
        raise CanonicalReferenceError("optimizer_state.update_count must fit uint64")
    return UpdateCohortAgeState(
        first_beta_product=snapshots[0],
        second_beta_product=snapshots[1],
        update_count=ages.update_count,
    )


def optimizer_state_records(
    parameter_plan: OptimizerParameterPlan, state: OptimizerState
) -> tuple[TensorRecord, ...]:
    """Map one complete state to canonical semantic TensorPack records."""

    _variant_value, layout, tensors = _optimizer_state_tensor_mapping(parameter_plan, state)
    return tuple(tensor_record(name, tensors[name], *layout[name]) for name in layout)


def _optimizer_state_tensor_mapping(
    parameter_plan: OptimizerParameterPlan, state: OptimizerState
) -> tuple[
    OptimizerVariant,
    Mapping[str, tuple[TensorDType, tuple[int, ...]]],
    Mapping[str, np.ndarray],
]:
    """Authenticate state and expose its semantic tensors without serializing payloads."""

    state = _snapshot_optimizer_state(state)
    variant = _variant(state.optimizer_variant)
    authenticated_payload = authenticate_optimizer_payload(
        parameter_plan=parameter_plan,
        optimizer_variant=variant,
        payload=state.payload,
    )
    stored_payload = authenticated_payload.stored_payload
    tensors: dict[str, np.ndarray] = {}
    layout = optimizer_state_layout(parameter_plan, variant)
    specifications: Sequence[OptimizerParameterSpec]
    if _is_muon_variant(variant):
        if type(stored_payload) is not MuonHybridPayload:
            raise CanonicalReferenceError("Muon state lost its exact tagged payload")
        tensors.update(muon_payload_tensors(parameter_plan, variant, stored_payload))
        specifications = ()
    else:
        specifications = optimizer_parameter_specifications(parameter_plan)
    for specification in specifications:
        for moment_name, stored, logical in (
            (
                "first_moment",
                stored_payload.first_moment[specification.name],
                authenticated_payload.first_moment[specification.name],
            ),
            (
                "second_moment",
                stored_payload.second_moment[specification.name],
                authenticated_payload.second_moment[specification.name],
            ),
        ):
            prefix = f"{specification.name}.{moment_name}"
            if optimizer_storage_eligibility(variant, specification) == "blockwise_q8_moment":
                encoding = cast(BlockwiseMomentEncoding, stored)
                tensors[f"{prefix}.moment_code"] = encoding.moment_code
                tensors[f"{prefix}.moment_scale"] = encoding.moment_scale
            else:
                tensors[prefix] = logical
    ages = _validated_ages(parameter_plan, state.cohort_ages, variant)
    tensors["optimizer_state.first_beta_product"] = ages.first_beta_product
    tensors["optimizer_state.second_beta_product"] = ages.second_beta_product
    tensors["optimizer_state.update_count"] = np.asarray(ages.update_count, dtype=np.uint64)
    return variant, MappingProxyType(layout), MappingProxyType(tensors)


def _records_by_name(
    records: tuple[TensorRecord, ...], expected_names: tuple[str, ...]
) -> Mapping[str, TensorRecord]:
    expected = tuple(sorted(expected_names, key=lambda name: name.encode("utf-8")))
    if (
        type(records) is not tuple
        or not all(type(record) is TensorRecord for record in records)
        or tuple(record.name for record in records) != expected
    ):
        raise CanonicalReferenceError(
            "optimizer state TensorPack inventory is incomplete or unexpected"
        )
    return MappingProxyType({record.name: record for record in records})


def _validate_tensors(
    parameter_plan: OptimizerParameterPlan,
    variant: OptimizerVariant,
    tensors: Mapping[str, np.ndarray],
) -> None:
    specifications: Sequence[OptimizerParameterSpec]
    if _is_muon_variant(variant):
        muon_payload_from_tensors(parameter_plan, variant, tensors)
        specifications = ()
    else:
        specifications = optimizer_parameter_specifications(parameter_plan)
    for specification in specifications:
        second_name = f"{specification.name}.second_moment"
        if optimizer_storage_eligibility(variant, specification) == "blockwise_q8_moment":
            for moment_name, kind in (
                ("first_moment", "signed_first_moment"),
                ("second_moment", "unsigned_second_moment"),
            ):
                prefix = f"{specification.name}.{moment_name}"
                BlockwiseMomentEncoding(
                    kind=cast(MomentKind, kind),
                    moment_code=tensors[f"{prefix}.moment_code"],
                    moment_scale=cast(FloatTensor, tensors[f"{prefix}.moment_scale"]),
                )
        elif bool((tensors[second_name] < np.float32(0.0)).any()):
            raise CanonicalReferenceError(f"{second_name} entries must be nonnegative")
    for name in (
        "optimizer_state.first_beta_product",
        "optimizer_state.second_beta_product",
    ):
        product = tensors[name]
        outside = (product < np.float32(0.0)) | (product > np.float32(1.0))
        if bool(outside.any()) or bool(((product == np.float32(0.0)) & np.signbit(product)).any()):
            raise CanonicalReferenceError(f"{name} entries must be positive-zero values in [0,1]")
        if _is_muon_variant(variant) and not bool(
            (product[list(muon_cohort_ordinals(parameter_plan))] == np.float32(1.0)).all()
        ):
            raise CanonicalReferenceError("Muon cohort products must be exactly positive one")


def optimizer_state_tensors_from_records(
    parameter_plan: OptimizerParameterPlan,
    records: tuple[TensorRecord, ...],
    *,
    optimizer_variant: OptimizerVariant,
) -> Mapping[str, np.ndarray]:
    """Decode and validate one complete optimizer-state tensor inventory."""

    variant = _variant(optimizer_variant)
    layout = optimizer_state_layout(parameter_plan, variant)
    by_name = _records_by_name(records, tuple(layout))
    tensors = MappingProxyType(
        {
            name: tensor_array(by_name[name], tensor_dtype, shape)
            for name, (tensor_dtype, shape) in layout.items()
        }
    )
    _validate_tensors(parameter_plan, variant, tensors)
    return tensors


def optimizer_state_from_records(
    parameter_plan: OptimizerParameterPlan,
    records: tuple[TensorRecord, ...],
    *,
    optimizer_variant: OptimizerVariant,
    parameter_generation_id: str,
) -> OptimizerState:
    """Build one private complete state from strict decoded semantic records."""

    variant = _variant(optimizer_variant)
    tensors = optimizer_state_tensors_from_records(
        parameter_plan,
        records,
        optimizer_variant=variant,
    )
    return optimizer_state_from_tensors(
        parameter_plan,
        tensors,
        optimizer_variant=variant,
        parameter_generation_id=parameter_generation_id,
    )


def optimizer_state_from_tensors(
    parameter_plan: OptimizerParameterPlan,
    tensors: Mapping[str, np.ndarray],
    *,
    optimizer_variant: OptimizerVariant,
    parameter_generation_id: str,
) -> OptimizerState:
    """Build one private complete state from an already-decoded exact tensor inventory."""

    variant = _variant(optimizer_variant)
    layout = optimizer_state_layout(parameter_plan, variant)
    if tuple(tensors) != tuple(layout):
        raise CanonicalReferenceError(
            "optimizer state TensorPack inventory is incomplete or unexpected"
        )
    _validate_tensors(parameter_plan, variant, tensors)
    payload: OptimizerPayload
    if _is_muon_variant(variant):
        payload = muon_payload_from_tensors(parameter_plan, variant, tensors)
    else:
        payload = _adamw_payload_from_tensors(parameter_plan, variant, tensors)
    update_count_tensor = tensors["optimizer_state.update_count"]
    return OptimizerState(
        optimizer_variant=variant,
        payload=payload,
        cohort_ages=UpdateCohortAgeState(
            first_beta_product=cast(FloatTensor, tensors["optimizer_state.first_beta_product"]),
            second_beta_product=cast(FloatTensor, tensors["optimizer_state.second_beta_product"]),
            update_count=int(update_count_tensor.item()),
        ),
        parameter_generation_id=parameter_generation_id,
    )


def _adamw_payload_from_tensors(
    parameter_plan: OptimizerParameterPlan,
    variant: OptimizerVariant,
    tensors: Mapping[str, np.ndarray],
) -> OptimizerPayload:
    first: dict[str, StoredMoment] = {}
    second: dict[str, StoredMoment] = {}
    for specification in optimizer_parameter_specifications(parameter_plan):
        for moment_name, target, kind in (
            ("first_moment", first, "signed_first_moment"),
            ("second_moment", second, "unsigned_second_moment"),
        ):
            prefix = f"{specification.name}.{moment_name}"
            if optimizer_storage_eligibility(variant, specification) == "blockwise_q8_moment":
                target[specification.name] = BlockwiseMomentEncoding(
                    kind=cast(MomentKind, kind),
                    moment_code=tensors[f"{prefix}.moment_code"],
                    moment_scale=cast(FloatTensor, tensors[f"{prefix}.moment_scale"]),
                )
            else:
                target[specification.name] = cast(FloatTensor, tensors[prefix])
    payload: OptimizerPayload
    if variant == "adamw32":
        payload = AdamW32Payload(
            first_moment=cast(Mapping[str, FloatTensor], MappingProxyType(first)),
            second_moment=cast(Mapping[str, FloatTensor], MappingProxyType(second)),
        )
    else:
        payload = HybridBlockwiseAdamW8bitPayload(
            first_moment=MappingProxyType(first),
            second_moment=MappingProxyType(second),
        )
    return payload
