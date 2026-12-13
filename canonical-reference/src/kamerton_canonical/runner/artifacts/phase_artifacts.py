"""Map SCEN-001 graph phase outputs to exact TensorPack records.

The mapper is intentionally memory-only.  Suite generation owns artifact paths and persistence;
this module owns only the closed comparison-site inventory and its typed tensor payloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, cast, final

import numpy as np

from ...configuration import LossIdentity, ModelConfiguration, WorkloadConfiguration
from ...data_type import Float64Tensor, FloatTensor, NumericMode, require_numeric_mode
from ...diagnostics.tolerance_comparison_identity import phase_comparison_id
from ...engine import block_prefix, parameter_specs, validate_parameters
from ...engine.activation_cache import validate_activation_record
from ...engine.inference import ForwardResult
from ...engine.training import BackwardResult
from ...errors import CanonicalReferenceError
from ...kernels.numeric_trace import NumericTrace, StoreTrace
from ...tensorpack import TensorDType, TensorRecord

type ScenVariantId = Literal[
    "benign_mse_output_bias",
    "benign_cross_entropy_biasless",
    "adversarial_cross_entropy_biasless_single_apply",
    "adamw32_mse_biasless",
    "adamw32_cross_entropy_output_bias",
    "hybrid_cross_entropy_output_bias",
]

# Only the unpaired AdamW32 MSE scenario compares the first, middle and last residual blocks.
_SCEN_STANDARD_BLOCK_COUNT: Final = 2
_SCEN_INTERIOR_BLOCK_COUNT: Final = 3


@final
@dataclass(frozen=True, slots=True)
class PhaseTensorRecords:
    """Pair stored comparison records with same-name binary64 pre-round companions."""

    stored: tuple[TensorRecord, ...]
    pre_round_companions: tuple[TensorRecord, ...]

    def __post_init__(self) -> None:
        if not self.stored or len(self.stored) != len(self.pre_round_companions):
            raise CanonicalReferenceError(
                "phase records need one pre-round companion per stored value"
            )
        stored_names = tuple(record.name for record in self.stored)
        companion_names = tuple(record.name for record in self.pre_round_companions)
        if stored_names != companion_names or len(set(stored_names)) != len(stored_names):
            raise CanonicalReferenceError("phase record names must be unique and pair exactly")
        for stored, companion in zip(self.stored, self.pre_round_companions, strict=True):
            if stored.dtype is TensorDType.FP64 or companion.dtype is not TensorDType.FP64:
                raise CanonicalReferenceError("only pre-round companions may use binary64")
            if stored.shape != companion.shape:
                raise CanonicalReferenceError("stored and pre-round companion shapes must match")


@dataclass(frozen=True, slots=True)
class _VariantContract:
    loss: LossIdentity
    output_bias: bool
    adversarial: bool
    block_count: int


def _variant_contract(variant_id: str) -> _VariantContract:
    match variant_id:
        case "benign_mse_output_bias":
            return _VariantContract(
                loss="mean_squared_error",
                output_bias=True,
                adversarial=False,
                block_count=_SCEN_STANDARD_BLOCK_COUNT,
            )
        case "benign_cross_entropy_biasless":
            return _VariantContract(
                loss="softmax_cross_entropy",
                output_bias=False,
                adversarial=False,
                block_count=_SCEN_STANDARD_BLOCK_COUNT,
            )
        case "adversarial_cross_entropy_biasless_single_apply":
            return _VariantContract(
                loss="softmax_cross_entropy",
                output_bias=False,
                adversarial=True,
                block_count=_SCEN_STANDARD_BLOCK_COUNT,
            )
        case "adamw32_mse_biasless":
            return _VariantContract(
                loss="mean_squared_error",
                output_bias=False,
                adversarial=False,
                block_count=_SCEN_INTERIOR_BLOCK_COUNT,
            )
        case "adamw32_cross_entropy_output_bias" | "hybrid_cross_entropy_output_bias":
            return _VariantContract(
                loss="softmax_cross_entropy",
                output_bias=True,
                adversarial=False,
                block_count=_SCEN_STANDARD_BLOCK_COUNT,
            )
        case _:
            raise CanonicalReferenceError(
                "variant_id is outside the SCEN-001 golden-bearing roster"
            )


def _validate_variant(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    variant_id: str,
) -> bool:
    if type(configuration) is not ModelConfiguration:
        raise CanonicalReferenceError("configuration must be an exact ModelConfiguration")
    contract = _variant_contract(variant_id)
    if (
        workload_configuration.loss_identity != contract.loss
        or configuration.output_bias is not contract.output_bias
    ):
        raise CanonicalReferenceError(
            "variant_id disagrees with the graph loss or output-bias setting"
        )
    if configuration.block_count != contract.block_count:
        count = "three" if contract.block_count == _SCEN_INTERIOR_BLOCK_COUNT else "two"
        raise CanonicalReferenceError(
            f"SCEN-001 {variant_id} comparison manifests require {count} blocks"
        )
    return contract.adversarial


def scen_forward_comparison_sites(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    variant_id: ScenVariantId,
) -> tuple[str, ...]:
    """Return the exact selected forward-site manifest for one SCEN-001 variant."""

    adversarial = _validate_variant(configuration, workload_configuration, variant_id)
    output_site = (
        "prediction" if workload_configuration.loss_identity == "mean_squared_error" else "logits"
    )
    if not adversarial:
        return (
            *(
                f"{block_prefix(index)}.next_residual_stream"
                for index in range(configuration.block_count)
            ),
            output_site,
        )
    return (
        "blocks.00000000.normalized",
        "blocks.00000000.gate_projection",
        "blocks.00000000.next_residual_stream",
        "blocks.00000001.normalized",
        "blocks.00000001.gate_projection",
        "blocks.00000001.next_residual_stream",
        "final_normalization",
        output_site,
    )


def scen_backward_comparison_sites(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    variant_id: ScenVariantId,
) -> tuple[str, ...]:
    """Expand SCEN-001's complete-gradient phrase in GRAPH-001 canonical order."""

    _validate_variant(configuration, workload_configuration, variant_id)
    return (
        "loss",
        "input_gradient",
        *(spec.name for spec in parameter_specs(configuration)),
    )


def _store_index(trace: NumericTrace | None) -> dict[str, StoreTrace]:
    if type(trace) is not NumericTrace:
        raise CanonicalReferenceError("phase artifact generation requires a captured NumericTrace")
    stores: dict[str, StoreTrace] = {}
    for item in trace.stores:
        if type(item) is not StoreTrace or item.site in stores:
            raise CanonicalReferenceError("numeric trace store sites must be exact and unique")
        stores[item.site] = item
    return stores


def _require_manifest(
    observed: tuple[str, ...], expected: tuple[str, ...], phase_name: str
) -> None:
    if type(observed) is not tuple or observed != expected:
        raise CanonicalReferenceError(
            f"{phase_name} comparison-site manifest is incomplete or unknown"
        )


def _require_trace_store(
    stores: dict[str, StoreTrace], trace_site: str, value: FloatTensor, mode: NumericMode
) -> StoreTrace:
    try:
        traced = stores[trace_site]
    except KeyError as error:
        raise CanonicalReferenceError(
            f"numeric trace omits comparison store {trace_site}"
        ) from error
    if (
        traced.numeric_mode != mode
        or traced.stored.shape != value.shape
        or traced.stored.dtype != np.dtype(np.float32)
        or traced.stored.tobytes(order="C") != value.tobytes(order="C")
    ):
        raise CanonicalReferenceError(f"numeric trace disagrees with comparison store {trace_site}")
    return traced


def _stored_record(name: str, value: FloatTensor, mode: NumericMode) -> TensorRecord:
    if value.dtype != np.dtype(np.float32) or not bool(np.isfinite(value).all()):
        raise CanonicalReferenceError(f"comparison site {name} must contain finite binary32 values")
    binary32_payload = value.astype("<f4", copy=False).tobytes(order="C")
    if mode == "fp32":
        return TensorRecord(
            name=name, dtype=TensorDType.FP32, shape=value.shape, payload=binary32_payload
        )
    binary32_bits = np.frombuffer(binary32_payload, dtype="<u4")
    if bool((binary32_bits & np.uint32(0xFFFF)).any()):
        raise CanonicalReferenceError(f"comparison site {name} is not an exact bfloat16 store")
    bfloat16_payload = (binary32_bits >> np.uint32(16)).astype("<u2").tobytes(order="C")
    return TensorRecord(
        name=name, dtype=TensorDType.BF16, shape=value.shape, payload=bfloat16_payload
    )


def _pre_round_record(name: str, value: Float64Tensor) -> TensorRecord:
    if value.dtype != np.dtype(np.float64) or not bool(np.isfinite(value).all()):
        raise CanonicalReferenceError(
            f"pre-round companion {name} must contain finite binary64 values"
        )
    return TensorRecord(
        name=name,
        dtype=TensorDType.FP64,
        shape=value.shape,
        payload=value.astype("<f8", copy=False).tobytes(order="C"),
    )


def _paired_record(
    name: str,
    trace_site: str,
    value: FloatTensor,
    mode: NumericMode,
    stores: dict[str, StoreTrace],
) -> tuple[TensorRecord, TensorRecord]:
    traced = _require_trace_store(stores, trace_site, value, mode)
    return _stored_record(name, value, mode), _pre_round_record(name, traced.pre_round)


def _forward_values(result: ForwardResult) -> dict[str, tuple[FloatTensor, str]]:
    record = result.activation_record
    values: dict[str, tuple[FloatTensor, str]] = {}
    for block in record.blocks:
        prefix = block_prefix(block.block_number)
        values[f"{prefix}.normalized"] = (block.normalized, f"{prefix}.normalized")
        values[f"{prefix}.gate_projection"] = (
            block.gate_projection,
            f"{prefix}.gate_projection",
        )
        values[f"{prefix}.next_residual_stream"] = (
            block.next_residual_stream,
            f"{prefix}.next_residual_stream",
        )
    values["final_normalization"] = (record.final_normalized, "final_normalization")
    values["prediction"] = (record.output, phase_comparison_id("prediction", phase="forward"))
    values["logits"] = (record.output, phase_comparison_id("logits", phase="forward"))
    return values


def forward_phase_records(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    result: ForwardResult,
    *,
    variant_id: ScenVariantId,
    comparison_sites: tuple[str, ...],
) -> PhaseTensorRecords:
    """Map one exact SCEN-001 forward manifest without persisting an artifact."""

    expected_sites = scen_forward_comparison_sites(
        configuration, workload_configuration, variant_id
    )
    _require_manifest(comparison_sites, expected_sites, "forward")
    if type(result) is not ForwardResult:
        raise CanonicalReferenceError("result must be an exact ForwardResult")
    validate_activation_record(configuration, workload_configuration, result.activation_record)
    checked_mode = require_numeric_mode(result.numeric_mode)
    if checked_mode != result.activation_record.numeric_mode:
        raise CanonicalReferenceError(
            "forward result and activation record use different numeric modes"
        )
    if (
        result.capture_numeric_trace is not True
        or result.activation_record.capture_numeric_trace is not True
    ):
        raise CanonicalReferenceError("forward phase artifact generation requires trace capture")
    if (
        result.output.shape != result.activation_record.output.shape
        or result.output.dtype != np.dtype(np.float32)
        or result.output.tobytes(order="C") != result.activation_record.output.tobytes(order="C")
    ):
        raise CanonicalReferenceError(
            "forward result output disagrees with its sealed activation record"
        )
    stores = _store_index(result.numeric_trace)
    available = _forward_values(result)
    pairs: list[tuple[TensorRecord, TensorRecord]] = []
    for site in comparison_sites:
        try:
            value, trace_site = available[site]
        except KeyError as error:
            raise CanonicalReferenceError(f"unknown forward comparison site {site}") from error
        pairs.append(_paired_record(site, trace_site, value, checked_mode, stores))
    return PhaseTensorRecords(tuple(pair[0] for pair in pairs), tuple(pair[1] for pair in pairs))


def backward_phase_records(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    result: BackwardResult,
    *,
    variant_id: ScenVariantId,
    comparison_sites: tuple[str, ...],
) -> PhaseTensorRecords:
    """Map loss, input gradient, and every ordered parameter gradient for one phase."""

    expected_sites = scen_backward_comparison_sites(
        configuration, workload_configuration, variant_id
    )
    _require_manifest(comparison_sites, expected_sites, "backward")
    if type(result) is not BackwardResult:
        raise CanonicalReferenceError("result must be an exact BackwardResult")
    checked_mode = require_numeric_mode(result.numeric_mode)
    if result.capture_numeric_trace is not True:
        raise CanonicalReferenceError("backward phase artifact generation requires trace capture")
    validate_parameters(configuration, result.gradient_registry.entries)
    expected_input_shape = (workload_configuration.batch_size, configuration.input_width)
    if (
        result.input_gradient.dtype != np.dtype(np.float32)
        or result.input_gradient.shape != expected_input_shape
    ):
        raise CanonicalReferenceError("backward result input_gradient has the wrong dtype or shape")
    stores = _store_index(result.numeric_trace)
    loss_value = cast(FloatTensor, np.asarray(result.loss, dtype=np.float32))
    values: list[tuple[str, str, FloatTensor, NumericMode]] = [
        ("loss", phase_comparison_id("loss", phase="backward"), loss_value, "fp32"),
        (
            "input_gradient",
            phase_comparison_id("input_gradient", phase="backward"),
            result.input_gradient,
            checked_mode,
        ),
    ]
    values.extend(
        (
            name,
            phase_comparison_id(name, phase="backward"),
            result.gradient_registry.entries[name],
            "fp32",
        )
        for name in expected_sites[2:]
    )
    pairs = [
        _paired_record(name, trace_site, value, mode, stores)
        for name, trace_site, value, mode in values
    ]
    return PhaseTensorRecords(tuple(pair[0] for pair in pairs), tuple(pair[1] for pair in pairs))


__all__ = [
    "PhaseTensorRecords",
    "ScenVariantId",
    "backward_phase_records",
    "forward_phase_records",
    "scen_backward_comparison_sites",
    "scen_forward_comparison_sites",
]
