"""Private fixed-profile graph evidence; not canonical generation or an installed tolerance."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ...configuration import ConfigurationRecord, configuration_sha256, serialize_configuration
from ...data_type import Float64Tensor, FloatTensor, Target, immutable_float64_tensor
from ...diagnostics.norm2 import scaled_rms_norm
from ...diagnostics.tolerance_asset_records import ComparisonToleranceAsset
from ...diagnostics.tolerance_asset_validation import _validate_comparison_gate
from ...diagnostics.tolerance_comparison import (
    NumericComparisonDiagnostic,
    _decode_graph_tensor,
    _tensor_contract_problem,
    numeric_comparison_diagnostic,
)
from ...diagnostics.tolerance_elementwise import elementwise_allowance_limit
from ...engine.activation_cache import require_batch_identity
from ...engine.inference import (
    CachedForwardRequest,
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    ForwardResult,
    _evaluate_forward,
    _prepare_forward,
    forward,
)
from ...engine.training import BackwardRequest, BackwardResult, backward
from ...errors import CanonicalReferenceError
from ...kernels.operators import NumericContext
from ...kernels.tolerance_arithmetic import (
    TOLERANCE_PROFILES,
    ToleranceProfile,
    require_tolerance_profile,
)
from ...tensorpack import TensorRecord
from ..artifacts.phase_artifacts import (
    ScenVariantId,
    backward_phase_records,
    forward_phase_records,
    scen_backward_comparison_sites,
    scen_forward_comparison_sites,
)

type ToleranceStorageDtype = Literal["fp32", "bf16"]


@dataclass(frozen=True, slots=True)
class VariantTensorDistance:
    """Raw descriptive distance for one fixed recipe and joined tensor role."""

    profile: ToleranceProfile
    rms: float
    maximum: float
    coordinate: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ProposedTensorAllowance:
    """Uninstalled fixed-set d/E_inf/L; not a generation tolerance asset."""

    shape: tuple[int, ...]
    storage_dtype: ToleranceStorageDtype
    distances: tuple[VariantTensorDistance, ...]
    maximizing_profile: ToleranceProfile
    maximum_rms_error: float
    maximum_store_error: float
    floor: float
    limit: float


@dataclass(frozen=True, slots=True)
class ProposedComparisonBinding:
    """Bind a role to its existing unchanged discrete rails and actual stored words."""

    comparison_id: str
    asset: ComparisonToleranceAsset | None = None
    center_codes: NDArray[np.uint16] | None = None
    candidate_codes: NDArray[np.uint16] | None = None
    permitted_count: int | None = None


@dataclass(frozen=True, slots=True)
class ProposedBfloat16Count:
    """Existing fixed-profile count derivation, not control qualification or admission."""

    comparison_id: str
    shape: tuple[int, ...]
    variant_mismatch_counts: tuple[int, ...]
    revision_one_permitted_count: int
    empirical_permitted_count: int
    permitted_count: int


def proposed_bfloat16_count(
    asset: ComparisonToleranceAsset,
    center_codes: NDArray[np.uint16],
    variants: Mapping[ToleranceProfile, NDArray[np.uint16]],
) -> ProposedBfloat16Count:
    """Retain the existing TOL count procedure, including every stored-word difference.

    Original analytic refusal, two-ULP rails and exemptions remain unchanged; independent
    full-store truncation discrimination is a separate required observation.
    """
    if (
        asset.numeric_mode != "bf16"
        or asset.bfloat16_discrete_gate is None
        or tuple(variants) != TOLERANCE_PROFILES
    ):
        raise CanonicalReferenceError("BF16 count requires its owning asset and fixed ordered set")
    _validate_comparison_gate(asset)
    for codes in (center_codes, *variants.values()):
        if _tensor_contract_problem(codes, asset, "retained words") is not None:
            raise CanonicalReferenceError("BF16 count stored words violate the owning role")
        decoded, _ = _decode_graph_tensor(codes, asset)
        if not bool(np.isfinite(decoded).all()):
            raise CanonicalReferenceError("BF16 count requires finite stored words")
    counts = tuple(
        int(np.count_nonzero(variants[profile] != center_codes)) for profile in TOLERANCE_PROFILES
    )
    # Keep the existing producer's binary64 multiplication and ceil, without a clamp.
    empirical = ceil(1.10 * max(counts))
    original = asset.bfloat16_discrete_gate.permitted_count
    return ProposedBfloat16Count(
        asset.comparison_id, asset.shape, counts, original, empirical, max(original, empirical)
    )


def _require_discrete_binding(
    binding: ProposedComparisonBinding,
    values: tuple[Float64Tensor, Float64Tensor],
    allowance: ProposedTensorAllowance,
) -> None:
    if allowance.storage_dtype == "fp32":
        if binding.center_codes is not None or binding.candidate_codes is not None:
            raise CanonicalReferenceError("FP32 comparison cannot carry BF16 code tensors")
        return
    asset = binding.asset
    if (
        asset is None
        or asset.numeric_mode != "bf16"
        or asset.shape != allowance.shape
        or asset.comparison_id != binding.comparison_id
        or asset.bfloat16_discrete_gate is None
    ):
        raise CanonicalReferenceError(
            "BF16 comparison requires its unchanged owning discrete asset"
        )
    for role, codes, expected in zip(
        ("center", "candidate"),
        (binding.center_codes, binding.candidate_codes),
        values,
        strict=True,
    ):
        if _tensor_contract_problem(codes, asset, role) is not None:
            raise CanonicalReferenceError("BF16 comparison stored words violate its owning role")
        decoded, _ = _decode_graph_tensor(codes, asset)
        if not np.array_equal(decoded, expected):
            raise CanonicalReferenceError(
                "BF16 comparison values do not decode from its stored words"
            )


def proposed_tensor_allowance(
    center: Float64Tensor,
    variants: Mapping[ToleranceProfile, Float64Tensor],
    storage_dtype: ToleranceStorageDtype,
) -> ProposedTensorAllowance:
    """Freeze all three distances before reading any candidate/control outcome."""
    if tuple(variants) != TOLERANCE_PROFILES or storage_dtype not in ("fp32", "bf16"):
        raise CanonicalReferenceError("tolerance allowance requires the frozen ordered set/storage")
    center_norm = scaled_rms_norm(center, "fixed-profile same-store H")
    distances: list[VariantTensorDistance] = []
    for profile in TOLERANCE_PROFILES:
        value = variants[profile]
        if value.shape != center.shape:
            raise CanonicalReferenceError(
                "fixed-profile variant shape/dtype differs from its H role"
            )
        error = immutable_float64_tensor(value - center)
        rms = scaled_rms_norm(error, "fixed-profile variant minus H")
        flat_index = int(np.argmax(np.abs(error)))
        coordinate = tuple(int(index) for index in np.unravel_index(flat_index, center.shape))
        distances.append(
            VariantTensorDistance(profile, rms, float(np.abs(error).flat[flat_index]), coordinate)
        )
    maximizing = max(distances, key=lambda row: row.rms)
    maximum = max(row.maximum for row in distances)
    floor = (1.3e-6 if storage_dtype == "fp32" else 1.6e-2) * center_norm
    limit = max(1.10 * maximizing.rms, floor)
    return ProposedTensorAllowance(
        center.shape,
        storage_dtype,
        tuple(distances),
        maximizing.profile,
        maximizing.rms,
        maximum,
        floor,
        limit,
    )


def compare_proposed_tensor(
    canonical: Float64Tensor,
    center: Float64Tensor,
    candidate: Float64Tensor,
    allowance: ProposedTensorAllowance,
    binding: ProposedComparisonBinding,
) -> NumericComparisonDiagnostic:
    """Call the existing frozen RMS comparator, preserving its center/zero/exact laws."""
    if not all(value.shape == allowance.shape for value in (canonical, center, candidate)):
        raise CanonicalReferenceError(
            "fixed-profile candidate role shape differs from frozen allowance"
        )
    _require_discrete_binding(binding, (center, candidate), allowance)
    return numeric_comparison_diagnostic(
        comparison_id=binding.comparison_id,
        golden=center,
        candidate=candidate,
        absolute_limit=allowance.limit,
        relative_accumulation_limit=None,
        max_abs_limit=elementwise_allowance_limit(
            center, allowance.maximum_store_error, allowance.storage_dtype
        ),
        _empirical_rms=True,
        _canonical_values=canonical,
        golden_bf16_codes=binding.center_codes,
        candidate_bf16_codes=binding.candidate_codes,
        comparison_asset=binding.asset,
        _empirical_permitted_count=binding.permitted_count,
    )


@dataclass(frozen=True, slots=True)
class ToleranceEvaluationSelection:
    """The closed private recipe and existing graph/cache identity bindings."""

    profile: ToleranceProfile
    batch_identity: str
    capture_numeric_trace: bool = True

    def __post_init__(self) -> None:
        require_tolerance_profile(self.profile)
        require_batch_identity(self.batch_identity)
        if type(self.capture_numeric_trace) is not bool:
            raise CanonicalReferenceError("tolerance trace selection must be boolean")


@dataclass(frozen=True, slots=True)
class ToleranceGraphEvaluation:
    """Own a variant's actual forward cache and one consumed reverse evaluation."""

    profile: ToleranceProfile | None
    forward: ForwardResult
    backward: BackwardResult


def tolerance_graph_records(
    configuration: ConfigurationRecord,
    graph: ToleranceGraphEvaluation,
    *,
    variant_id: ScenVariantId | None = None,
) -> tuple[TensorRecord, ...]:
    """Map the baseline or own-cache recipe through the existing closed SCEN owners."""
    model = configuration.model_configuration
    workload = configuration.workload_configuration
    if workload is None:
        raise CanonicalReferenceError(
            "fixed-profile graph record scope requires a saved loss workload"
        )
    if variant_id is None and workload.loss_identity != "mean_squared_error":
        raise CanonicalReferenceError(
            "fixed-profile CE records require the authenticated case variant"
        )
    variant: ScenVariantId = (
        variant_id
        if variant_id is not None
        else ("benign_mse_output_bias" if model.output_bias else "adamw32_mse_biasless")
    )
    forward_sites = scen_forward_comparison_sites(model, workload, variant)
    backward_sites = scen_backward_comparison_sites(model, workload, variant)
    forward_records = forward_phase_records(
        model, workload, graph.forward, variant_id=variant, comparison_sites=forward_sites
    )
    backward_records = backward_phase_records(
        model, workload, graph.backward, variant_id=variant, comparison_sites=backward_sites
    )
    return (*forward_records.stored, *backward_records.stored)


def evaluate_reference_baseline(
    configuration: ConfigurationRecord,
    parameters: Mapping[str, FloatTensor],
    input_tensor: FloatTensor,
    target: Target,
    batch_identity: str,
) -> ToleranceGraphEvaluation:
    """Call the unchanged ordinary wide graph once before any private variant generation."""
    execution = configuration.execution_configuration
    workload = configuration.workload_configuration
    mode = execution.storage_dtype
    if (
        workload is None
        or mode not in ("bf16", "fp32")
        or execution.compute_dtype != mode
        or execution.master_dtype != "fp32"
    ):
        raise CanonicalReferenceError(
            "fixed-profile baseline requires an explicit BF16 or FP32 loss workload"
        )
    configuration_payload = serialize_configuration(configuration)
    digest = configuration_sha256(configuration_payload)
    retained = forward(
        configuration.model_configuration,
        workload,
        parameters,
        input_tensor,
        CachedForwardRequest(batch_identity, digest, ForwardNumericRequest(mode, True)),
    )
    result = backward(
        configuration.model_configuration,
        workload,
        parameters,
        retained,
        BackwardRequest(target, digest),
    )
    return ToleranceGraphEvaluation(None, retained, result)


def evaluate_tolerance_variant(
    configuration: ConfigurationRecord,
    parameters: Mapping[str, FloatTensor],
    input_tensor: FloatTensor,
    target: Target,
    selection: ToleranceEvaluationSelection,
) -> ToleranceGraphEvaluation:
    """Reuse the graph once with its own cache; never change an ordinary request recipe."""
    execution = configuration.execution_configuration
    workload = configuration.workload_configuration
    mode = execution.storage_dtype
    if (
        mode not in ("bf16", "fp32")
        or execution.compute_dtype != mode
        or execution.master_dtype != "fp32"
        or workload is None
        or workload.loss_identity is None
    ):
        raise CanonicalReferenceError(
            "tolerance graph requires an explicit BF16 or FP32 loss workload"
        )
    configuration_payload = serialize_configuration(configuration)
    digest = configuration_sha256(configuration_payload)
    request = ForwardEvaluationRequest(
        selection.batch_identity,
        digest,
        ForwardNumericRequest(mode, selection.capture_numeric_trace),
        True,
    )
    prepared = _prepare_forward(
        configuration.model_configuration, workload, parameters, input_tensor, request
    )
    numeric = NumericContext(mode, prepared.execution.numeric.recorder, selection.profile)
    prepared = replace(prepared, execution=replace(prepared.execution, numeric=numeric))
    evaluation = _evaluate_forward(configuration.model_configuration, prepared)
    if evaluation.cached_result is None:
        raise AssertionError("tolerance forward omitted its own reverse cache")
    retained = evaluation.cached_result
    result = backward(
        configuration.model_configuration,
        workload,
        parameters,
        retained,
        BackwardRequest(target, digest),
    )
    return ToleranceGraphEvaluation(selection.profile, retained, result)
