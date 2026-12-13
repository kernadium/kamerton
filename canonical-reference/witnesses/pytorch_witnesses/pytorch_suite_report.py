"""Verdict-free, suite-bound delta records emitted by the dual-resolution witness."""

from __future__ import annotations

import math
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast, final

import numpy as np
import rfc8785
from numpy.typing import NDArray

from witnesses.pytorch_witnesses.pytorch_environment import (
    PYTORCH_CPU_THREAD_PROFILE_ID,
    PYTORCH_ENVIRONMENT_ID,
    PYTORCH_INTER_OP_THREADS,
    PYTORCH_INTRA_OP_THREADS,
    PYTORCH_WHEEL_SHA256,
)
from witnesses.pytorch_witnesses.pytorch_graph import PYTORCH_GRAPH_WITNESS_ID
from witnesses.pytorch_witnesses.pytorch_records import WitnessArray


class WitnessReportError(RuntimeError):
    """Witness candidates and authenticated golden records do not form one closed comparison."""


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class PairwiseDelta:
    """Distances between two implementations with no embedded acceptance policy."""

    maximum_absolute_delta: float
    euclidean_delta: float
    unequal_storage_value_count: int
    maximum_bfloat16_code_distance: int | None


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class WitnessSiteRecord:
    """Three pairwise observations for one expected forward or backward tensor."""

    site: str
    shape: tuple[int, ...]
    canonical_to_pytorch_float32: PairwiseDelta
    canonical_to_pytorch_float64: PairwiseDelta
    pytorch_float32_to_float64: PairwiseDelta


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class WitnessPhaseRecord:
    """Input identities and all observed site deltas for one graph state."""

    case_manifest_sha256: str
    roster_id: str
    case_id: str
    variant_id: str
    numeric_mode: str
    phase_id: str
    configuration_sha256: str
    effective_input_sha256: str
    effective_target_sha256: str
    starting_parameters_sha256: str
    forward_sites: tuple[WitnessSiteRecord, ...]
    backward_sites: tuple[WitnessSiteRecord, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class PyTorchSuiteWitnessReport:
    """Complete testimony with its suite payload and actual producing checkout."""

    suite_id: str
    suite_manifest_sha256: str
    source_commit: str
    source_dirty: bool
    phases: tuple[WitnessPhaseRecord, ...]

    def __post_init__(self) -> None:
        if not self.phases:
            raise WitnessReportError("a complete witness report requires at least one phase")
        if any(not phase.forward_sites or not phase.backward_sites for phase in self.phases):
            raise WitnessReportError("every witness phase requires forward and backward sites")

    @property
    def comparison_site_count(self) -> int:
        return sum(len(phase.forward_sites) + len(phase.backward_sites) for phase in self.phases)


def _ordered_bfloat16_codes(value: WitnessArray) -> NDArray[np.int32]:
    binary32 = value.astype("<f4", copy=False)
    bits = binary32.view("<u4")
    if bool((bits & np.uint32(0xFFFF)).any()):
        raise WitnessReportError("a declared bfloat16 witness value is not exactly representable")
    codes = (bits >> np.uint32(16)).astype(np.int32)
    magnitude = codes & np.int32(0x7FFF)
    return np.where(codes & np.int32(0x8000), 0x8000 - magnitude, 0x8000 + magnitude).astype(
        np.int32
    )


def _euclidean_delta(difference: NDArray[np.float64]) -> float:
    """Compute a source-bound, overflow-resistant norm without a BLAS reduction."""

    magnitudes = tuple(abs(float(value)) for value in difference.flat)
    scale = max(magnitudes, default=0.0)
    if not math.isfinite(scale):
        raise WitnessReportError("pairwise witness difference must remain finite")
    if scale == 0.0:
        return 0.0
    scaled_square_sum = math.fsum(
        (magnitude / scale) * (magnitude / scale) for magnitude in magnitudes
    )
    result = scale * math.sqrt(scaled_square_sum)
    if not math.isfinite(result):
        raise WitnessReportError("pairwise witness Euclidean delta must remain finite")
    return result


def _pairwise(left: WitnessArray, right: WitnessArray, *, bfloat16: bool) -> PairwiseDelta:
    if left.shape != right.shape:
        raise WitnessReportError("pairwise witness tensors have different shapes")
    left_f64 = left.astype(np.float64)
    right_f64 = right.astype(np.float64)
    difference = np.abs(left_f64 - right_f64)
    return PairwiseDelta(
        maximum_absolute_delta=float(np.max(difference, initial=0.0)),
        euclidean_delta=_euclidean_delta(difference),
        unequal_storage_value_count=int(np.count_nonzero(left != right)),
        maximum_bfloat16_code_distance=(
            int(
                np.max(
                    np.abs(_ordered_bfloat16_codes(left) - _ordered_bfloat16_codes(right)),
                    initial=0,
                )
            )
            if bfloat16
            else None
        ),
    )


def site_delta_records(
    golden: Mapping[str, WitnessArray],
    pytorch_float32: Mapping[str, WitnessArray],
    pytorch_float64: Mapping[str, WitnessArray],
    *,
    bfloat16_sites: frozenset[str] = frozenset(),
) -> tuple[WitnessSiteRecord, ...]:
    """Measure a closed same-name tensor mapping in authenticated golden order."""

    expected_names = tuple(golden)
    if tuple(pytorch_float32) != expected_names or tuple(pytorch_float64) != expected_names:
        raise WitnessReportError("witness and golden site mappings have different ordered closure")
    if not bfloat16_sites.issubset(expected_names):
        raise WitnessReportError("bfloat16 witness sites are outside the expected closure")
    return tuple(
        WitnessSiteRecord(
            site=name,
            shape=golden[name].shape,
            canonical_to_pytorch_float32=_pairwise(
                golden[name], pytorch_float32[name], bfloat16=name in bfloat16_sites
            ),
            canonical_to_pytorch_float64=_pairwise(
                golden[name], pytorch_float64[name], bfloat16=name in bfloat16_sites
            ),
            pytorch_float32_to_float64=_pairwise(
                pytorch_float32[name],
                pytorch_float64[name],
                bfloat16=name in bfloat16_sites,
            ),
        )
        for name in expected_names
    )


def _delta_document(value: PairwiseDelta) -> dict[str, object]:
    return {
        "euclidean_delta": value.euclidean_delta,
        "maximum_absolute_delta": value.maximum_absolute_delta,
        "maximum_bfloat16_code_distance": (
            None
            if value.maximum_bfloat16_code_distance is None
            else str(value.maximum_bfloat16_code_distance)
        ),
        "unequal_storage_value_count": str(value.unequal_storage_value_count),
    }


def _site_document(value: WitnessSiteRecord) -> dict[str, object]:
    return {
        "canonical_to_pytorch_float32": _delta_document(value.canonical_to_pytorch_float32),
        "canonical_to_pytorch_float64": _delta_document(value.canonical_to_pytorch_float64),
        "pytorch_float32_to_float64": _delta_document(value.pytorch_float32_to_float64),
        "shape": [str(dimension) for dimension in value.shape],
        "site": value.site,
    }


def _phase_document(value: WitnessPhaseRecord) -> dict[str, object]:
    return {
        "backward_sites": [_site_document(site) for site in value.backward_sites],
        "case_id": value.case_id,
        "case_manifest_sha256": value.case_manifest_sha256,
        "configuration_sha256": value.configuration_sha256,
        "effective_input_sha256": value.effective_input_sha256,
        "effective_target_sha256": value.effective_target_sha256,
        "forward_sites": [_site_document(site) for site in value.forward_sites],
        "numeric_mode": value.numeric_mode,
        "phase_id": value.phase_id,
        "roster_id": value.roster_id,
        "starting_parameters_sha256": value.starting_parameters_sha256,
        "variant_id": value.variant_id,
    }


def _nonidentical_site_counts(value: PyTorchSuiteWitnessReport) -> dict[str, str]:
    sites = tuple(
        site for phase in value.phases for site in (*phase.forward_sites, *phase.backward_sites)
    )
    return {
        "canonical_to_pytorch_float32": str(
            sum(site.canonical_to_pytorch_float32.unequal_storage_value_count > 0 for site in sites)
        ),
        "canonical_to_pytorch_float64": str(
            sum(site.canonical_to_pytorch_float64.unequal_storage_value_count > 0 for site in sites)
        ),
        "pytorch_float32_to_float64": str(
            sum(site.pytorch_float32_to_float64.unequal_storage_value_count > 0 for site in sites)
        ),
    }


def encode_witness_report(value: PyTorchSuiteWitnessReport) -> bytes:
    """Encode exact testimony as canonical JSON without introducing a verdict field."""

    document = {
        "artifact_kind": "pytorch_suite_witness_v1",
        "comparison_site_count": str(value.comparison_site_count),
        "contract_id": "kamerton:witness_report:1.0",
        "cpu_thread_profile": {
            "id": PYTORCH_CPU_THREAD_PROFILE_ID,
            "inter_op_threads": str(PYTORCH_INTER_OP_THREADS),
            "intra_op_threads": str(PYTORCH_INTRA_OP_THREADS),
        },
        "comparison_surface": "stored_selected_forward_backward_sites_v1",
        "evaluation_legs": [
            {
                "evaluation_dtype": "float32",
                "role": "implementation_variation_diagnostic",
            },
            {
                "evaluation_dtype": "float64",
                "role": "stored_graph_corroboration",
            },
        ],
        "nonidentical_site_counts": _nonidentical_site_counts(value),
        "phase_count": str(len(value.phases)),
        "phases": [_phase_document(phase) for phase in value.phases],
        "pytorch_environment_id": PYTORCH_ENVIRONMENT_ID,
        "pytorch_graph_witness_id": PYTORCH_GRAPH_WITNESS_ID,
        "pytorch_wheel_sha256": PYTORCH_WHEEL_SHA256,
        "python_version": platform.python_version(),
        "suite_id": value.suite_id,
        "suite_manifest_sha256": value.suite_manifest_sha256,
        "source_commit": value.source_commit,
        "source_dirty": value.source_dirty,
    }
    try:
        return rfc8785.dumps(cast(Any, document))
    except rfc8785.CanonicalizationError as error:
        raise WitnessReportError("witness report cannot be canonicalized") from error


__all__ = [
    "PairwiseDelta",
    "PyTorchSuiteWitnessReport",
    "WitnessPhaseRecord",
    "WitnessReportError",
    "WitnessSiteRecord",
    "encode_witness_report",
    "site_delta_records",
]
