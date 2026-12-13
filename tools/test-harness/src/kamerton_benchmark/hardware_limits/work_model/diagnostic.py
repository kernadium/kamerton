"""Separate matched-mechanism views, never a tight whole-step peak or ranking.

No engine clocks, public report fields, qualification status or ranking rule are
introduced here. The caller supplies an independently authenticated point's
ordinary full-step timing; it is NOT individual matrix execution time.
"""

import math
from dataclasses import asdict, dataclass
from typing import Any

from ..errors import ConfigurationError
from ..semantic_types import require_digest
from .ladder import MeasuredRung, select_compute_rung
from .model_types import GraphShape, StageWork, TrainingFormats, positive_finite, total
from .work_graph import graph_work
from .work_optimizer import optimizer_work

_TRAFFIC_LIMITATION = (
    "logical_operator_boundary_bytes_not_measured_bus_or_DRAM_traffic; "
    "fusion/rematerialization/cache/padding/workspace/status/transport_not_inferred"
)


def _positive_ratio(numerator: int | float, denominator: float) -> float:
    result = numerator / denominator
    if not math.isfinite(result) or result <= 0.0:
        raise ConfigurationError("diagnostic ratio/model time is nonfinite or nonpositive")
    return result


@dataclass(frozen=True, slots=True)
class PointContext:
    machine_toolchain_power_sha256: str
    provider: str
    observed_step_seconds: float

    def __post_init__(self) -> None:
        digest = self.machine_toolchain_power_sha256
        require_digest(digest, "point machine/toolchain/power context")
        if not self.provider:
            raise ConfigurationError(
                "point requires its exact machine/toolchain/power/provider join"
            )
        if not positive_finite(self.observed_step_seconds):
            raise ConfigurationError(
                "observed ordinary full-step duration must be finite and positive"
            )


def _compute_component(
    work: StageWork, point: PointContext, rungs: tuple[MeasuredRung, ...]
) -> dict[str, Any]:
    if work.matrix_shape is None or work.matrix_format is None:
        raise ConfigurationError("compute comparison requires one actual matrix operation")
    selected = select_compute_rung(
        rungs,
        (point.machine_toolchain_power_sha256, point.provider),
        work.matrix_shape,
        work.matrix_format,
    )
    row: dict[str, Any] = {
        "stage": work.name,
        "phase": work.phase,
        "shape": work.matrix_shape,
        "format": asdict(work.matrix_format),
        "count": work.count,
        "operations": work.matrix_operations,
        "status": "not_measured",
        "required_probe": (
            f"{point.provider}:{work.matrix_format.operand}/fp32/{work.matrix_format.output}:GEMM"
        ),
    }
    if selected is None:
        return {**row, "reason": "matching_machine_toolchain_power_provider_format_probe_missing"}
    row.update(
        {
            "report_sha256": selected.rung.report_sha256,
            "rung_shape": selected.rung.matrix_shape,
            "off_ladder": selected.off_ladder,
            "rectangular_shape_approximation": selected.square_ladder_shape_approximation,
        }
    )
    if selected.off_ladder:
        return {**row, "reason": "outside_measured_size_ladder_no_extrapolated_distance"}
    seconds = _positive_ratio(work.matrix_operations, selected.rung.operations_per_second)
    return {
        **row,
        "status": "measured_component_model",
        "model_seconds": seconds,
        "observed_full_step_divided_by_component_model": _positive_ratio(
            point.observed_step_seconds, seconds
        ),
        "scope": "component_necessary_work_model_not_observed_component_duration_or_hardware_peak",
    }


def _memory_component(
    inventory: tuple[StageWork, ...], point: PointContext, selected: MeasuredRung | None
) -> dict[str, Any]:
    # The same native copy primitive is format-agnostic raw bytes; matrix dtype
    # does not let the caller promote a different memory boundary or machine.
    if selected is None:
        return {
            "status": "not_measured",
            "reason": "matching_memory_copy_probe_missing",
            "required_probe": "same_context_disjoint_complete_copy_full_output_verified",
        }
    if selected.context_sha256 != point.machine_toolchain_power_sha256:
        raise ConfigurationError(
            "selected memory probe belongs to another machine/toolchain/power context"
        )
    semantic = total(tuple(stage.semantic_bytes for stage in inventory))
    # The input plan selects this exact immutable report before comparison. No
    # fastest-run choice or new cross-run/median-of-medians rule is invented.
    rate = selected.memory_bytes_per_second
    seconds = _positive_ratio(semantic, rate)
    return {
        "status": "measured_semantic_memory_model",
        "semantic_bytes": semantic,
        "model_seconds": seconds,
        "observed_full_step_divided_by_semantic_memory_model": _positive_ratio(
            point.observed_step_seconds, seconds
        ),
        "report_sha256": selected.report_sha256,
        "measured_copy_working_set_bytes": selected.memory_working_set_bytes,
        "traffic_scope": _TRAFFIC_LIMITATION,
        "scope": "copy_capacity_reference_not_actual_bus_utilization_or_tight_step_bound",
    }


def derive_hardware_limit_diagnostic(
    shape: GraphShape,
    formats: TrainingFormats,
    point: PointContext,
    rungs: tuple[MeasuredRung, ...],
    *,
    memory_rung: MeasuredRung | None = None,
) -> dict[str, Any]:
    """Expose valid covered components even when a whole-point ratio is unsupported."""
    inventory = (*graph_work(shape, formats), *optimizer_work(shape, formats))
    compute = [
        _compute_component(stage, point, rungs)
        for stage in inventory
        if stage.matrix_shape is not None
    ]
    memory = _memory_component(inventory, point, memory_rung)
    missing = sorted({mechanism for stage in inventory for mechanism in stage.unmatched_compute})
    missing.extend(
        sorted({str(row["required_probe"]) for row in compute if row["status"] == "not_measured"})
    )
    if memory["status"] == "not_measured":
        missing.append(str(memory["required_probe"]))
    return {
        "scope": "hardware_limit_diagnostic_only_not_speed_result_ranking_or_qualification",
        "model": "GRAPH-001_complete_training_semantic_inventory",
        "applicability": (
            "canonical_MSE_full_training_all_update_cohorts_active_no_neuron_reset; "
            "semantic_inventory_not_measured_executed_instructions; "
            "matrix_orientation/materialization/constant_folding_not_inferred"
        ),
        "graph_shape": asdict(shape),
        "actual_formats_and_physical_widths": asdict(formats),
        "machine_toolchain_power_sha256": point.machine_toolchain_power_sha256,
        "provider": point.provider,
        "observed_ordinary_full_step_seconds": point.observed_step_seconds,
        "parameters": shape.parameter_count,
        "weight_decay_elements": shape.weight_decay_element_count,
        "cohorts": shape.cohort_count,
        "matrix_operations": total(tuple(stage.matrix_operations for stage in inventory)),
        "semantic_read_bytes": total(tuple(stage.read_bytes * stage.count for stage in inventory)),
        "semantic_written_bytes": total(
            tuple(stage.written_bytes * stage.count for stage in inventory)
        ),
        "traffic_scope": _TRAFFIC_LIMITATION,
        "inventory": [asdict(stage) for stage in inventory],
        "compute_components": compute,
        "memory_component": memory,
        "whole_point": {
            "status": "not_measured",
            "reason": "required_elementary_optimizer_or_memory_mechanisms_uncovered",
            "missing_mechanisms": missing,
            "next_probes": [
                {
                    "stage": stage.name,
                    "phase": stage.phase,
                    "operation": stage.operation,
                    "count": stage.count,
                    "semantic_read_bytes": stage.read_bytes,
                    "semantic_written_bytes": stage.written_bytes,
                    "adaptation": (
                        "extend dedicated native producer to this exact shape/format/operator; "
                        "poison and independently verify every full output"
                    ),
                }
                for stage in inventory
                if stage.unmatched_compute
            ],
        },
        "publication_eligible": False,
    }
