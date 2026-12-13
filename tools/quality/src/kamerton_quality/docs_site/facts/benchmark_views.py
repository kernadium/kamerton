"""Benchmark definition, timing plan, network profile and tuning-root loaders."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .spec_views import load_json_object, require_int, require_object, require_string

_BENCHMARK_DEFINITION_PATH = "benchmarks/benchmark-definition.json"
_TUNING_ROOTS_PATH = "benchmarks/tuning-choice-roots.json"
_MATRICES_PER_BLOCK = 3


@dataclass(frozen=True)
class BenchmarkPlan:
    plan_id: str
    engine_id: str
    backend_id: str
    provider_id: str
    target_id: str
    device_id: str
    configuration_id: str
    compute_dtype: str
    storage_dtype: str
    roster_id: str
    path: str


@dataclass(frozen=True)
class NetworkProfileSummary:
    network_id: str
    block_count: int
    input_width: int
    model_width: int
    intermediate_width: int
    output_width: int
    output_bias: bool
    parameter_count: int
    batch_sizes: tuple[int, ...]
    training_profile_count: int


def require_string_list(
    mapping: dict[str, object], field: str, context: str, *, allow_empty: bool = True
) -> tuple[str, ...]:
    """Read a list of non-blank strings from a JSON mapping or fail closed."""
    value = mapping.get(field)
    if (
        not isinstance(value, list)
        or (not allow_empty and not value)
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ValueError(f"{context} requires a valid string list for {field}")
    return tuple(value)


def _require_bool(mapping: dict[str, object], field: str, context: str) -> bool:
    value = mapping.get(field)
    if not isinstance(value, bool):
        raise ValueError(f"{context} requires boolean field {field}")
    return value


def _definition_relative_paths(root: Path) -> tuple[str, ...]:
    definition = load_json_object(root / _BENCHMARK_DEFINITION_PATH)
    if definition.get("schema") != "kamerton.benchmark-definition/v1":
        raise ValueError("benchmark-definition.json has an unknown schema")
    collected: list[str] = []
    for section in ("timing_plans", "network_profiles", "training_profiles"):
        raw_items = definition.get(section)
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError(f"benchmark-definition.json lacks non-empty {section}")
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                raise ValueError(f"benchmark-definition.json {section} item is not an object")
            collected.append(require_string(raw_item, "path", section))
    return tuple(collected)


def catalog_input_paths(root: Path) -> tuple[Path, ...]:
    """Every benchmark definition, plan, profile and tuning-root file consumed by the catalog."""
    relatives = sorted(
        {_BENCHMARK_DEFINITION_PATH, _TUNING_ROOTS_PATH, *_definition_relative_paths(root)}
    )
    return tuple(root / relative for relative in relatives)


def load_tuning_roots(root: Path, active_ids: set[str]) -> dict[str, tuple[str, ...]]:
    """Load saved-tuning root directories per engine and refuse unregistered engines."""
    document = load_json_object(root / _TUNING_ROOTS_PATH)
    if document.get("schema") != "kamerton.tuning-choice-roots/v1":
        raise ValueError("tuning-choice-roots.json has an unknown schema")
    raw_routes = document.get("routes")
    if not isinstance(raw_routes, list):
        raise ValueError("tuning-choice-roots.json lacks routes list")
    collected: dict[str, list[str]] = defaultdict(list)
    for raw_route in raw_routes:
        if not isinstance(raw_route, dict):
            raise ValueError("tuning-choice-roots.json route is not an object")
        engine_id = require_string(raw_route, "engine_id", "tuning-choice-roots route")
        if engine_id not in active_ids:
            raise ValueError(
                "tuning-choice-roots.json references unregistered engine: " + engine_id
            )
        roots = require_string_list(
            raw_route, "roots", "tuning-choice-roots route", allow_empty=False
        )
        collected[engine_id].extend(roots)
    return {engine_id: tuple(dict.fromkeys(values)) for engine_id, values in collected.items()}


def _parse_benchmark_plan(root: Path, relative: str, active_ids: set[str]) -> BenchmarkPlan | None:
    document = load_json_object(root / relative)
    schema = require_string(document, "schema", relative)
    if schema == "kamerton.forward-measurement-settings/v1":
        return None
    if schema != "kamerton.forward-session-settings/v1":
        raise ValueError(f"unrecognized timing plan schema in {relative}: {schema}")
    execution = require_object(document, "requested_execution", relative)
    workload = require_object(document, "workload_case", relative)
    engine_id = require_string(execution, "engine_id", relative)
    if engine_id not in active_ids:
        raise ValueError(f"timing plan {relative} references unregistered engine: {engine_id}")
    return BenchmarkPlan(
        plan_id=require_string(document, "plan_id", relative),
        engine_id=engine_id,
        backend_id=require_string(execution, "backend_id", relative),
        provider_id=require_string(execution, "provider_id", relative),
        target_id=require_string(execution, "target_id", relative),
        device_id=require_string(execution, "device_id", relative),
        configuration_id=require_string(execution, "configuration_id", relative),
        compute_dtype=require_string(execution, "compute_dtype", relative),
        storage_dtype=require_string(execution, "storage_dtype", relative),
        roster_id=require_string(workload, "roster_id", relative),
        path=relative,
    )


def load_benchmark_plans(root: Path, active_ids: set[str]) -> dict[str, tuple[BenchmarkPlan, ...]]:
    """Load forward-session timing plans per engine, refusing duplicate paths or plan IDs."""
    definition = load_json_object(root / _BENCHMARK_DEFINITION_PATH)
    raw_plans = definition.get("timing_plans")
    if not isinstance(raw_plans, list) or not raw_plans:
        raise ValueError("benchmark-definition.json lacks timing_plans")
    by_engine: dict[str, list[BenchmarkPlan]] = defaultdict(list)
    seen_paths: set[str] = set()
    seen_plan_ids: set[str] = set()
    for raw_item in raw_plans:
        if not isinstance(raw_item, dict):
            raise ValueError("timing_plans entry is not an object")
        relative = require_string(raw_item, "path", "timing_plans entry")
        if relative in seen_paths:
            raise ValueError("benchmark-definition.json repeats timing plan path: " + relative)
        seen_paths.add(relative)
        plan = _parse_benchmark_plan(root, relative, active_ids)
        if plan is None:
            continue
        if plan.plan_id in seen_plan_ids:
            raise ValueError("benchmark-definition.json repeats plan_id: " + plan.plan_id)
        seen_plan_ids.add(plan.plan_id)
        by_engine[plan.engine_id].append(plan)
    return {
        engine_id: tuple(sorted(plans, key=lambda item: item.plan_id))
        for engine_id, plans in by_engine.items()
    }


def _model_shape(model: dict[str, object], context: str) -> tuple[int, int, int, int, int, bool]:
    return (
        require_int(model, "block_count", context),
        require_int(model, "input_width", context),
        require_int(model, "model_width", context),
        require_int(model, "intermediate_width", context),
        require_int(model, "output_width", context),
        _require_bool(model, "output_bias", context),
    )


def _load_network_shapes(
    root: Path, raw_networks: list[object]
) -> tuple[dict[str, tuple[int, int, int, int, int, bool]], dict[str, set[int]], dict[str, str]]:
    shapes: dict[str, tuple[int, int, int, int, int, bool]] = {}
    batches: dict[str, set[int]] = defaultdict(set)
    network_by_path: dict[str, str] = {}
    for raw_item in raw_networks:
        if not isinstance(raw_item, dict):
            raise ValueError("network_profiles entry is not an object")
        relative = require_string(raw_item, "path", "network_profiles entry")
        if relative in network_by_path:
            raise ValueError("benchmark-definition.json repeats network profile path: " + relative)
        document = load_json_object(root / relative)
        network_id = require_string(document, "network_id", relative)
        shape = _model_shape(require_object(document, "model_configuration", relative), relative)
        if network_id in shapes and shapes[network_id] != shape:
            raise ValueError("conflicting model dimensions across profiles for " + network_id)
        batch_size = require_int(
            require_object(document, "workload_configuration", relative), "batch_size", relative
        )
        if batch_size in batches[network_id]:
            raise ValueError(f"duplicate batch_size {batch_size} for network {network_id}")
        shapes[network_id] = shape
        batches[network_id].add(batch_size)
        network_by_path[relative] = network_id
    return shapes, batches, network_by_path


def load_network_profiles(root: Path) -> tuple[NetworkProfileSummary, ...]:
    """Derive benchmark network parameter counts, batch rosters and training profile totals."""
    definition = load_json_object(root / _BENCHMARK_DEFINITION_PATH)
    raw_networks = definition.get("network_profiles")
    raw_trainings = definition.get("training_profiles")
    if not isinstance(raw_networks, list) or not isinstance(raw_trainings, list):
        raise ValueError("benchmark-definition.json lacks profile lists")
    shapes, batches, network_by_path = _load_network_shapes(root, raw_networks)
    training_counts: dict[str, int] = defaultdict(int)
    seen_trainings: set[str] = set()
    for raw_item in raw_trainings:
        if not isinstance(raw_item, dict):
            raise ValueError("training_profiles entry is not an object")
        relative = require_string(raw_item, "path", "training_profiles entry")
        if relative in seen_trainings:
            raise ValueError("benchmark-definition.json repeats training profile path: " + relative)
        seen_trainings.add(relative)
        network_profile = require_string(
            load_json_object(root / relative), "network_profile", relative
        )
        if network_profile not in network_by_path:
            raise ValueError("training profile references unknown network profile: " + relative)
        training_counts[network_by_path[network_profile]] += 1
    summaries: list[NetworkProfileSummary] = []
    for network_id in sorted(shapes):
        blocks, inputs, width, intermediate, outputs, bias = shapes[network_id]
        params = (
            width * inputs
            + blocks * (width + _MATRICES_PER_BLOCK * width * intermediate)
            + width
            + outputs * width
            + (outputs if bias else 0)
        )
        summaries.append(
            NetworkProfileSummary(
                network_id=network_id,
                block_count=blocks,
                input_width=inputs,
                model_width=width,
                intermediate_width=intermediate,
                output_width=outputs,
                output_bias=bias,
                parameter_count=params,
                batch_sizes=tuple(sorted(batches[network_id])),
                training_profile_count=training_counts[network_id],
            )
        )
    return tuple(summaries)
