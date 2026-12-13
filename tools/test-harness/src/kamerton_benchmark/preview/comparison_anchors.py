"""Unranked comparison anchors declared beside the ranked benchmark route roster.

Reads ``benchmarks/comparison-anchors.json`` fail-closed without touching the ranked
``benchmarks/route-names.json`` roster. Anchors remain strictly unranked (``ranked: false``)
and qualify each row by its execution mode (such as ``PyTorch (eager)``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
)
from .preview_routes import Route, format_route_table_name

COMPARISON_ANCHORS_PATH = Path("benchmarks/comparison-anchors.json")
COMPARISON_ANCHORS_SCHEMA = "kamerton.benchmark-comparison-anchors/v1"
COMPARISON_ANCHOR_ERROR = "BENCH_COMPARISON_ANCHOR"
UNRANKED_ANCHOR_CAVEAT = "comparison anchor (unranked)"

_TOP_FIELDS = frozenset({"schema", "anchors"})
_ANCHOR_FIELDS = frozenset(
    {"engine_id", "backend_id", "provider_id", "name", "ranked", "configurations"}
)
_CONFIG_FIELDS = frozenset({"configuration_id", "target_id", "compute_dtype", "execution_mode"})
_TARGET_TO_DEVICE: dict[str, Literal["CPU", "GPU"]] = {"cpu": "CPU", "rocm": "GPU"}
_COMPUTE_DTYPES: dict[str, Literal["fp32", "bf16"]] = {"fp32": "fp32", "bf16": "bf16"}
_EXECUTION_MODES: dict[str, Literal["eager", "compiled"]] = {
    "eager": "eager",
    "compiled": "compiled",
}
_DEVICE_ORDER = ("CPU", "GPU")


@dataclass(frozen=True, slots=True)
class ComparisonAnchorConfiguration:
    """One declared device/dtype/execution-mode entry for an unranked comparison anchor."""

    configuration_id: str
    target_id: Literal["cpu", "rocm"]
    device: Literal["CPU", "GPU"]
    compute_dtype: Literal["fp32", "bf16"]
    execution_mode: Literal["eager", "compiled"]


@dataclass(frozen=True, slots=True)
class ComparisonAnchor:
    """One unranked comparison anchor declared in benchmarks/comparison-anchors.json."""

    engine_id: str
    backend_id: str
    provider_id: str
    name: str
    configurations: tuple[ComparisonAnchorConfiguration, ...]
    ranked: Literal[False] = False


@dataclass(frozen=True, slots=True)
class ComparisonAnchorRoute:
    """One unranked side-by-side anchor route for display beside ranked routes."""

    plan_id: str
    engine_id: str
    backend_id: str
    provider_id: str
    configuration_id: str
    name: str
    target_id: Literal["cpu", "rocm"]
    device: Literal["CPU", "GPU"]
    compute_dtype: Literal["fp32", "bf16"]
    execution_mode: Literal["eager", "compiled"]
    ranked: Literal[False] = False

    @property
    def table_name(self) -> str:
        """Results-table row label carrying the execution-mode mark."""
        return format_route_table_name(self.name, self.execution_mode)

    @property
    def order(self) -> tuple[str, int, int]:
        """Anchor name, eager before compiled, then CPU before GPU; never speed."""
        return (
            self.name.casefold(),
            0 if self.execution_mode == "eager" else 1,
            _DEVICE_ORDER.index(self.device),
        )


@dataclass(frozen=True, slots=True)
class ComparisonAnchorRow:
    """One unranked display row grouping an anchor's GPU/CPU routes for one execution mode."""

    engine_id: str
    name: str
    execution_mode: Literal["eager", "compiled"]
    routes: dict[str, ComparisonAnchorRoute]
    ranked: Literal[False] = False

    @property
    def table_name(self) -> str:
        """Results-table row label carrying the execution-mode mark."""
        return format_route_table_name(self.name, self.execution_mode)

    @property
    def order(self) -> tuple[str, int]:
        return self.name.casefold(), 0 if self.execution_mode == "eager" else 1


def _anchor_error(message: str) -> BenchmarkError:
    return BenchmarkError(COMPARISON_ANCHOR_ERROR, message)


def _require_nonempty(document: JsonObject, field: str, description: str) -> str:
    text = require_string(document[field], f"{description} {field}")
    if not text.strip():
        raise _anchor_error(f"{description} {field} must be a non-empty string")
    return text


def _parse_configuration(
    raw_value: JsonValue,
    seen_config_ids: set[str],
    seen_tuples: set[tuple[str, str, str]],
) -> ComparisonAnchorConfiguration:
    entry = require_object(raw_value, "comparison anchor configuration")
    require_exact_fields(entry, _CONFIG_FIELDS, "comparison anchor configuration")
    config_id = _require_nonempty(entry, "configuration_id", "comparison anchor configuration")
    if config_id in seen_config_ids:
        raise _anchor_error(f"duplicate comparison anchor configuration_id {config_id!r}")
    raw_target = _require_nonempty(entry, "target_id", "comparison anchor configuration")
    device = _TARGET_TO_DEVICE.get(raw_target)
    if device is None:
        raise _anchor_error(f"unsupported comparison anchor target_id {raw_target!r}")
    target_id: Literal["cpu", "rocm"] = "cpu" if raw_target == "cpu" else "rocm"
    raw_dtype = _require_nonempty(entry, "compute_dtype", "comparison anchor configuration")
    compute_dtype = _COMPUTE_DTYPES.get(raw_dtype)
    if compute_dtype is None:
        raise _anchor_error(f"unsupported comparison anchor compute_dtype {raw_dtype!r}")
    raw_mode = _require_nonempty(entry, "execution_mode", "comparison anchor configuration")
    execution_mode = _EXECUTION_MODES.get(raw_mode)
    if execution_mode is None:
        raise _anchor_error(f"unsupported comparison anchor execution_mode {raw_mode!r}")
    mode_tuple = (target_id, compute_dtype, execution_mode)
    if mode_tuple in seen_tuples:
        raise _anchor_error(f"duplicate comparison anchor configuration tuple {mode_tuple!r}")
    seen_config_ids.add(config_id)
    seen_tuples.add(mode_tuple)
    return ComparisonAnchorConfiguration(
        config_id, target_id, device, compute_dtype, execution_mode
    )


def _parse_anchor(
    raw_value: JsonValue,
    seen_engines: set[str],
    seen_config_ids: set[str],
) -> ComparisonAnchor:
    entry = require_object(raw_value, "comparison anchor")
    require_exact_fields(entry, _ANCHOR_FIELDS, "comparison anchor")
    engine_id = _require_nonempty(entry, "engine_id", "comparison anchor")
    backend_id = _require_nonempty(entry, "backend_id", "comparison anchor")
    provider_id = _require_nonempty(entry, "provider_id", "comparison anchor")
    name = _require_nonempty(entry, "name", "comparison anchor")
    if entry["ranked"] is not False:
        raise _anchor_error(f"comparison anchor {engine_id!r} must declare ranked=false")
    if engine_id in seen_engines:
        raise _anchor_error(f"duplicate comparison anchor engine_id {engine_id!r}")
    raw_configs = require_array(entry["configurations"], "comparison anchor configurations")
    if not raw_configs:
        raise _anchor_error(f"comparison anchor {engine_id!r} has no configurations")
    seen_tuples: set[tuple[str, str, str]] = set()
    configs = tuple(
        _parse_configuration(item, seen_config_ids, seen_tuples) for item in raw_configs
    )
    seen_engines.add(engine_id)
    return ComparisonAnchor(engine_id, backend_id, provider_id, name, configs, ranked=False)


def load_comparison_anchors(root: Path) -> tuple[ComparisonAnchor, ...]:
    """Load and fail-closed validate benchmarks/comparison-anchors.json."""
    path = root / COMPARISON_ANCHORS_PATH
    if not path.is_file():
        raise _anchor_error(f"missing {COMPARISON_ANCHORS_PATH} under {root}")
    document = load_json(path, "comparison anchors")
    require_exact_fields(document, _TOP_FIELDS, "comparison anchors")
    if document["schema"] != COMPARISON_ANCHORS_SCHEMA:
        raise _anchor_error(f"unsupported comparison anchors schema {document['schema']!r}")
    raw_anchors = require_array(document["anchors"], "comparison anchors")
    if not raw_anchors:
        raise _anchor_error("comparison anchors document must declare at least one anchor")
    seen_engines: set[str] = set()
    seen_config_ids: set[str] = set()
    return tuple(_parse_anchor(item, seen_engines, seen_config_ids) for item in raw_anchors)


def verify_anchors_disjoint_from_ranked_routes(
    anchors: Sequence[ComparisonAnchor],
    ranked_routes: Sequence[Route],
) -> None:
    """Refuse any engine-ID or plan-lookup-key overlap between anchors and ranked routes."""
    ranked_engines = {route.engine_id for route in ranked_routes if route.engine_id}
    engine_overlap = sorted({anchor.engine_id for anchor in anchors} & ranked_engines)
    if engine_overlap:
        raise _anchor_error(
            f"comparison anchors must stay disjoint from ranked routes; "
            f"engine_overlap={engine_overlap}"
        )
    ranked_plan_ids = {route.plan_id for route in ranked_routes if route.plan_id}
    anchor_lookup_keys = {
        config.configuration_id for anchor in anchors for config in anchor.configurations
    }
    key_overlap = sorted(anchor_lookup_keys & ranked_plan_ids)
    if key_overlap:
        raise _anchor_error(
            f"comparison anchor lookup keys collide with ranked route plan IDs; "
            f"plan_id_overlap={key_overlap}"
        )


def _verify_execution_mapping(
    route: ComparisonAnchorRoute,
    raw_execution: JsonValue,
    source_label: str,
) -> None:
    if not isinstance(raw_execution, dict):
        raise _anchor_error(
            f"comparison anchor {route.configuration_id!r} cannot be attributed without "
            f"execution identity in {source_label}"
        )
    expected = (
        ("engine_id", route.engine_id),
        ("backend_id", route.backend_id),
        ("provider_id", route.provider_id),
        ("configuration_id", route.configuration_id),
        ("target_id", route.target_id),
        ("compute_dtype", route.compute_dtype),
    )
    mismatched = [
        f"{field}={raw_execution.get(field)!r}!=expected {value!r}"
        for field, value in expected
        if raw_execution.get(field) != value
    ]
    if (
        "execution_mode" in raw_execution
        and raw_execution.get("execution_mode") != route.execution_mode
    ):
        mismatched.append(
            f"execution_mode={raw_execution.get('execution_mode')!r}!=expected "
            f"{route.execution_mode!r}"
        )
    if mismatched:
        raise _anchor_error(
            f"comparison anchor {route.configuration_id!r} execution evidence in {source_label} "
            f"differs: {', '.join(mismatched)}"
        )


def verify_anchor_report_identity(
    route: ComparisonAnchorRoute,
    report: JsonObject,
    *,
    bundle: Path | None = None,
) -> None:
    """Bind a populated comparison-anchor report (and retained binding) to the declared anchor."""
    _verify_execution_mapping(route, report.get("requested_execution"), "report.json")
    raw_identity = report.get("route_identity")
    if isinstance(raw_identity, dict):
        for field, expected in (
            ("engine_id", route.engine_id),
            ("backend_id", route.backend_id),
            ("provider_id", route.provider_id),
        ):
            if field in raw_identity and raw_identity[field] != expected:
                raise _anchor_error(
                    f"comparison anchor {route.configuration_id!r} route_identity.{field} "
                    f"{raw_identity[field]!r} differs from {expected!r}"
                )
    if bundle is not None and (binding_path := bundle / "binding.json").exists():
        binding = load_json(binding_path, "comparison anchor binding")
        _verify_execution_mapping(route, binding.get("requested_execution"), "binding.json")


def comparison_anchor_routes(
    root: Path,
    *,
    compute_dtype: Literal["fp32", "bf16"] = "bf16",
    ranked_routes: Sequence[Route] | None = None,
) -> list[ComparisonAnchorRoute]:
    """Project unranked anchor routes for side-by-side display without modifying ranked routes."""
    anchors = load_comparison_anchors(root)
    if ranked_routes is not None:
        verify_anchors_disjoint_from_ranked_routes(anchors, ranked_routes)
    routes = [
        ComparisonAnchorRoute(
            plan_id=config.configuration_id,
            engine_id=anchor.engine_id,
            backend_id=anchor.backend_id,
            provider_id=anchor.provider_id,
            configuration_id=config.configuration_id,
            name=anchor.name,
            target_id=config.target_id,
            device=config.device,
            compute_dtype=config.compute_dtype,
            execution_mode=config.execution_mode,
            ranked=False,
        )
        for anchor in anchors
        for config in anchor.configurations
        if config.compute_dtype == compute_dtype
    ]
    return sorted(routes, key=lambda route: route.order)


def comparison_anchor_rows(routes: Sequence[ComparisonAnchorRoute]) -> list[ComparisonAnchorRow]:
    """Group unranked comparison-anchor routes by (anchor, execution_mode) across GPU and CPU."""
    grouped: dict[tuple[str, Literal["eager", "compiled"]], dict[str, ComparisonAnchorRoute]] = {}
    labels: dict[tuple[str, Literal["eager", "compiled"]], str] = {}
    for route in routes:
        key = (route.engine_id, route.execution_mode)
        devices = grouped.setdefault(key, {})
        if route.device in devices:
            raise _anchor_error(
                f"multiple comparison anchor routes for {route.engine_id!r} "
                f"{route.execution_mode!r} on {route.device!r}"
            )
        devices[route.device] = route
        labels[key] = route.name
    return sorted(
        (
            ComparisonAnchorRow(engine_id, labels[engine_id, mode], mode, devices, ranked=False)
            for (engine_id, mode), devices in grouped.items()
        ),
        key=lambda row: row.order,
    )


__all__ = [
    "COMPARISON_ANCHORS_PATH",
    "COMPARISON_ANCHORS_SCHEMA",
    "COMPARISON_ANCHOR_ERROR",
    "UNRANKED_ANCHOR_CAVEAT",
    "ComparisonAnchor",
    "ComparisonAnchorConfiguration",
    "ComparisonAnchorRoute",
    "ComparisonAnchorRow",
    "comparison_anchor_routes",
    "comparison_anchor_rows",
    "load_comparison_anchors",
    "verify_anchor_report_identity",
    "verify_anchors_disjoint_from_ranked_routes",
]
