"""Typed registry and specification views consumed by the documentation builder."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.preview.preview_routes import load_route_name_records
from kamerton_build.adapters.cpp import DEFAULT_ROCM_CLANG_TIDY

from ..pages import Engine
from .calibration_views import calibration_tokens
from .json_readers import load_json_object, require_int, require_object, require_string

__all__ = (
    "calibration_tokens",
    "declared_routes",
    "implemented_compute_dtypes",
    "learning_tokens",
    "load_json_object",
    "require_int",
    "require_object",
    "require_string",
    "route_records",
    "spec_input_paths",
    "template_tokens",
    "tool_version_tokens",
)

_ROUTE_KEYS = (
    "backend_id",
    "provider_id",
    "target_id",
    "device_id",
    "target_identity_scheme",
)
_SPEC_INPUT_RELATIVE_PATHS = (
    "benchmarks/route-names.json",
    "benchmarks/learning-task-settings.json",
    "spec/assets/tolerance/calibration.json",
    "spec/decisions/PROTOCOL-001.json",
    "spec/decisions/TOL-001.json",
    "spec/quality-gates.json",
)
_PERCENT_SCALE = 100.0


def spec_input_paths(root: Path) -> tuple[Path, ...]:
    """Specification and benchmark settings files read by the documentation builder."""
    return tuple(root / relative for relative in _SPEC_INPUT_RELATIVE_PATHS)


def route_records(root: Path) -> tuple[dict[str, str], ...]:
    """Load the closed registered execution route table from benchmarks/route-names.json."""
    try:
        records, _families = load_route_name_records(root)
    except BenchmarkError as error:
        raise ValueError(str(error)) from error
    return records


def _layout_routes(root: Path, engine_ids: set[str]) -> dict[str, list[dict[str, str]]]:
    routes: dict[str, list[dict[str, str]]] = {identity: [] for identity in engine_ids}
    for path in sorted((root / "spec").glob("*-package-layout.json")):
        document = load_json_object(path)
        raw_engines = document.get("engines", [])
        if not isinstance(raw_engines, list):
            raise ValueError("package layout engines field is not a list: " + path.name)
        for row in raw_engines:
            if not isinstance(row, dict):
                raise ValueError("package layout engine entry is not an object: " + path.name)
            engine_id = require_string(row, "engine_id", path.name)
            if engine_id not in routes:
                raise ValueError(
                    f"package layout {path.name} references unregistered engine: {engine_id}"
                )
            candidates = row.get("routes", [row])
            if not isinstance(candidates, list):
                raise ValueError("declared routes field is not a list: " + path.name)
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    raise ValueError("declared route is not an object")
                filtered = {
                    name: value
                    for name, value in candidate.items()
                    if name in _ROUTE_KEYS and isinstance(value, str) and value
                }
                if filtered:
                    routes[engine_id].append(filtered)
    return routes


def _classify_target(target_id: str) -> str | None:
    lowered = target_id.lower()
    if lowered == "cpu":
        return "CPU"
    if lowered == "gpu":
        return "GPU"
    if lowered == "native":
        return None
    raise ValueError("unrecognized route target_id: " + target_id)


def _classify_device_id(device_id: str) -> str:
    lowered = device_id.lower()
    if lowered in {"cpu", "host_cpu"}:
        return "CPU"
    if lowered.startswith(("gfx", "hip_gpu")):
        return "GPU"
    raise ValueError("unrecognized route device_id: " + device_id)


def _infer_device(route: dict[str, str]) -> str | None:
    target_device = _classify_target(route["target_id"]) if "target_id" in route else None
    explicit_device = _classify_device_id(route["device_id"]) if "device_id" in route else None
    if (
        target_device is not None
        and explicit_device is not None
        and target_device != explicit_device
    ):
        raise ValueError(
            f"contradictory route target_id={route['target_id']} and device_id={route['device_id']}"
        )
    return explicit_device if explicit_device is not None else target_device


def _benchmark_devices_by_key(
    benchmark_rows: tuple[dict[str, str], ...],
) -> dict[tuple[str, str], set[str]]:
    devices: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in benchmark_rows:
        devices[(row["engine_id"], row["backend_id"])].add(row["device"])
    return devices


def _resolve_layout_device(
    identity: str,
    entry: dict[str, str],
    benchmark_devices: dict[tuple[str, str], set[str]],
) -> str:
    inferred = _infer_device(entry)
    if inferred is not None:
        return inferred
    backend_id = entry.get("backend_id", "")
    candidates = benchmark_devices.get((identity, backend_id), set())
    if len(candidates) == 1:
        return next(iter(candidates))
    raise ValueError(
        f"cannot unambiguously classify device for {identity} backend {backend_id or '<missing>'}"
    )


def declared_routes(root: Path, engines: tuple[Engine, ...]) -> dict[str, list[dict[str, str]]]:
    """Join spec package layouts and benchmark route names into complete non-empty route rows."""
    engine_ids = {engine.identity for engine in engines}
    layout_by_engine = _layout_routes(root, engine_ids)
    benchmark_rows = route_records(root)
    unknown_benchmark = sorted({row["engine_id"] for row in benchmark_rows} - engine_ids)
    if unknown_benchmark:
        raise ValueError(
            "route-names.json references unregistered engines: " + ", ".join(unknown_benchmark)
        )
    benchmark_devices = _benchmark_devices_by_key(benchmark_rows)
    merged: dict[str, list[dict[str, str]]] = {}
    for engine in engines:
        identity = engine.identity
        assembled: list[dict[str, str]] = []
        seen_routes: set[tuple[str, str]] = set()
        for layout_route in layout_by_engine[identity]:
            entry = dict(layout_route)
            device = _resolve_layout_device(identity, entry, benchmark_devices)
            entry["device"] = device
            entry.setdefault("target_id", device.lower())
            backend_id = entry.get("backend_id", "")
            if backend_id:
                seen_routes.add((backend_id, device))
            assembled.append(entry)
        assembled.extend(
            {
                "backend_id": row["backend_id"],
                "device": row["device"],
                "target_id": row["device"].lower(),
            }
            for row in benchmark_rows
            if row["engine_id"] == identity
            and (row["backend_id"], row["device"]) not in seen_routes
        )
        if not assembled or any(not entry for entry in assembled):
            raise ValueError("engine has no non-empty declared routes: " + identity)
        merged[identity] = assembled
    return merged


def learning_tokens(root: Path) -> dict[str, str]:
    """Derive learning-task parameters and route count from benchmark settings."""
    settings = load_json_object(root / "benchmarks/learning-task-settings.json")
    model = require_object(settings, "model_configuration", "learning-task-settings.json")
    workload = require_object(settings, "workload_configuration", "learning-task-settings.json")
    step_count = require_int(settings, "step_count", "learning-task-settings.json")
    heldout_batches = require_int(settings, "heldout_batch_count", "learning-task-settings.json")
    batch_size = require_int(workload, "batch_size", "learning-task-settings.json workload")
    min_accuracy = settings.get("minimum_reference_accuracy")
    if isinstance(min_accuracy, bool) or not isinstance(min_accuracy, (int, float)):
        raise ValueError("learning-task-settings.json lacks numeric minimum_reference_accuracy")
    seed_hex = require_string(settings, "parameter_seed", "learning-task-settings.json")
    return {
        "route_count": str(len(route_records(root))),
        "learning_block_count": str(require_int(model, "block_count", "learning model")),
        "learning_model_width": str(require_int(model, "model_width", "learning model")),
        "learning_intermediate_width": str(
            require_int(model, "intermediate_width", "learning model")
        ),
        "learning_loss": require_string(workload, "loss_identity", "learning workload"),
        "learning_batch_size": str(batch_size),
        "learning_step_count": str(step_count),
        "learning_heldout_batches": str(heldout_batches),
        "learning_train_examples": f"{step_count * batch_size:,}",
        "learning_heldout_examples": f"{heldout_batches * batch_size:,}",
        "learning_min_accuracy_pct": f"{float(min_accuracy) * _PERCENT_SCALE:.1f}%",
        "learning_min_accuracy": str(min_accuracy),
        "learning_seed": str(int(seed_hex, 16)),
    }


def tool_version_tokens(root: Path) -> dict[str, str]:
    """Derive pinned auxiliary tool versions from spec/quality-gates.json."""
    gates = load_json_object(root / "spec/quality-gates.json")
    frontdoor = require_object(gates, "frontdoor", "quality-gates.json")
    families = require_object(frontdoor, "families", "quality-gates.json frontdoor")
    rust_family = require_object(families, "rust", "quality-gates.json families")
    cpp_family = require_object(families, "cpp", "quality-gates.json families")
    rust_versions = require_object(rust_family, "tool_versions", "rust family")
    cpp_versions = require_object(cpp_family, "tool_versions", "cpp family")
    return {
        "rust_node_version": require_string(rust_versions, "node", "rust tool_versions"),
        "rust_chromium_version": require_string(
            rust_versions, "chromium-browser", "rust tool_versions"
        ),
        "cpp_host_clang_tidy_version": require_string(
            cpp_versions, "clang-tidy", "cpp tool_versions"
        ),
        "cpp_rocm_clang_tidy_version": require_string(
            cpp_versions, DEFAULT_ROCM_CLANG_TIDY, "cpp tool_versions"
        ),
    }


def implemented_compute_dtypes(root: Path) -> tuple[str, ...]:
    """Load the closed implemented compute/storage dtype denominator from PROTOCOL-001.json."""
    document = load_json_object(root / "spec/decisions/PROTOCOL-001.json")
    normative = require_object(document, "normative_value", "PROTOCOL-001.json")
    capabilities = require_object(normative, "capabilities", "PROTOCOL-001.json normative_value")
    denominator = require_object(
        capabilities, "dtype_denominator", "PROTOCOL-001.json capabilities"
    )
    raw_values = denominator.get("ordered_values")
    if (
        not isinstance(raw_values, list)
        or not raw_values
        or not all(isinstance(item, str) and item.strip() for item in raw_values)
    ):
        raise ValueError("PROTOCOL-001.json dtype_denominator lacks non-empty ordered_values")
    if len(set(raw_values)) != len(raw_values):
        raise ValueError("PROTOCOL-001.json dtype_denominator repeats a dtype")
    return tuple(raw_values)


def template_tokens(root: Path, engine_count: int) -> dict[str, str]:
    """Assemble every registry-derived placeholder available to content pages."""
    tokens = {"engine_count": str(engine_count)}
    tokens.update(learning_tokens(root))
    tokens.update(calibration_tokens(root))
    tokens.update(tool_version_tokens(root))
    return tokens
