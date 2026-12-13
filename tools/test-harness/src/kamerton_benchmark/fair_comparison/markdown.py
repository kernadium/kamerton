"""Deterministic Markdown fair-comparison table renderer for training reports."""

from __future__ import annotations

from ..jsonio import JsonObject, JsonValue, require_array, require_integer, require_object
from ..preview.preview_routes import EXECUTION_MODE_CAPTION, format_route_table_name

_BY_MIB = 1024 * 1024
_MAXIMUM_MEMORY_BYTES = (1 << 63) - 1


def _format_bytes_mib(value: JsonValue) -> str:
    if not isinstance(value, int):
        return "not recorded"
    return f"{value / _BY_MIB:.1f} MiB ({value} B)"


def _format_versions(versions: JsonObject) -> str:
    if versions["status"] != "recorded":
        return "not recorded"
    parts: list[str] = []
    runtime = versions.get("runtime")
    runtime_version = versions.get("runtime_version")
    if isinstance(runtime, str):
        parts.append(
            f"{runtime} {runtime_version}" if isinstance(runtime_version, str) else runtime
        )
    for item in require_array(versions["components"], "components"):
        entry = require_object(item, "component")
        parts.append(f"{entry['name']}={entry['version']}")
    return ", ".join(parts) if parts else "recorded"


def _format_threads(threads: JsonObject) -> str:
    if threads["status"] != "recorded":
        return "not recorded"
    cores = threads.get("machine_physical_core_count")
    cpus = threads.get("allocated_cpu_set")
    pieces: list[str] = []
    if isinstance(cores, int):
        pieces.append(f"{cores} physical cores")
    if isinstance(cpus, str):
        pieces.append(f"cpuset={cpus}")
    raw_controls = threads.get("configured_thread_controls")
    if isinstance(raw_controls, dict):
        environment = require_array(raw_controls["environment"], "thread controls environment")
        if environment:
            formatted_env = [
                f"{entry['name']}={entry['value']}"
                for entry in (require_object(item, "thread env entry") for item in environment)
            ]
            pieces.append(", ".join(formatted_env))
        argv = require_array(raw_controls["argv"], "thread controls argv")
        if argv:
            pieces.append("argv=" + " ".join(str(item) for item in argv))
    return "; ".join(pieces) if pieces else "recorded"


def _format_compile_warmup(row: JsonObject) -> str:
    raw_times = row.get("step_times")
    if not isinstance(raw_times, dict):
        return "n/a"
    if raw_times.get("compile_and_warmup_separated") is not True:
        return "not separated (startup-inclusive)"
    return "separated"


def _format_step_estimate(row: JsonObject) -> str:
    raw_times = row.get("step_times")
    if not isinstance(raw_times, dict):
        return str(row["status"])
    median = raw_times.get("median_step_ns")
    if median is None:
        return str(row["status"])
    qualifier = (
        "post-warmup"
        if raw_times.get("compile_and_warmup_separated") is True
        else "startup-inclusive"
    )
    return f"{median} ns ({qualifier})"


def _format_main_memory(memory: JsonObject) -> str:
    main = require_object(memory["main_memory"], "main_memory")
    if main["status"] != "observed":
        return str(main["status"])
    reading = main.get("process_high_water")
    if isinstance(reading, dict) and reading.get("status") == "observed":
        return f"HWM {_format_bytes_mib(reading.get('value_bytes'))}"
    return "observed"


def _format_gpu_memory(memory: JsonObject) -> str:
    gpu = require_object(memory["gpu_memory"], "gpu_memory")
    if gpu["status"] == "not_applicable":
        return "not_applicable"
    graphics = gpu.get("graphics_memory")
    if gpu["status"] == "observed" and isinstance(graphics, dict):
        vram = require_integer(
            graphics.get("vram_bytes"), 0, _MAXIMUM_MEMORY_BYTES, "gpu vram_bytes"
        )
        gtt = require_integer(graphics.get("gtt_bytes"), 0, _MAXIMUM_MEMORY_BYTES, "gpu gtt_bytes")
        return (
            f"VRAM {_format_bytes_mib(vram)} / GTT {_format_bytes_mib(gtt)} "
            "(per-process drm-fdinfo)"
        )
    if isinstance(graphics, dict) and graphics.get("status") == "observed":
        return "not_recorded (device-wide only; not per-process)"
    return str(gpu["status"])


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _common_row_fields(row: JsonObject) -> tuple[tuple[str, ...], JsonObject, JsonObject]:
    context = require_object(row["fair_comparison"], "fair_comparison")
    memory = require_object(context["external_memory"], "external_memory")
    prefix = (
        format_route_table_name(str(row["name"]), row.get("execution_mode")),
        str(row["device"]),
        str(row["point_id"]),
        _format_versions(require_object(context["framework_versions"], "versions")),
        _format_threads(require_object(context["compute_threads"], "threads")),
        _format_compile_warmup(row),
        _format_step_estimate(row),
    )
    return prefix, context, memory


def _format_table_row(cells: tuple[str, ...]) -> str:
    return "| " + " | ".join(_escape_cell(cell) for cell in cells) + " |"


def _comparison_markdown_lines(rows: list[JsonValue]) -> list[str]:
    header = (
        "| Comparison anchor (unranked) | Device | Point | Framework Versions | "
        "Physical Cores & Threads | Compile / Warm-up | Step Estimate | "
        "Training Proof Scope | External Main Memory | External GPU Memory |"
    )
    divider = "|---|---|---|---|---|---|---|---|---|---|"
    lines = ["", "## Comparison anchors (unranked)", "", header, divider]
    for item in rows:
        row = require_object(item, "comparison training report row")
        prefix, _context, memory = _common_row_fields(row)
        lines.append(
            _format_table_row(
                (
                    *prefix,
                    str(row["training_proof_scope"]),
                    _format_main_memory(memory),
                    _format_gpu_memory(memory),
                )
            )
        )
    return lines


def render_training_fair_comparison_markdown(document: JsonObject) -> str:
    """Render a deterministic Markdown table keeping main and GPU memory separate."""
    header = (
        "| Route | Device | Point | Framework Versions | Physical Cores & Threads | "
        "Compile / Warm-up | Step Estimate | External Main Memory | "
        "External GPU Memory | Backward Strategy & Stated Reason |"
    )
    divider = "|---|---|---|---|---|---|---|---|---|---|"
    lines = [header, divider]
    for item in require_array(document["rows"], "rows"):
        row = require_object(item, "training report row")
        prefix, context, memory = _common_row_fields(row)
        reasons = require_object(context["design_reasons"], "design_reasons")
        strategy = f"{reasons['backward_mode']}: {reasons['backward_reason']}"
        lines.append(
            _format_table_row(
                (*prefix, _format_main_memory(memory), _format_gpu_memory(memory), strategy)
            )
        )
    lines.extend(["", EXECUTION_MODE_CAPTION])
    comparison_raw = document.get("comparison_rows")
    if comparison_raw is not None:
        comparison_rows = require_array(comparison_raw, "comparison_rows")
        if comparison_rows:
            lines.extend(_comparison_markdown_lines(comparison_rows))
    return "\n".join(lines) + "\n"


__all__ = ["render_training_fair_comparison_markdown"]
