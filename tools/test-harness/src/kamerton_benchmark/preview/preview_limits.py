"""The preview page's measured-reference row: one measured reference per task.

Each column is one task, a network at a batch size on one device; its cell is the measured
reference time per forward pass from hardware_limits/task_limits.py, with the resource that
bounds it. The row's last cell shows the measured reference probe rates themselves. Without a
selection of verified probe runs every cell says the measured reference is not measured.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from decimal import Decimal
from types import ModuleType
from typing import TYPE_CHECKING, cast

from ..hardware_limits.ceiling_math import format_tflops
from ..jsonio import JsonObject, require_object
from .preview_caveats import significant_text
from .preview_routes import Network, Route

if TYPE_CHECKING:
    from ..hardware_limits.task_limits import DeviceLimits
    from ..hardware_limits.work_model.model_types import FloatFormat

LIMIT_ROW_NAME = "Measured reference"
LIMIT_RULE = (
    "- Machine references: each network, batch and device can show a theoretical physical limit "
    "computed from cited vendor specifications (matrix work divided by vendor peak compute, or "
    "moved bytes divided by vendor off-chip bandwidth) and a measured reference from "
    "output-checked probes on the test machine. The theoretical part is blank when no applicable "
    "vendor figure supports it. For a task that fits in cache, off-chip bandwidth does not supply "
    "a theoretical figure. Forward work counts are matrix work only (a lower bound); training "
    "uses a serial two-phase model. A measured reference is not a physical ceiling, so an engine "
    "may exceed it and percentages are never clipped. A time faster than the theoretical physical "
    "limit is a measurement error shown only in the row's details (never ranked or shown as a "
    "headline time); a measured reference faster than the physical limit is rejected, and the row "
    "says so; "
    "and when two or more engines beat a measured reference, the label goes on the reference "
    "and on the percentages computed from it while the engines keep their times and places and "
    "the reference is measured again."
)
NOT_MEASURED = "not measured"
_MILLISECONDS = Decimal(1000)
_TERA = Decimal(10) ** 12
_GIGA = Decimal(10) ** 9
_MEGA = Decimal(10) ** 6


def limit_cells(
    columns: list[tuple[str, Network]],
    routes: list[Route],
    limits: Mapping[str, DeviceLimits] | None,
) -> list[str]:
    """One cell per (device, network) column."""
    return [_limit_cell(device, network, routes, limits) for device, network in columns]


def _limit_cell(
    device: str,
    network: Network,
    routes: list[Route],
    limits: Mapping[str, DeviceLimits] | None,
) -> str:
    if network.large and network.batch_size is None:
        return "not chosen"
    selected = None if limits is None else limits.get(device)
    formats = {route.compute_dtype for route in routes if route.device == device}
    if selected is None or network.model is None or network.batch_size is None:
        return NOT_MEASURED
    if len(formats) != 1:
        return "not one number format on this device"
    tasks = _task_limits_module()
    work = tasks.forward_work(network.model, network.batch_size, cast("FloatFormat", formats.pop()))
    return limit_text(cast(JsonObject, tasks.task_limit(work, selected)))


def limit_text(limit: JsonObject) -> str:
    """'0.0423 ms (cache bandwidth)', 'at least 1.20 ms (compute; memory not measured)'."""
    if limit["status"] == "not_measured":
        return "not measured: " + "; ".join(
            str(require_object(limit[name], name)["reason"]) for name in ("compute", "memory")
        )
    shown = significant_text(Decimal(str(limit["seconds"])) * _MILLISECONDS) + " ms"
    if limit["status"] == "measured":
        return f"{shown} ({limit['bound_by']})"
    missing = next(
        str(require_object(limit[name], name)["resource"])
        for name in ("compute", "memory")
        if require_object(limit[name], name)["status"] != "measured"
    )
    return f"at least {shown} ({limit['bound_by']}; {missing} not measured)"


def measured_limits_text(limits: Mapping[str, DeviceLimits] | None) -> str:
    """The measured reference rates each device's cells use: matrix peaks and copy bandwidths."""
    if not limits:
        return "no measured reference probe runs selected"
    return "<br>".join(
        f"{device}: " + "; ".join(_device_rates(limits[device])) for device in sorted(limits)
    )


def _device_rates(limits: DeviceLimits) -> list[str]:
    return sorted(
        {
            f"{rung.matrix_format.operand.upper()} matrix "
            f"{format_tflops(Decimal(rung.operations_per_second) / _TERA)}"
            for rung in limits.rungs
        }
        | {
            f"copy of {significant_text(Decimal(rung.memory_working_set_bytes) / _MEGA)} MB "
            f"{significant_text(Decimal(rung.memory_bytes_per_second) / _GIGA)} GB/s"
            for rung in limits.rungs
        }
    )


def _task_limits_module() -> ModuleType:
    """Loaded on use, so a page without hardware limits never imports the probe verifiers."""
    return importlib.import_module("..hardware_limits.task_limits", __package__)
