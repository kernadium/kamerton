"""The large-batch trial report: examples per second per route, network and trial batch.

The trial's results inform the choice of each network's large batch; this report never chooses
one and is not a page column. For every route and network it shows each trial batch's examples
per second, or the short status of a run that has none, and whether examples per second was still
growing at the largest trial batch measured: the gain per doubling of the batch between the two
largest measured sizes, flagged when above the 10 percent threshold. A flag at the largest trial
size says the trial should extend upward before choosing a size, not which size to take.
"""

from __future__ import annotations

import argparse
import importlib
import math
import re
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import JsonObject, JsonValue, require_object, require_string
from ..storage.store import FileStore
from .preview_caveats import significant_text
from .preview_page import write_page
from .preview_results import Cell, collect_cells
from .preview_routes import Network, Route, format_route_table_name, registered_routes

if TYPE_CHECKING:
    from ..forward_session.workload_profile import WorkloadProfile

PROFILES = Path("benchmarks/profiles")
_TRIAL_PROFILE = re.compile(r"(network-[0-9]+)-batch([0-9]+)\.json\Z")
# contract: what "still growing" means here: the last doubling of the batch still gained more
# than 10 percent examples per second. An observation, not a rule.
GROWTH_PER_DOUBLING = Decimal("0.10")
# A gain needs two measured trial batches.
_MINIMUM_POINTS = 2


def trial_networks(root: Path) -> dict[str, list[Network]]:
    """Each network's trial columns, one per committed profile above batch 1, by batch size."""
    loader = importlib.import_module("..forward_session.workload_profile", __package__)
    columns: dict[str, list[Network]] = {}
    for path in sorted((root / PROFILES).iterdir()):
        matched = _TRIAL_PROFILE.match(path.name)
        if matched is None or int(matched.group(2)) == 1:
            continue
        profile = cast(
            "WorkloadProfile", loader.load_workload_profile(root, path.relative_to(root))
        )
        label = f"Network {profile.network_id.removeprefix('network_')}"
        columns.setdefault(label, []).append(
            Network(
                f"{label}, batch {profile.batch_size}",
                profile.diagnostic_id,
                profile.batch_size,
                large=True,
            )
        )
    return {
        label: sorted(networks, key=lambda network: int(network.batch_size or 0))
        for label, networks in sorted(columns.items())
    }


def examples_per_second(cell: Cell, batch_size: int) -> Decimal | None:
    if cell.report is None:
        return None
    speed = require_object(cell.report["inference_speed"], "inference speed")
    if speed["status"] != "observed":
        return None
    return (
        Decimal(batch_size)
        * Decimal(1_000_000_000)
        / Decimal(require_string(speed["median_ns"], "median time"))
    )


def growth(points: list[tuple[int, Decimal]], largest: int) -> JsonObject:
    """Gain per doubling between the two largest measured batches, and whether it still grows."""
    if len(points) < _MINIMUM_POINTS:
        return {"status": "not_assessed", "reason": "fewer than two trial batches measured"}
    (lower, slower), (upper, faster) = sorted(points)[-_MINIMUM_POINTS:]
    # The rate ratio spread evenly over the doublings between the two batch sizes.
    gain = float(faster / slower) ** (1 / math.log2(upper / lower)) - 1
    per_doubling = Decimal(repr(gain)).quantize(Decimal("0.001"))
    return {
        "status": "assessed",
        "from_batch": lower,
        "to_batch": upper,
        "gain_per_doubling": str(per_doubling),
        "still_growing": per_doubling > GROWTH_PER_DOUBLING,
        "at_largest_trial_batch": upper == largest,
    }


def trial_rows(root: Path, store: FileStore) -> tuple[list[int], list[JsonObject]]:
    """Every route on every network: its trial points and its growth at the largest one."""
    routes, columns = registered_routes(root), trial_networks(root)
    cells = collect_cells(store, routes, [network for row in columns.values() for network in row])
    rows = [
        _row(route, label, networks, cells)
        for route in routes
        for label, networks in columns.items()
    ]
    batches = sorted({int(network.batch_size or 0) for row in columns.values() for network in row})
    return batches, rows


def _row(
    route: Route, label: str, networks: list[Network], cells: dict[tuple[str, str], Cell]
) -> JsonObject:
    shown: list[JsonValue] = []
    measured: list[tuple[int, Decimal]] = []
    for network in networks:
        batch = int(network.batch_size or 0)
        cell = cells[route.plan_id, network.label]
        rate = examples_per_second(cell, batch)
        if rate is not None:
            measured.append((batch, rate))
        shown.append(_point_text(cell, rate))
    largest = max((int(network.batch_size or 0) for network in networks), default=0)
    row: JsonObject = {
        "route": route.name,
        "device": route.device,
        "network": label,
        "points": shown,
        "growth": growth(measured, largest),
    }
    if route.execution_mode is not None:
        row["execution_mode"] = route.execution_mode
    return row


def _point_text(cell: Cell, rate: Decimal | None) -> str:
    if rate is not None:
        return f"{significant_text(rate)} examples/s"
    if cell.report is None:
        return cell.status or ("no result" if cell.missing == "no run yet" else "failed")
    return "not shown"


def render_trial(batches: list[int], rows: list[JsonObject]) -> str:
    header = [
        "Large-batch trial: examples per second by batch size. Use this report to select "
        "each network's large batch; the report does not choose one.",
        "",
        "| Engine | Device | Network | "
        + " | ".join(f"batch {batch}" for batch in batches)
        + " | Still growing at the largest batch? |",
        "|" + "---|" * (len(batches) + 4),
    ]
    lines = [
        "| "
        + " | ".join(
            [
                format_route_table_name(str(row["route"]), row.get("execution_mode")),
                str(row["device"]),
                str(row["network"]),
            ]
            + [str(point) for point in _list(row["points"])]
            + [_growth_text(require_object(row["growth"], "growth"))]
        )
        + " |"
        for row in rows
    ]
    return "\n".join([*header, *lines, ""])


def _list(value: JsonValue) -> list[JsonValue]:
    return value if isinstance(value, list) else []


def _growth_text(value: JsonObject) -> str:
    if value["status"] != "assessed":
        return "not assessed: " + str(value["reason"])
    gain = f"{Decimal(str(value['gain_per_doubling'])) * 100:.1f}% per doubling"
    span = f"from batch {value['from_batch']} to {value['to_batch']}"
    if value["at_largest_trial_batch"] is not True:
        return f"largest trial batch not measured; {gain} {span}"
    return ("yes" if value["still_growing"] is True else "no") + f": {gain} {span}"


def _trial_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    batches, rows = trial_rows(root, store)
    written = write_page(arguments.page_path, render_trial(batches, rows))
    return {"kind": "batch_trial", **written, "row_count": len(rows)}


def register_batch_trial_command[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: Callable[..., None]
) -> None:
    parser = commands.add_parser(
        "batch-trial",
        help=(
            "write the large-batch trial report (examples per second by batch). "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    parser.add_argument("--output", dest="page_path", type=Path, required=True, help="created once")
    finish(parser, "batch-trial", _trial_command)
