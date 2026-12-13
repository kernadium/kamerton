"""The preview results page: one Markdown table generated from the retained result reports.

The first row is the hardware limit; then one row per engine, with its plain name from
benchmarks/route-names.json. The columns are grouped by device, GPU then CPU, and within a device
each network's batch 1 stands next to its large batch; each heading names the network's size and
the batch size, and every cell is a time per forward pass. The page is regenerated from evidence
and never edited by hand: every number sits in the same row as its caveats, including the
reference-check outcome, so a screenshot of a row carries both.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..comparison.identity import is_comparison_report
from ..jsonio import BenchmarkError, JsonObject, sha256_bytes
from ..publication.cli import create_file_once
from ..storage.store import FileStore
from .comparison_anchors import (
    COMPARISON_ANCHORS_PATH,
    UNRANKED_ANCHOR_CAVEAT,
    ComparisonAnchorRoute,
    ComparisonAnchorRow,
    comparison_anchor_routes,
    comparison_anchor_rows,
    verify_anchor_report_identity,
)
from .preview_caveats import (
    UNCHECKED_WORDS,
    agreement_text,
    batch_time_text,
    reference_text,
    report_caveats,
    report_status,
    suspect_line,
    threads_text,
    time_text,
)
from .preview_facts import fact_lines
from .preview_limits import LIMIT_ROW_NAME, LIMIT_RULE, limit_cells, measured_limits_text
from .preview_results import Cell, collect_cells
from .preview_routes import (
    EXECUTION_MODE_CAPTION,
    Network,
    Route,
    benchmark_networks,
    registered_routes,
)

if TYPE_CHECKING:
    from ..hardware_limits.task_limits import DeviceLimits

TITLE_LINE = "Preview results. Numerics are not verified against the reference."
COVERAGE_LINE = (
    "- Reference check: forward pass only; training is covered by the conformance tests "
    "until training is timed."
)
# Device column groups, GPU first.
DEVICES = ("GPU", "CPU")
NO_ROUTE = "no route"


@dataclass(frozen=True, slots=True)
class EngineRow:
    """One engine: its routes by device, named and ordered as route-names.json says."""

    engine_id: str
    routes: dict[str, Route]

    @property
    def name(self) -> str:
        """The engine's plain name; a device whose route has its own name keeps it."""
        names = [self.routes[device].name for device in DEVICES if device in self.routes]
        return " / ".join(dict.fromkeys(names))

    @property
    def table_name(self) -> str:
        """Results-table row label, adding execution-mode marks where declared."""
        names = [self.routes[device].table_name for device in DEVICES if device in self.routes]
        return " / ".join(dict.fromkeys(names))

    @property
    def order(self) -> tuple[int, str]:
        first = min(self.routes.values(), key=lambda route: route.order)
        return first.family_rank, first.name.casefold()


def engine_rows(routes: list[Route]) -> list[EngineRow]:
    """Each engine's routes in one row, ordered by language family and then engine name."""
    grouped: dict[str, dict[str, Route]] = {}
    for route in routes:
        grouped.setdefault(route.engine_id or route.name, {})[route.device] = route
    return sorted(
        (EngineRow(engine, devices) for engine, devices in grouped.items()),
        key=lambda row: row.order,
    )


def build_preview_page(
    root: Path, store: FileStore, limits_selection: Path | None = None
) -> tuple[str, int]:
    """Render the page from the repository's routes, the state root's results and the limits."""
    routes = registered_routes(root)
    networks = benchmark_networks(root)
    cells = collect_cells(store, routes, networks)
    agreements = _agreements(root, routes, networks, cells)
    limits = None
    if limits_selection is not None:
        loader = importlib.import_module("..hardware_limits.task_limits", __package__)
        limits = cast("dict[str, DeviceLimits]", loader.load_device_limits(root, limits_selection))
    page = render_preview_page(routes, networks, cells, agreements, limits=limits)
    if (root / COMPARISON_ANCHORS_PATH).exists():
        anchors = comparison_anchor_routes(root, ranked_routes=routes)
        anchor_cells = collect_cells(
            store,
            [Route(anchor.plan_id, "", anchor.name, anchor.device, 0) for anchor in anchors],
            networks,
        )
        anchor_section = render_comparison_anchor_section(anchors, networks, anchor_cells)
        page = page.rstrip("\n") + "\n\n" + anchor_section
    return page, len(routes)


def _table_header(first_column: str, columns: list[tuple[str, Network]]) -> list[str]:
    return [
        f"| {first_column} | "
        + " | ".join(f"{device}: {network.heading}" for device, network in columns)
        + " | CPU threads used | Caveats |",
        "|" + "---|" * (len(columns) + 3),
    ]


def render_comparison_anchor_section(
    anchors: Sequence[ComparisonAnchorRoute],
    networks: list[Network],
    cells: Mapping[tuple[str, str], Cell],
) -> str:
    """Render unranked comparison anchors side-by-side in a separate table below ranked rows."""
    for anchor in anchors:
        for network in networks:
            cell = cells[anchor.plan_id, network.label]
            if cell.report is not None:
                verify_anchor_report_identity(anchor, cell.report, bundle=cell.bundle)
    columns = [(device, network) for device in DEVICES for network in networks]
    header = [
        "## Comparison anchors (unranked)",
        "",
        *_table_header("Comparison anchor (unranked)", columns),
    ]
    rows = [_row(row, columns, cells, {}) for row in comparison_anchor_rows(anchors)]
    return "\n".join([*header, *rows, ""])


def _agreements(
    root: Path, routes: list[Route], networks: list[Network], cells: dict[tuple[str, str], Cell]
) -> dict[str, JsonObject]:
    """Each network's cross-engine agreement; the reference is imported only here."""
    module = importlib.import_module("..forward_session.reference_agreement", __package__)
    agreements: dict[str, JsonObject] = {}
    for network in networks:
        bundles = {
            route.plan_id: bundle
            for route in routes
            if (bundle := cells[route.plan_id, network.label].bundle) is not None
        }
        agreement = module.cross_engine_agreement(root, bundles)
        if agreement is not None:
            agreements[network.label] = agreement
    return agreements


def render_preview_page(
    routes: list[Route],
    networks: list[Network],
    cells: dict[tuple[str, str], Cell],
    agreements: Mapping[str, JsonObject] | None = None,
    *,
    limits: Mapping[str, DeviceLimits] | None = None,
) -> str:
    agreed = {} if agreements is None else dict(agreements)
    shown = [cell for cell in cells.values() if cell.report is not None]
    if any(cell.report is not None and is_comparison_report(cell.report) for cell in shown):
        raise BenchmarkError(
            "BENCH_COMPARISON_ANCHOR", "unranked comparison in ranked engine results"
        )
    suspects = [
        suspect_line(label, agreement)
        for label, agreement in agreed.items()
        if agreement["reference_suspect"] is True
    ]
    columns = [(device, network) for device in DEVICES for network in networks]
    header = _table_header("Engine", columns)
    limit_row = [
        LIMIT_ROW_NAME,
        *limit_cells(columns, routes, limits),
        "not applicable",
        measured_limits_text(limits),
    ]
    rows = [_row(row, columns, cells, agreed) for row in engine_rows(routes)]
    footer = (
        "Generated by `./kamerton bench preview-page` from the retained result reports; "
        "regenerate it, never edit it by hand."
    )
    facts = [*fact_lines(shown), COVERAGE_LINE, LIMIT_RULE, *suspects]
    return "\n".join(
        [
            TITLE_LINE,
            "",
            *facts,
            "",
            *header,
            _line(limit_row),
            *rows,
            "",
            EXECUTION_MODE_CAPTION,
            "",
            footer,
            "",
        ]
    )


def _row(
    row: EngineRow | ComparisonAnchorRow,
    columns: list[tuple[str, Network]],
    cells: Mapping[tuple[str, str], Cell],
    agreements: Mapping[str, JsonObject],
) -> str:
    present = [
        (device, network, row.routes[device], cells[row.routes[device].plan_id, network.label])
        for device, network in columns
        if device in row.routes
    ]
    times = [
        _time_cell(network, cells[row.routes[device].plan_id, network.label])
        if device in row.routes
        else NO_ROUTE
        for device, network in columns
    ]
    threads = (
        _per_network(
            [
                (network, "no result" if cell.report is None else threads_text(cell.report))
                for device, network, _route, cell in present
                if device == "CPU"
            ]
        )
        if "CPU" in row.routes
        else "not applicable"
    )
    prefix = [UNRANKED_ANCHOR_CAVEAT] if isinstance(row, ComparisonAnchorRow) else []
    caveats = prefix + [
        f"{device} {network.label}: "
        + "; ".join(
            _cell_caveats(
                cell,
                None
                if isinstance(row, ComparisonAnchorRow)
                else agreement_text(agreements.get(network.label), route.plan_id),
            )
        )
        for device, network, route, cell in present
    ]
    return _line([row.table_name, *times, threads, "<br>".join(caveats)])


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(_escaped(cells)) + " |"


def _time_cell(network: Network, cell: Cell) -> str:
    """The time, or the short status that says why there is none; never another batch's time."""
    if cell.report is None:
        return cell.status or ("not chosen" if network.plan_suffix is None else "no result")
    if network.large and network.batch_size is not None:
        return batch_time_text(cell.report, network.batch_size)
    shown = time_text(cell.report)
    if shown != "not shown":
        return shown
    return report_status(cell.report) or shown


def _cell_caveats(cell: Cell, agreement: str | None = None) -> list[str]:
    caveats = [str(cell.missing)] if cell.report is None else _checked(cell.report, cell)
    caveats += [] if agreement is None or cell.report is None else [agreement]
    return caveats + ([] if cell.correctness is None else [cell.correctness])


def _checked(report: JsonObject, cell: Cell) -> list[str]:
    """The report's caveats, with its reference-check line in place of 'not checked'."""
    caveats = report_caveats(report)
    reference = reference_text(cell.reference)
    if UNCHECKED_WORDS not in caveats:
        return [*caveats, reference]
    return [reference if text == UNCHECKED_WORDS else text for text in caveats]


def _per_network(values: list[tuple[Network, str]]) -> str:
    texts = {text for _network, text in values}
    if len(texts) == 1:
        return texts.pop()
    return "<br>".join(f"{network.label}: {text}" for network, text in values)


def _escaped(cells: list[str]) -> list[str]:
    return [cell.replace("|", "\\|") for cell in cells]


def write_page(path: Path, text: str) -> JsonObject:
    """Create the page once; an existing file is refused, never overwritten."""
    payload = text.encode("utf-8")
    create_file_once(path, payload)
    return {
        "path": str(path.absolute()),
        "byte_count": len(payload),
        "sha256": sha256_bytes(payload),
    }


def _preview_page_command(
    arguments: argparse.Namespace, root: Path, store: FileStore
) -> JsonObject:
    text, route_count = build_preview_page(root, store, arguments.hardware_limits)
    return {
        "kind": "preview_page",
        **write_page(arguments.page_path, text),
        "route_count": route_count,
    }


def register_preview_page_command[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: Callable[..., None]
) -> None:
    parser = commands.add_parser(
        "preview-page",
        help=(
            "write the preview results Markdown table from retained reports. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    parser.add_argument(
        "--output",
        dest="page_path",
        type=Path,
        required=True,
        help="created once; never replaced",
    )
    parser.add_argument(
        "--hardware-limits",
        type=Path,
        help="selection of acquired hardware-limit probe reports (kamerton.hardware-limit-"
        "selection/v1); without it the limit row says the limits are not measured",
    )
    finish(parser, "preview-page", _preview_page_command)
