"""The preview page's top lines: machine, engine CPU set, run dates and source commits.

Each line reads what the shown reports recorded at session start; a report from before those
records existed is counted and named as older, never filled in from today's machine.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from ..jsonio import JsonObject, require_array, require_object
from .preview_results import Cell

NOT_RECORDED = "not recorded in the result reports"
# contract: twelve hexadecimal digits name a commit or tree unambiguously in this repository.
_SHORT_IDENTITY = 12


def fact_lines(shown: list[Cell]) -> list[str]:
    reports = [cell.report for cell in shown if cell.report is not None]
    days = sorted(
        datetime.fromtimestamp(cell.started_unix_ms / 1000, tz=UTC).date().isoformat()
        for cell in shown
        if cell.started_unix_ms is not None
    )
    return [
        "- Machine: " + _machine_line(reports) + ".",
        "- CPU set the engines ran on: " + _recorded(reports, _cpu_set_text) + ".",
        "- Runs started: "
        + (f"{days[0]} to {days[-1]} (UTC)" if days else "no timing result yet")
        + ".",
        "- Source commits: " + _source_line(reports) + ".",
        "- Times are the median over the timed sessions, in milliseconds per forward pass, "
        "to three significant figures.",
    ]


def _machine_line(reports: list[JsonObject]) -> str:
    if not any(isinstance(report.get("machine"), dict) for report in reports):
        return f"CPU and GPU model {NOT_RECORDED}"
    gpus = sorted({text for report in reports if (text := _gpu_text(report))})
    return "CPU " + _recorded(reports, _cpu_text) + "; GPU " + (" or ".join(gpus) or NOT_RECORDED)


def _recorded(reports: list[JsonObject], read: Callable[[JsonObject], str | None]) -> str:
    """Distinct recorded texts, and how many reports predate the record."""
    texts = [read(report) for report in reports]
    found = sorted({str(text) for text in texts if text})
    if not found:
        return NOT_RECORDED
    missing = sum(1 for text in texts if not text)
    note = (
        ""
        if missing == 0
        else f" ({missing} older report{'s do' if missing > 1 else ' does'} not record it)"
    )
    return " or ".join(found) + note


def _machine(report: JsonObject) -> JsonObject | None:
    machine = report.get("machine")
    return machine if isinstance(machine, dict) else None


def _cpu_text(report: JsonObject) -> str | None:
    machine = _machine(report)
    if machine is None:
        return None
    models = require_array(machine["cpu_model_names"], "CPU model names")
    names = "; ".join(str(name) for name in models) or "model not recorded"
    counts = [
        f"{machine['physical_core_count']} cores" if machine["physical_core_count"] else "",
        f"{machine['logical_cpu_count']} logical CPUs" if machine["logical_cpu_count"] else "",
    ]
    shown = ", ".join(count for count in counts if count)
    return f"{names} ({shown})" if shown else names


def _gpu_text(report: JsonObject) -> str | None:
    machine = _machine(report)
    gpu = None if machine is None else machine.get("gpu")
    if not isinstance(gpu, dict):
        return None
    files = require_object(gpu["identity_files"], "GPU identity files")

    def value(name: str) -> str | None:
        sensor = require_object(files[name], name)
        return str(sensor["value"]) if sensor.get("status") == "observed" else None

    product = value("product_name")
    if product is not None:
        return product
    vendor, device, revision = value("vendor"), value("device"), value("revision")
    if vendor is None or device is None:
        return None
    pci = f"PCI device {vendor.removeprefix('0x')}:{device.removeprefix('0x')}"
    return pci if revision is None else f"{pci} revision {revision.removeprefix('0x')}"


def _cpu_set_text(report: JsonObject) -> str | None:
    """'CPUs 16-31: 8 of 16 cores' from the recorded engine CPU set and the machine."""
    cpu_set = report.get("engine_cpu_set")
    machine = _machine(report)
    if isinstance(cpu_set, dict):
        cores, total = cpu_set["physical_core_count"], (machine or {}).get("physical_core_count")
        if cores and total:
            return f"CPUs {cpu_set['cpus']}: {cores} of {total} cores"
        return f"CPUs {cpu_set['cpus']} ({cpu_set['cpu_count']} logical CPUs)"
    threads = report.get("engine_thread_use")
    recorded = None if threads is None else require_object(threads, "thread use").get("cpu_set")
    if recorded is None:
        return None
    cpus = require_object(recorded, "CPU set")
    return f"CPUs {cpus['cpus']} ({cpus['cpu_count']} logical CPUs)"


def _source_line(reports: list[JsonObject]) -> str:
    commits = _recorded(reports, _commit_text)
    trees = sorted(
        {
            str(identity["source_tree"])[:_SHORT_IDENTITY]
            for report in reports
            if (identity := require_object(report["route_identity"], "route identity")).get(
                "source_tree"
            )
        }
    )
    return commits + ("; source trees: " + ", ".join(trees) if trees else "")


def _commit_text(report: JsonObject) -> str | None:
    """The checkout commit, marked when its files differ from the source the run bound."""
    checkout = report.get("source_checkout")
    if isinstance(checkout, dict) and checkout.get("commit"):
        commit = str(checkout["commit"])[:_SHORT_IDENTITY]
        if checkout.get("commit_matches_bound_source") is False:
            return commit + " (measured source differs from this commit)"
        return commit
    release = require_object(report["route_identity"], "route identity").get("source_commit")
    return str(release)[:_SHORT_IDENTITY] if release else None
