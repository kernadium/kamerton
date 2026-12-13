"""Readable machine-reference text, error details, footnotes, and ceiling audit helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Final

from kamerton_benchmark.hardware_limits.ceiling_math import format_tflops
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object
from kamerton_benchmark.preview.preview_limits import LIMIT_RULE

from .escalations import audit_ceiling_rows
from .formatting import format_duration, format_percent

MACHINE_REFERENCES_NOTE: Final[str] = LIMIT_RULE.removeprefix("- ")
PHYSICAL_LIMIT_HEADLINE: Final[str] = (
    "Not measured: measurement error (faster than the chip's physical limit)"
)
_ONE: Final = Decimal("1")
_NS_PER_SECOND: Final = Decimal("1000000000")


def _format_theoretical_part(theoretical: JsonObject) -> str | None:
    if theoretical.get("status") != "available":
        return None
    raw_share = theoretical.get("utilization_share")
    if not isinstance(raw_share, str):
        return None
    pct = format_percent(Decimal(raw_share), threshold=_ONE)
    bound = str(theoretical["bound_by"])
    return f"{pct} of theoretical ({bound})"


def _format_measured_part(
    measured: JsonObject, *, beaten_by_engines: tuple[str, ...] = ()
) -> str | None:
    if measured.get("status") not in {"measured", "partial"}:
        return None
    raw_share = measured.get("utilization_share")
    if not isinstance(raw_share, str):
        return None
    pct = format_percent(Decimal(raw_share), threshold=_ONE)
    bound = str(measured["bound_by"])
    prefix = "at least " if measured.get("status") == "partial" else ""
    base = f"{prefix}{pct} of measured reference ({bound})"
    if beaten_by_engines:
        return (
            f"{base} (reference beaten by {len(beaten_by_engines)} engines; re-measure reference)"
        )
    return base


@dataclass(frozen=True, slots=True)
class RowCeilingFlags:
    """Audit flags affecting how one row's machine reference is formatted."""

    engine_exceeds_theoretical: bool = False
    measured_exceeds_theoretical: bool = False
    beaten_by_engines: tuple[str, ...] = ()


def format_machine_reference(
    reference: JsonObject | None,
    *,
    compute_point: bool,
    reached_tflops: str | None,
    flags: RowCeilingFlags | None = None,
) -> str:
    """Format a validated optional machine_reference object into plain reader cell text."""
    resolved = RowCeilingFlags() if flags is None else flags
    if resolved.engine_exceeds_theoretical:
        return "not measured (measurement error: faster than physical limit)"
    tflops_text = (
        f"{format_tflops(Decimal(reached_tflops))} (matrix work)"
        if compute_point and isinstance(reached_tflops, str)
        else None
    )
    if reference is None:
        return f"not measured; {tflops_text}" if tflops_text is not None else "not measured"
    theoretical = require_object(reference["theoretical"], "theoretical")
    measured = require_object(reference["measured_reference"], "measured_reference")
    theo_text = _format_theoretical_part(theoretical)
    meas_text = (
        "measured reference rejected: faster than the physical limit"
        if resolved.measured_exceeds_theoretical
        else _format_measured_part(measured, beaten_by_engines=resolved.beaten_by_engines)
    )
    if theo_text is None and meas_text is None:
        return f"not measured; {tflops_text}" if tflops_text is not None else "not measured"
    parts = [theo_text] if theo_text is not None else []
    parts.append(meas_text if meas_text is not None else "measured reference not measured")
    if tflops_text is not None:
        parts.append(tflops_text)
    return "; ".join(parts)


def physical_limit_error_detail(
    *,
    engine: str,
    device: str,
    point: str,
    observed_display: str,
    reference: JsonObject,
) -> dict[str, object]:
    """Build row-detail metadata for a time faster than the chip's physical limit."""
    theoretical = require_object(reference["theoretical"], "theoretical")
    formula = theoretical.get("formula")
    return {
        "kind": "faster_than_physical_limit",
        "label": "measurement error",
        "engine": engine,
        "device": device,
        "point": point,
        "observed_display": observed_display,
        "physical_limit_seconds": str(theoretical["reference_seconds"]),
        "bound_by": str(theoretical["bound_by"]),
        "utilization_share": str(theoretical["utilization_share"]),
        "formula": str(formula) if isinstance(formula, str) else None,
    }


def format_physical_limit_error_line(detail: Mapping[str, object]) -> str:
    """Format one row's measurement-error detail bullet without publishing a headline time."""
    limit_ns = Decimal(str(detail["physical_limit_seconds"])) * _NS_PER_SECOND
    limit_text = format_duration(limit_ns)
    pct = format_percent(Decimal(str(detail["utilization_share"])), threshold=_ONE)
    formula = detail.get("formula")
    formula_text = f"; computed from {formula}" if isinstance(formula, str) and formula else ""
    return (
        f"- **Measurement error ({detail['engine']}, {detail['device']}, {detail['point']}):** "
        f"observed {detail['observed_display']}, faster than the chip's physical limit of "
        f"{limit_text} ({detail['bound_by']}, {pct} of theoretical limit{formula_text}). "
        "Excluded from headlines and ranking."
    )


def beaten_reference_footnotes(
    beaten_points: Mapping[tuple[str, str], tuple[str, ...]],
) -> tuple[str, ...]:
    """Label each measured reference beaten by two or more engines for re-measurement."""
    return tuple(
        f"Measured reference flagged ({device}, {point}): beaten by {len(engines)} engines "
        f"({', '.join(engines)}); percentages computed from this reference are labeled and "
        "the reference must be measured again."
        for (device, point), engines in sorted(beaten_points.items())
    )


def _format_source_link(title: str, url: str, date: str, *, is_archive_capture: bool) -> str:
    dated = f"Internet Archive capture {date}" if is_archive_capture else f"retrieved {date}"
    return f"[{title}]({url}) ({dated})"


def _theoretical_sources_text(theoretical: JsonObject) -> tuple[tuple[str, ...], str]:
    links: list[str] = []
    key_parts: list[str] = []
    for item in require_array(theoretical["sources"], "theoretical sources"):
        entry = require_object(item, "theoretical source")
        title, url, date = str(entry["title"]), str(entry["url"]), str(entry["date"])
        archived = bool(entry["is_archive_capture"])
        links.append(_format_source_link(title, url, date, is_archive_capture=archived))
        key_parts.append(f"{title}|{url}|{date}|{archived}")
    label = "sources" if len(links) > 1 else "source"
    return tuple(key_parts), f"{label}: {', '.join(links)}"


def machine_ceiling_footnotes(references: Sequence[JsonObject | None]) -> tuple[str, ...]:
    """Collect deduplicated derived-formula and FP16-context footnotes across displayed rows."""
    derived_notes: dict[tuple[str, ...], str] = {}
    fp16_notes: dict[tuple[str, str, str, str, bool], str] = {}
    for reference in references:
        if reference is None:
            continue
        theoretical = require_object(reference["theoretical"], "theoretical")
        if theoretical.get("status") == "available" and theoretical.get("source_kind") == "derived":
            formula = str(theoretical["formula"])
            src_key, src_text = _theoretical_sources_text(theoretical)
            derived_notes[(formula, *src_key)] = (
                f"Theoretical bandwidth derivation: {formula} ({src_text})."
            )
        raw_fp16 = reference.get("fp16_context")
        if isinstance(raw_fp16, dict):
            peak = str(raw_fp16["peak_tflops"])
            title = str(raw_fp16["source_title"])
            url = str(raw_fp16["source_url"])
            date = str(raw_fp16["source_retrieved"])
            archived = bool(raw_fp16["source_is_archive_capture"])
            link = _format_source_link(title, url, date, is_archive_capture=archived)
            fp16_notes[(peak, title, url, date, archived)] = (
                f"FP16 context only: {raw_fp16['note']} (Up to {peak} TFLOPS FP16; "
                f"source: {link}; "
                "no BF16 theoretical compute percentage is computed against it)."
            )
    return (*derived_notes.values(), *fp16_notes.values())


def collect_ceiling_escalations(
    rows: Sequence[tuple[str, str, str, JsonObject | None]],
) -> tuple[str, ...]:
    """Audit ceiling mismatches across rows: (engine, device, point, machine_reference)."""
    return audit_ceiling_rows(rows).escalations


__all__ = [
    "MACHINE_REFERENCES_NOTE",
    "PHYSICAL_LIMIT_HEADLINE",
    "RowCeilingFlags",
    "beaten_reference_footnotes",
    "collect_ceiling_escalations",
    "format_machine_reference",
    "format_physical_limit_error_line",
    "machine_ceiling_footnotes",
    "physical_limit_error_detail",
]
