"""Per-device semantic validation rules for ``benchmarks/hardware/devices/<id>.json``."""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

from .errors import HardwareConfigFinding
from .hygiene import hygiene_findings


@dataclass(slots=True)
class _DeviceCheckContext:
    relative_path: str
    known_types: frozenset[str]
    source_ids: frozenset[str]
    measurement_ids: frozenset[str]
    used_sources: set[str] = field(default_factory=set)
    used_measurements: set[str] = field(default_factory=set)
    errors: list[HardwareConfigFinding] = field(default_factory=list)
    warnings: list[HardwareConfigFinding] = field(default_factory=list)

    def error(self, code: str, message: str) -> None:
        self.errors.append(HardwareConfigFinding("error", code, self.relative_path, message))

    def warn(self, code: str, message: str) -> None:
        self.warnings.append(HardwareConfigFinding("warning", code, self.relative_path, message))

    def use_source(self, ref: str, pointer: str) -> None:
        if ref not in self.source_ids:
            self.error("HW_UNKNOWN_SOURCE_REF", f"{pointer}: unknown source '{ref}'")
        else:
            self.used_sources.add(ref)

    def use_measurement(self, ref: str, pointer: str) -> None:
        if ref not in self.measurement_ids:
            self.error("HW_UNKNOWN_MEASUREMENT_REF", f"{pointer}: unknown measurement '{ref}'")
        else:
            self.used_measurements.add(ref)

    def check_type(self, type_id: str, pointer: str) -> None:
        if type_id not in self.known_types:
            self.error("HW_UNKNOWN_TYPE_ID", f"{pointer}: unknown data type '{type_id}'")


def _str_items(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _check_fact_refs(fact: Mapping[str, object], pointer: str, ctx: _DeviceCheckContext) -> None:
    kind = fact.get("kind")
    if kind == "published" and isinstance(fact.get("source"), str):
        ctx.use_source(cast(str, fact["source"]), f"{pointer}/source")
        return
    if kind == "measured" and isinstance(fact.get("measurement"), str):
        ctx.use_measurement(cast(str, fact["measurement"]), f"{pointer}/measurement")
        return
    if kind == "derived":
        for ref in _str_items(fact.get("sources")):
            ctx.use_source(ref, f"{pointer}/sources")
        for ref in _str_items(fact.get("measurements")):
            ctx.use_measurement(ref, f"{pointer}/measurements")


def _check_measured_list(entries: object, pointer: str, ctx: _DeviceCheckContext) -> None:
    if not isinstance(entries, list):
        return
    for index, entry in enumerate(entries):
        if isinstance(entry, Mapping):
            ref = entry.get("measurement")
            if isinstance(ref, str):
                ctx.use_measurement(ref, f"{pointer}[{index}]/measurement")


def _check_architecture(arch: Mapping[str, object], ctx: _DeviceCheckContext) -> None:
    for slot in ("compute_units", "physical_cores", "logical_cpus"):
        value = arch.get(slot)
        if isinstance(value, Mapping):
            _check_fact_refs(value, f"architecture/{slot}", ctx)
    pci_ids = arch.get("pci_ids")
    if isinstance(pci_ids, Mapping) and isinstance(pci_ids.get("measurement"), str):
        ctx.use_measurement(cast(str, pci_ids["measurement"]), "architecture/pci_ids/measurement")
    wave_widths = arch.get("wave_widths")
    wave_source = arch.get("wave_widths_source")
    if wave_widths is not None and not isinstance(wave_source, str):
        ctx.error(
            "HW_UNBACKED_WAVE_WIDTHS",
            "architecture/wave_widths requires architecture/wave_widths_source",
        )
    if isinstance(wave_source, str):
        if wave_widths is None:
            ctx.error(
                "HW_ORPHAN_WAVE_SOURCE",
                "architecture/wave_widths_source is present without architecture/wave_widths",
            )
        ctx.use_source(wave_source, "architecture/wave_widths_source")


def _check_memory(memory: Mapping[str, object], ctx: _DeviceCheckContext) -> None:
    advertised = cast(Mapping[str, object], memory["advertised_bytes"])
    usable = cast(Mapping[str, object], memory["usable_bytes"])
    _check_fact_refs(advertised, "memory/advertised_bytes", ctx)
    _check_fact_refs(usable, "memory/usable_bytes", ctx)
    adv_val = advertised.get("value")
    use_val = usable.get("value")
    if type(adv_val) is int and type(use_val) is int and use_val > adv_val:
        ctx.error(
            "HW_USABLE_EXCEEDS_ADVERTISED",
            f"memory/usable_bytes ({use_val}) exceeds memory/advertised_bytes ({adv_val})",
        )
    bandwidth = cast(Mapping[str, object], memory["bandwidth_bytes_per_second"])
    _check_fact_refs(
        cast(Mapping[str, object], bandwidth["published"]),
        "memory/bandwidth_bytes_per_second/published",
        ctx,
    )
    _check_measured_list(
        bandwidth.get("measured"), "memory/bandwidth_bytes_per_second/measured", ctx
    )
    for section in ("pools", "caches"):
        group = memory.get(section)
        if isinstance(group, Mapping):
            for key, item in group.items():
                if isinstance(item, Mapping):
                    _check_fact_refs(item, f"memory/{section}/{key}", ctx)


def _check_peaks(peaks: Mapping[str, object], ctx: _DeviceCheckContext) -> None:
    for type_id, ops_obj in peaks.items():
        ctx.check_type(type_id, f"peaks_mops_per_second/{type_id}")
        if not isinstance(ops_obj, Mapping):
            continue
        for op_kind, entries in ops_obj.items():
            if not isinstance(entries, list):
                continue
            seen_keys: set[tuple[str, str, str]] = set()
            for index, entry in enumerate(entries):
                if not isinstance(entry, Mapping):
                    continue
                ptr = f"peaks_mops_per_second/{type_id}/{op_kind}[{index}]"
                raw_accumulate = entry["accumulate"]
                if isinstance(raw_accumulate, str):
                    ctx.check_type(raw_accumulate, f"{ptr}/accumulate")
                    accumulate = raw_accumulate
                else:
                    accumulate = ""
                combo = (accumulate, str(entry["sparsity"]), str(entry["clock_basis"]))
                if combo in seen_keys:
                    ctx.error(
                        "HW_DUPLICATE_PEAK_KEY",
                        f"{ptr}: duplicate peak entry for {combo}",
                    )
                seen_keys.add(combo)
                _check_fact_refs(
                    cast(Mapping[str, object], entry["published"]), f"{ptr}/published", ctx
                )
                _check_measured_list(entry.get("measured"), f"{ptr}/measured", ctx)


def _check_instruction_entry(
    entry: Mapping[str, object], op_kind: str, ptr: str, ctx: _DeviceCheckContext
) -> None:
    for idx, input_type in enumerate(cast(list[str], entry["input_types"])):
        ctx.check_type(input_type, f"{ptr}/input_types[{idx}]")
    accumulate = entry.get("accumulate")
    if isinstance(accumulate, str):
        ctx.check_type(accumulate, f"{ptr}/accumulate")
    ctx.check_type(str(entry["output"]), f"{ptr}/output")
    if op_kind == "matrix":
        if "tile" not in entry:
            ctx.error("HW_MATRIX_TILE_MISSING", f"{ptr}: native matrix entry requires 'tile'")
        if not isinstance(accumulate, str):
            ctx.error(
                "HW_MATRIX_ACCUMULATE_MISSING",
                f"{ptr}: native matrix entry requires non-null 'accumulate'",
            )
    elif op_kind == "conversion" and "tile" in entry:
        ctx.error("HW_CONVERSION_TILE_FORBIDDEN", f"{ptr}: conversion entry must not set 'tile'")


def _check_instructions(instructions: Mapping[str, object], ctx: _DeviceCheckContext) -> None:
    for type_id, ops_obj in instructions.items():
        ctx.check_type(type_id, f"instructions/{type_id}")
        if not isinstance(ops_obj, Mapping):
            continue
        for op_kind, spec in ops_obj.items():
            if not isinstance(spec, Mapping):
                continue
            ptr = f"instructions/{type_id}/{op_kind}"
            source = spec.get("source")
            if isinstance(source, str):
                ctx.use_source(source, f"{ptr}/source")
            measurement = spec.get("measurement")
            if isinstance(measurement, str):
                ctx.use_measurement(measurement, f"{ptr}/measurement")
            entries = spec.get("entries")
            if isinstance(entries, list):
                for index, entry in enumerate(entries):
                    if isinstance(entry, Mapping):
                        _check_instruction_entry(entry, op_kind, f"{ptr}/entries[{index}]", ctx)


@dataclass(frozen=True, slots=True)
class DeviceCheckPolicy:
    """Shared type catalogue and date freshness policy for device validation."""

    known_types: frozenset[str]
    reference_date: datetime.date
    stale_days: int


def _parse_iso_date(
    raw: str, pointer: str, reference_date: datetime.date, ctx: _DeviceCheckContext
) -> datetime.date | None:
    try:
        parsed = datetime.date.fromisoformat(raw)
    except ValueError:
        ctx.error("HW_INVALID_DATE", f"{pointer}: invalid calendar date '{raw}'")
        return None
    if parsed > reference_date:
        ctx.error(
            "HW_FUTURE_DATE",
            f"{pointer}: date '{raw}' is after {reference_date.isoformat()}",
        )
    return parsed


def _check_sources_and_measurements(
    document: Mapping[str, object],
    reference_date: datetime.date,
    stale_days: int,
    ctx: _DeviceCheckContext,
) -> None:
    sources = cast(Mapping[str, Mapping[str, object]], document["sources"])
    for source_id, record in sources.items():
        ptr = f"sources/{source_id}"
        retrieved = _parse_iso_date(
            str(record["retrieved"]), f"{ptr}/retrieved", reference_date, ctx
        )
        if retrieved is not None and (reference_date - retrieved).days > stale_days:
            age_days = (reference_date - retrieved).days
            ctx.warn(
                "HW_STALE_SOURCE",
                f"{ptr}: retrieved {retrieved.isoformat()} ({age_days}d old, limit {stale_days}d)",
            )
        if source_id not in ctx.used_sources:
            ctx.error("HW_ORPHAN_SOURCE", f"{ptr}: source '{source_id}' is never referenced")

    measurements = cast(Mapping[str, Mapping[str, object]], document["measurements"])
    for meas_id, record in measurements.items():
        ptr = f"measurements/{meas_id}"
        _parse_iso_date(str(record["date"]), f"{ptr}/date", reference_date, ctx)
        if meas_id not in ctx.used_measurements:
            ctx.error(
                "HW_ORPHAN_MEASUREMENT", f"{ptr}: measurement '{meas_id}' is never referenced"
            )


def check_device_semantics(
    document: Mapping[str, object],
    *,
    expected_id: str,
    relative_path: str,
    policy: DeviceCheckPolicy,
) -> tuple[list[HardwareConfigFinding], list[HardwareConfigFinding]]:
    """Run all semantic, cross-reference, date, and hygiene checks on one device document."""

    sources = cast(Mapping[str, object], document["sources"])
    measurements = cast(Mapping[str, object], document["measurements"])
    ctx = _DeviceCheckContext(
        relative_path=relative_path,
        known_types=policy.known_types,
        source_ids=frozenset(sources.keys()),
        measurement_ids=frozenset(measurements.keys()),
    )
    if document["id"] != expected_id:
        ctx.error(
            "HW_DEVICE_ID_MISMATCH",
            f"device id '{document['id']}' does not match filename stem '{expected_id}'",
        )
    _check_architecture(cast(Mapping[str, object], document["architecture"]), ctx)
    _check_memory(cast(Mapping[str, object], document["memory"]), ctx)
    _check_peaks(cast(Mapping[str, object], document["peaks_mops_per_second"]), ctx)
    _check_instructions(cast(Mapping[str, object], document["instructions"]), ctx)
    _check_sources_and_measurements(document, policy.reference_date, policy.stale_days, ctx)
    ctx.errors.extend(hygiene_findings(document, relative_path))
    return ctx.errors, ctx.warnings


__all__ = ["DeviceCheckPolicy", "check_device_semantics"]
