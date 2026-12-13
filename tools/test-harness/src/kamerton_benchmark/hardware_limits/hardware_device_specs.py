"""Loader and accessors for validated kamerton.hardware-device/v1 vendor specifications."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
    validate_public_document,
)
from .ceiling_math import format_bounded_decimal
from .work_model.model_types import FloatFormat

DEVICE_SCHEMA: Final = "kamerton.hardware-device/v1"
_MOPS_TO_OPS: Final = 1_000_000
_MAX_RATE: Final = 9_007_199_254_740_991
_ISO_DATE_LENGTH: Final = 10


@dataclass(frozen=True, slots=True)
class SourceCitation:
    """Retained vendor source metadata from a hardware device file."""

    source_id: str
    title: str
    url: str
    retrieved: str
    archive_url: str | None = None
    archive_captured: str | None = None

    @property
    def effective_url(self) -> str:
        return self.archive_url if self.archive_url is not None else self.url

    @property
    def effective_date(self) -> str:
        if self.archive_captured is not None and len(self.archive_captured) >= _ISO_DATE_LENGTH:
            return self.archive_captured[:_ISO_DATE_LENGTH]
        return self.retrieved

    @property
    def is_archive_capture(self) -> bool:
        return self.archive_url is not None and self.archive_captured is not None

    def as_public_source(self) -> JsonObject:
        return {
            "title": self.title,
            "url": self.effective_url,
            "date": self.effective_date,
            "is_archive_capture": self.is_archive_capture,
        }


@dataclass(frozen=True, slots=True)
class PublishedRate:
    """One vendor-published or vendor-derived rate with its retained citations."""

    rate_per_second: int
    kind: Literal["published", "derived"]
    formula: str | None
    citations: tuple[SourceCitation, ...]
    note: str | None = None

    @property
    def citation(self) -> SourceCitation:
        return self.citations[0]


@dataclass(frozen=True, slots=True)
class TheoreticalDevice:
    """Validated vendor specifications extracted from one hardware-device/v1 document."""

    device_id: str
    name: str
    vendor: str
    kind: Literal["apu", "cpu", "gpu"]
    architecture_target: str | None
    pci_ids: tuple[str, str] | None
    memory_topology: str
    bandwidth: PublishedRate | None
    gpu_matrix_peaks: Mapping[str, PublishedRate]
    fp16_gpu_context: PublishedRate | None


def _parse_sources(document: JsonObject) -> dict[str, SourceCitation]:
    raw_sources = require_object(document.get("sources"), "device sources")
    parsed: dict[str, SourceCitation] = {}
    for source_id, value in raw_sources.items():
        entry = require_object(value, f"source {source_id}")
        raw_archive_url = entry.get("archive_url")
        raw_archive_captured = entry.get("archive_captured")
        parsed[source_id] = SourceCitation(
            source_id=source_id,
            title=require_string(entry.get("title"), f"source {source_id} title"),
            url=require_string(entry.get("url"), f"source {source_id} url"),
            retrieved=require_string(entry.get("retrieved"), f"source {source_id} retrieved"),
            archive_url=(
                require_string(raw_archive_url, f"source {source_id} archive_url")
                if raw_archive_url is not None
                else None
            ),
            archive_captured=(
                require_string(raw_archive_captured, f"source {source_id} archive_captured")
                if raw_archive_captured is not None
                else None
            ),
        )
    return parsed


def _parse_fact_rate(
    fact: JsonObject, sources: Mapping[str, SourceCitation], *, scale: int, label: str
) -> PublishedRate | None:
    kind = require_string(fact.get("kind"), f"{label} kind")
    if kind in {"not_published", "not_applicable", "example", "measured"}:
        return None
    raw_note = fact.get("note")
    note = require_string(raw_note, f"{label} note") if raw_note is not None else None
    if kind == "published":
        source_id = require_string(fact.get("source"), f"{label} source")
        citation = sources.get(source_id)
        if citation is None:
            raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unknown source {source_id} for {label}")
        value = require_integer(fact.get("value"), 1, _MAX_RATE, f"{label} value")
        return PublishedRate(value * scale, "published", None, (citation,), note=note)
    if kind != "derived":
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unsupported {label} fact kind {kind}")
    formula = require_string(fact.get("formula"), f"{label} formula")
    source_ids = [
        require_string(item, f"{label} source id")
        for item in require_array(fact.get("sources"), f"{label} sources")
    ]
    if not source_ids:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"derived {label} requires sources")
    resolved_citations: list[SourceCitation] = []
    for ref in source_ids:
        citation = sources.get(ref)
        if citation is None:
            raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unknown source {ref} for {label}")
        resolved_citations.append(citation)
    value = require_integer(fact.get("value"), 1, _MAX_RATE, f"{label} value")
    return PublishedRate(value * scale, "derived", formula, tuple(resolved_citations), note=note)


def _dense_matrix_rate(
    peaks_section: JsonObject, operand: str, sources: Mapping[str, SourceCitation]
) -> PublishedRate | None:
    raw_dtype = peaks_section.get(operand)
    raw_matrix = raw_dtype.get("matrix") if isinstance(raw_dtype, dict) else None
    if not isinstance(raw_matrix, list):
        return None
    for entry in raw_matrix:
        row = require_object(entry, f"{operand} matrix peak")
        if row.get("sparsity") != "dense" or row.get("accumulate") != "fp32":
            continue
        published = require_object(row.get("published"), f"{operand} matrix published fact")
        rate = _parse_fact_rate(
            published, sources, scale=_MOPS_TO_OPS, label=f"{operand} matrix peak"
        )
        if rate is not None:
            return rate
    return None


def _fp16_context_rate(
    peaks_section: JsonObject, sources: Mapping[str, SourceCitation]
) -> PublishedRate | None:
    raw_dtype = peaks_section.get("fp16")
    raw_matrix = raw_dtype.get("matrix") if isinstance(raw_dtype, dict) else None
    if not isinstance(raw_matrix, list):
        return None
    for entry in raw_matrix:
        row = require_object(entry, "fp16 matrix context")
        published = require_object(row.get("published"), "fp16 matrix context fact")
        rate = _parse_fact_rate(published, sources, scale=_MOPS_TO_OPS, label="fp16 matrix context")
        if rate is not None:
            if rate.note is None:
                raise BenchmarkError("BENCH_HARDWARE_LIMIT", "FP16 matrix context requires a note")
            return rate
    return None


def _parse_pci_ids(
    architecture: JsonObject, measurements: Mapping[str, object]
) -> tuple[str, str] | None:
    raw = architecture.get("pci_ids")
    if raw is None:
        return None
    pci = require_object(raw, "architecture pci_ids")
    meas_id = require_string(pci.get("measurement"), "architecture pci_ids measurement")
    if meas_id not in measurements:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT", f"unknown measurement {meas_id} for architecture pci_ids"
        )
    return (
        require_string(pci.get("vendor"), "pci vendor").casefold(),
        require_string(pci.get("device"), "pci device").casefold(),
    )


def _registered_device_path(root: Path, device_path: Path) -> Path:
    devices_dir = root / "benchmarks/hardware/devices"
    if not devices_dir.is_dir():
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "hardware devices directory missing")
    resolved_dir = devices_dir.resolve(strict=True)
    candidate = device_path if device_path.is_absolute() else root / device_path
    if candidate.is_symlink() or not candidate.is_file():
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "hardware device must be a regular file under benchmarks/hardware/devices",
        )
    resolved = candidate.resolve(strict=True)
    if resolved.parent != resolved_dir or resolved.suffix != ".json":
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "hardware device must be a file under benchmarks/hardware/devices",
        )
    return resolved


def _catalog_device_ids(root: Path) -> frozenset[str]:
    catalog = load_json(root / "benchmarks/hardware/catalog.json", "hardware device catalog")
    groups = require_array(catalog.get("groups"), "hardware catalog groups")
    return frozenset(
        require_string(item, "hardware catalog device id")
        for group in groups
        for item in require_array(
            require_object(group, "hardware catalog group").get("devices"),
            "hardware catalog group devices",
        )
    )


def load_theoretical_device(root: Path, device_path: Path) -> TheoreticalDevice:
    """Load and validate published specs from a catalog-registered hardware-device/v1 file."""
    resolved = _registered_device_path(root, device_path)
    document = load_json(resolved, "hardware device specification")
    if document.get("schema") != DEVICE_SCHEMA:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "hardware device schema differs")
    validate_public_document(root, "hardware-device.schema.json", document)
    device_id = require_string(document.get("id"), "device id")
    if device_id != resolved.stem:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT", "hardware device id differs from device file name"
        )
    if device_id not in _catalog_device_ids(root):
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT", f"hardware device {device_id} is not registered in catalog"
        )
    kind = require_string(document.get("kind"), "device kind")
    if kind not in {"apu", "cpu", "gpu"}:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"unsupported device kind {kind}")
    sources = _parse_sources(document)
    measurements = require_object(document.get("measurements"), "device measurements")
    architecture = require_object(document.get("architecture"), "device architecture")
    raw_target = architecture.get("target")
    arch_target = require_string(raw_target, "architecture target") if raw_target else None
    memory = require_object(document.get("memory"), "device memory")
    bw_section = require_object(memory.get("bandwidth_bytes_per_second"), "memory bandwidth")
    bandwidth = _parse_fact_rate(
        require_object(bw_section.get("published"), "published memory bandwidth"),
        sources,
        scale=1,
        label="memory bandwidth",
    )
    peaks = require_object(document.get("peaks_mops_per_second"), "device peaks")
    gpu_peaks = (
        {
            op: rate
            for op in ("bf16", "fp32", "fp16")
            if (rate := _dense_matrix_rate(peaks, op, sources)) is not None
        }
        if kind in {"apu", "gpu"}
        else {}
    )
    fp16_context = _fp16_context_rate(peaks, sources) if kind in {"apu", "gpu"} else None
    return TheoreticalDevice(
        device_id=device_id,
        name=require_string(document.get("name"), "device name"),
        vendor=require_string(document.get("vendor"), "device vendor"),
        kind=cast(Literal["apu", "cpu", "gpu"], kind),
        architecture_target=arch_target,
        pci_ids=_parse_pci_ids(architecture, measurements),
        memory_topology=require_string(memory.get("topology"), "memory topology"),
        bandwidth=bandwidth,
        gpu_matrix_peaks=gpu_peaks,
        fp16_gpu_context=fp16_context,
    )


def theoretical_bandwidth_for_device(
    device: TheoreticalDevice, target_device: Literal["CPU", "GPU"]
) -> PublishedRate | None:
    if (
        device.bandwidth is None
        or (target_device == "CPU" and device.kind == "gpu")
        or (target_device == "GPU" and device.kind == "cpu")
    ):
        return None
    return device.bandwidth


def theoretical_compute_for_device(
    device: TheoreticalDevice, target_device: Literal["CPU", "GPU"], operand: FloatFormat
) -> PublishedRate | None:
    return device.gpu_matrix_peaks.get(operand) if target_device == "GPU" else None


def fp16_context_payload(
    device: TheoreticalDevice | None,
    target_device: Literal["CPU", "GPU"],
    operand: FloatFormat,
) -> JsonObject | None:
    if (
        device is None
        or target_device != "GPU"
        or operand != "bf16"
        or device.fp16_gpu_context is None
        or "bf16" in device.gpu_matrix_peaks
    ):
        return None
    rate = device.fp16_gpu_context
    tflops = format_bounded_decimal(Decimal(rate.rate_per_second) / Decimal(10**12))
    return {
        "peak_tflops": tflops,
        "source_title": rate.citation.title,
        "source_url": rate.citation.effective_url,
        "source_retrieved": rate.citation.effective_date,
        "source_is_archive_capture": rate.citation.is_archive_capture,
        "note": rate.note,
    }


__all__ = [
    "DEVICE_SCHEMA",
    "PublishedRate",
    "SourceCitation",
    "TheoreticalDevice",
    "fp16_context_payload",
    "load_theoretical_device",
    "theoretical_bandwidth_for_device",
    "theoretical_compute_for_device",
]
