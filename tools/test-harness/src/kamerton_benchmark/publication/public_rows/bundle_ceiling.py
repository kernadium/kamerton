"""Derive hardware-bound public machine_reference and hardware_limits disclosures from bundles."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from ...hardware_limits.work_model.model_types import MAXIMUM_DIMENSION, FloatFormat
from ...jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_integer,
    require_object,
    require_string,
)
from .bundle_hardware import (
    BundleHardwareIdentity,
    bind_device_spec,
    bind_probe_limits,
    bundle_hardware_identity,
)
from .machine_reference_binding import MachineReferenceBinding
from .routes import PublicResultRoute, public_result_routes

if TYPE_CHECKING:
    from ...hardware_limits.task_limits import DeviceLimits
    from ...hardware_limits.theoretical_limits import TheoreticalDevice


@dataclass(frozen=True, slots=True)
class CeilingInputs:
    """Optional verified hardware-limit selection and hardware-device/v1 paths."""

    hardware_limits: Path | None = None
    hardware_device: Path | None = None


@dataclass(frozen=True, slots=True)
class BundleExportContext:
    """Verified bundle documents and route for deriving a hardware-bound machine_reference."""

    root: Path
    bundle: Path
    raw: JsonObject
    report: JsonObject
    route: PublicResultRoute


def _apply_binding_reasons(
    ceiling: JsonObject, *, theo_reason: str | None, meas_reason: str | None
) -> JsonObject:
    updated = dict(ceiling)
    if theo_reason is not None:
        theo = require_object(updated["theoretical"], "theoretical")
        if theo["status"] == "not_measured":
            updated["theoretical"] = {**theo, "reason": theo_reason}
    if meas_reason is not None:
        meas = require_object(updated["measured_reference"], "measured_reference")
        if meas["status"] == "not_measured":
            updated["measured_reference"] = {**meas, "reason": meas_reason}
    return updated


def load_ceiling_inputs(
    root: Path, hardware_limits: Path | None, hardware_device: Path | None
) -> tuple[Mapping[str, DeviceLimits] | None, TheoreticalDevice | None]:
    """Lazily load optional verified probe limits and/or a hardware-device/v1 specification."""
    limits: Mapping[str, DeviceLimits] | None = None
    device: TheoreticalDevice | None = None
    if hardware_limits is not None:
        task_mod = importlib.import_module("...hardware_limits.task_limits", __package__)
        limits = cast(
            "Mapping[str, DeviceLimits]", task_mod.load_device_limits(root, hardware_limits)
        )
    if hardware_device is not None:
        theo_mod = importlib.import_module("...hardware_limits.theoretical_limits", __package__)
        device = cast("TheoreticalDevice", theo_mod.load_theoretical_device(root, hardware_device))
    return limits, device


def _forward_profile_fields(bundle: Path) -> tuple[JsonObject, int]:
    profile_doc = load_json(bundle / "profile.json", "bundle profile")
    model = require_object(profile_doc.get("model_configuration"), "model configuration")
    workload = require_object(profile_doc.get("workload_configuration"), "workload configuration")
    batch_size = require_integer(workload.get("batch_size"), 1, MAXIMUM_DIMENSION, "batch size")
    return model, batch_size


def _training_profile_fields(bundle: Path) -> tuple[JsonObject, int, str]:
    profile_path = bundle / "profile.json"
    if not profile_path.is_file():
        raise BenchmarkError("BENCH_PUBLIC_RESULT", "training bundle profile.json is absent")
    doc = load_json(profile_path, "bundle profile")
    model = require_object(doc.get("model_configuration"), "model configuration")
    workload = require_object(doc.get("workload_configuration"), "workload configuration")
    batch_size = require_integer(workload.get("batch_size"), 1, MAXIMUM_DIMENSION, "batch size")
    optimizer_cfg = require_object(doc.get("optimizer_configuration"), "optimizer config")
    optimizer = require_string(optimizer_cfg.get("optimizer_variant"), "optimizer variant")
    return model, batch_size, optimizer


def _bound_inputs(
    root: Path,
    raw: JsonObject,
    report: JsonObject,
    target_device: Literal["CPU", "GPU"],
    inputs: CeilingInputs,
) -> (
    tuple[Mapping[str, DeviceLimits] | None, TheoreticalDevice | None, str | None, str | None]
    | None
):
    limits, device = load_ceiling_inputs(root, inputs.hardware_limits, inputs.hardware_device)
    if limits is None and device is None:
        return None
    bundle_hw = bundle_hardware_identity(raw, report)
    matched_limits, meas_reason = bind_probe_limits(limits, target_device, bundle_hw)
    matched_device, theo_reason = bind_device_spec(device, target_device, bundle_hw)
    return matched_limits, matched_device, theo_reason, meas_reason


@dataclass(frozen=True, slots=True)
class _BoundCeilingRequest:
    bundle: Path
    is_forward: bool
    target_device: Literal["CPU", "GPU"]
    operand: FloatFormat
    observed_ns: Decimal | None


def _evaluate_bound_ceiling(
    request: _BoundCeilingRequest,
    bound: tuple[
        Mapping[str, DeviceLimits] | None, TheoreticalDevice | None, str | None, str | None
    ],
) -> JsonObject:
    matched_limits, matched_device, theo_reason, meas_reason = bound
    task_mod = importlib.import_module("...hardware_limits.task_limits", __package__)
    if request.is_forward:
        model, batch_size = _forward_profile_fields(request.bundle)
        theo_mod = importlib.import_module("...hardware_limits.theoretical_limits", __package__)
        ceiling = cast(
            JsonObject,
            theo_mod.evaluate_forward_ceiling(
                task_mod.forward_work(model, batch_size, request.operand),
                request.target_device,
                limits=matched_limits,
                device=matched_device,
                observed_ns=request.observed_ns,
            ),
        )
    else:
        model, batch_size, optimizer = _training_profile_fields(request.bundle)
        train_mod = importlib.import_module("...hardware_limits.training_ceiling", __package__)
        ceiling = cast(
            JsonObject,
            train_mod.evaluate_training_ceiling(
                task_mod.training_work(model, batch_size, request.operand, optimizer=optimizer),
                request.target_device,
                limits=matched_limits,
                device=matched_device,
                observed_ns=request.observed_ns,
            ),
        )
    return _apply_binding_reasons(ceiling, theo_reason=theo_reason, meas_reason=meas_reason)


def _binding_from_bound(
    bound: tuple[
        Mapping[str, DeviceLimits] | None, TheoreticalDevice | None, str | None, str | None
    ],
    target_device: Literal["CPU", "GPU"],
    inputs: CeilingInputs,
) -> MachineReferenceBinding:
    matched_limits, matched_device, theo_reason, _meas_reason = bound
    if matched_device is None:
        reason = (
            "hardware limits export requires a bound hardware device specification"
            if inputs.hardware_device is None
            else (
                theo_reason
                or "measured bundle lacks observed hardware identity matching specification"
            )
        )
        raise BenchmarkError("BENCH_PUBLIC_RESULT", reason)
    cache_bytes = None if matched_limits is None else matched_limits[target_device].cache_bytes
    return MachineReferenceBinding(device_id=matched_device.device_id, cache_bytes=cache_bytes)


def forward_machine_reference_with_binding(
    context: BundleExportContext, *, median_ns: str | None, inputs: CeilingInputs
) -> tuple[JsonObject | None, MachineReferenceBinding | None]:
    """Derive closed forward machine_reference and its external bundle hardware binding."""
    target_device = cast(Literal["CPU", "GPU"], context.route.target.upper())
    bound = _bound_inputs(context.root, context.raw, context.report, target_device, inputs)
    if bound is None:
        return None, None
    binding = _binding_from_bound(bound, target_device, inputs)
    req = _BoundCeilingRequest(
        bundle=context.bundle,
        is_forward=True,
        target_device=target_device,
        operand=cast("FloatFormat", context.route.number_type),
        observed_ns=None if median_ns is None else Decimal(median_ns),
    )
    return _evaluate_bound_ceiling(req, bound), binding


def training_machine_reference_with_binding(
    context: BundleExportContext, *, median_ns: str | None, inputs: CeilingInputs
) -> tuple[JsonObject | None, MachineReferenceBinding | None]:
    """Derive closed training machine_reference and its external bundle hardware binding."""
    target_device = cast(Literal["CPU", "GPU"], context.route.target.upper())
    bound = _bound_inputs(context.root, context.raw, context.report, target_device, inputs)
    if bound is None:
        return None, None
    binding = _binding_from_bound(bound, target_device, inputs)
    req = _BoundCeilingRequest(
        bundle=context.bundle,
        is_forward=False,
        target_device=target_device,
        operand=cast("FloatFormat", context.route.number_type),
        observed_ns=None if median_ns is None else Decimal(median_ns),
    )
    return _evaluate_bound_ceiling(req, bound), binding


def forward_machine_reference_from_bundle(
    context: BundleExportContext, *, median_ns: str | None, inputs: CeilingInputs
) -> JsonObject | None:
    """Derive closed forward machine_reference bound to the bundle's observed hardware."""
    reference, _binding = forward_machine_reference_with_binding(
        context, median_ns=median_ns, inputs=inputs
    )
    return reference


def training_machine_reference_from_bundle(
    context: BundleExportContext, *, median_ns: str | None, inputs: CeilingInputs
) -> JsonObject | None:
    """Derive closed training machine_reference bound to the bundle's observed hardware."""
    reference, _binding = training_machine_reference_with_binding(
        context, median_ns=median_ns, inputs=inputs
    )
    return reference


def resolve_bundle_hardware_binding(
    root: Path,
    bundle: Path,
    route: PublicResultRoute,
    inputs: CeilingInputs,
) -> MachineReferenceBinding | None:
    """Derive external hardware device and probe cache binding directly from a verified bundle."""
    target_device = cast(Literal["CPU", "GPU"], route.target.upper())
    raw = load_json(bundle / "raw.json", "verified raw record", canonical=True, document_kind="raw")
    report = load_json(
        bundle / "report.json", "verified report", canonical=True, document_kind="report"
    )
    bound = _bound_inputs(root, raw, report, target_device, inputs)
    return None if bound is None else _binding_from_bound(bound, target_device, inputs)


def resolve_target_device(root: Path, execution: JsonObject) -> Literal["CPU", "GPU"] | None:
    """Resolve authoritative CPU or GPU device from the registered public route roster."""
    matches = [route for route in public_result_routes(root) if route.matches_execution(execution)]
    if len(matches) == 1:
        target = matches[0].target.upper()
        if target in {"CPU", "GPU"}:
            return cast(Literal["CPU", "GPU"], target)
    return None


def hardware_limits_disclosure(
    root: Path,
    bundle: Path,
    raw: JsonObject,
    report: JsonObject,
    *,
    inputs: CeilingInputs,
) -> JsonObject | None:
    """Derive hardware-bound publication-assessment disclosures.hardware_limits."""
    if report.get("report_kind") != "benchmark":
        return None
    is_forward, is_training = "forward_session" in raw, "train_session" in raw
    if not is_forward and not is_training:
        return None
    execution = require_object(report.get("requested_execution"), "requested execution")
    target_device = resolve_target_device(root, execution)
    if target_device is None:
        return None
    bound = _bound_inputs(root, raw, report, target_device, inputs)
    if bound is None:
        return None
    task_mod = importlib.import_module("...hardware_limits.task_limits", __package__)
    theo_mod = importlib.import_module("...hardware_limits.theoretical_limits", __package__)
    req = _BoundCeilingRequest(
        bundle=bundle,
        is_forward=is_forward,
        target_device=target_device,
        operand=cast("FloatFormat", task_mod.operand_format(execution)),
        observed_ns=None,
    )
    bound_ceiling = _evaluate_bound_ceiling(req, bound)
    return cast(JsonObject, theo_mod.ceiling_disclosure_summary(bound_ceiling, target_device))


__all__ = [
    "BundleExportContext",
    "BundleHardwareIdentity",
    "CeilingInputs",
    "bundle_hardware_identity",
    "forward_machine_reference_from_bundle",
    "forward_machine_reference_with_binding",
    "hardware_limits_disclosure",
    "load_ceiling_inputs",
    "resolve_bundle_hardware_binding",
    "resolve_target_device",
    "training_machine_reference_from_bundle",
    "training_machine_reference_with_binding",
]
