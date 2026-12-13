"""Route and device selection for `./kamerton bench run-benchmark`."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from ..forward_session.runtime_routes import runtime_route, uses_runtime
from ..hardware_limits.campaign_probe_build import DeviceTarget
from ..hardware_limits.host_discovery import discover_hardware_device_spec
from ..jsonio import BenchmarkError, JsonObject, load_json, require_string
from ..learning.route_discovery import (
    LearningRouteDescriptor,
    discover_registered_routes,
    select_learning_routes,
)
from ..machine.measurement_fitness import physical_target
from ..preview.comparison_anchors import (
    COMPARISON_ANCHORS_PATH,
    comparison_anchor_routes,
    verify_anchor_report_identity,
)
from ..publication.public_rows.validation import (
    KNOWN_DEFECT_DESCRIPTIONS,
    MACHINE_CLASSES,
    POWER_MODES,
)
from ..publication.same_computation import declared_tuning_fill_environment, declared_tuning_roots
from ..publication.tuning_phase import reads_tuning_phase

ALL_BENCHMARK_ANCHORS: tuple[str, ...] = ("pytorch_cpu_bf16", "pytorch_rocm_bf16")
SHA1_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}\Z", flags=re.ASCII)
_ANCHOR_SETTINGS_DIR = Path("benchmarks/plans/comparison-anchors")
_ALLOWED_DEVICES = frozenset({"cpu", "gpu"})


@dataclass(frozen=True, slots=True)
class CampaignRoute:
    """Resolved execution and tuning metadata for one benchmark campaign route."""

    descriptor: LearningRouteDescriptor
    forward_plan_id: str
    target: DeviceTarget
    uses_runtime: bool
    tuning_roots: tuple[str, ...]
    fill_environment: tuple[tuple[str, str], ...]
    reads_tuning_phase: bool
    route_row: JsonObject | None

    @property
    def route_id(self) -> str:
        return self.descriptor.route_id


def discover_all_benchmark_routes(root: Path) -> tuple[LearningRouteDescriptor, ...]:
    """Discover all 19 ranked routes plus the registered PyTorch eager comparison anchors."""
    resolved = root.resolve(strict=True)
    ranked = discover_registered_routes(resolved)
    if not (resolved / COMPARISON_ANCHORS_PATH).is_file():
        return ranked
    comparisons: list[LearningRouteDescriptor] = []
    for anchor in comparison_anchor_routes(resolved):
        if anchor.engine_id != "python_pytorch" or anchor.execution_mode != "eager":
            continue
        configuration = f"pytorch_{anchor.target_id}_bf16"
        if configuration not in ALL_BENCHMARK_ANCHORS:
            continue
        relative = _ANCHOR_SETTINGS_DIR / f"{configuration}.json"
        document = load_json(resolved / relative, "comparison anchor route template")
        if require_string(document["plan_id"], "plan_id") != configuration or (
            anchor.plan_id != configuration
        ):
            raise BenchmarkError("BENCH_SESSION_ROUTE", "comparison plan and configuration differ")
        verify_anchor_report_identity(anchor, document)
        comparisons.append(
            LearningRouteDescriptor.from_template(
                relative, document, display_name=anchor.name, device=anchor.device
            )
        )
    return (*ranked, *comparisons)


def _annotate_route(root: Path, descriptor: LearningRouteDescriptor) -> CampaignRoute:
    needs_runtime = uses_runtime(descriptor.engine_id)
    route_row = runtime_route(root, descriptor.requested_execution) if needs_runtime else None
    raw_target = physical_target(descriptor.requested_execution, route_row)
    if raw_target not in _ALLOWED_DEVICES:
        raise BenchmarkError(
            "BENCH_ARGUMENTS",
            f"route {descriptor.route_id} resolved unsupported target {raw_target!r}",
        )
    target = cast(DeviceTarget, raw_target)
    roots = tuple(declared_tuning_roots(root, descriptor.requested_execution))
    fill_env = tuple(
        sorted(declared_tuning_fill_environment(root, descriptor.requested_execution).items())
    )
    template_doc = load_json(root / descriptor.template_path, "route template")
    forward_plan_id = require_string(template_doc["plan_id"], "template plan_id")
    return CampaignRoute(
        descriptor=descriptor,
        forward_plan_id=forward_plan_id,
        target=target,
        uses_runtime=needs_runtime,
        tuning_roots=roots,
        fill_environment=fill_env,
        reads_tuning_phase=reads_tuning_phase(descriptor.requested_execution, route_row),
        route_row=route_row,
    )


def select_campaign_routes(
    root: Path,
    *,
    device: Literal["cpu", "gpu"] | None = None,
    routes: Sequence[str] = (),
) -> tuple[tuple[CampaignRoute, ...], frozenset[DeviceTarget]]:
    """Resolve selected campaign routes (all 21 when unfiltered) and their target device set."""
    if device is not None and device not in _ALLOWED_DEVICES:
        raise BenchmarkError("BENCH_ARGUMENTS", f"unsupported device filter: {device!r}")
    all_descriptors = discover_all_benchmark_routes(root)
    if routes:
        chosen: list[LearningRouteDescriptor] = []
        seen: set[str] = set()
        for selector in routes:
            for item in select_learning_routes(all_descriptors, selector):
                if item.route_id not in seen:
                    seen.add(item.route_id)
                    chosen.append(item)
        annotated = tuple(_annotate_route(root, item) for item in chosen)
        if device is not None:
            mismatched = [route.route_id for route in annotated if route.target != device]
            if mismatched:
                joined = ", ".join(mismatched)
                raise BenchmarkError(
                    "BENCH_ARGUMENTS",
                    f"requested route(s) do not match --device {device}: {joined}",
                )
        selected = annotated
    else:
        annotated = tuple(_annotate_route(root, item) for item in all_descriptors)
        selected = (
            tuple(route for route in annotated if route.target == device)
            if device is not None
            else annotated
        )
    if not selected:
        raise BenchmarkError("BENCH_ARGUMENTS", "no benchmark routes match the requested selection")
    return selected, frozenset(route.target for route in selected)


@dataclass(frozen=True, slots=True)
class CampaignOptions:
    """Non-measurement-changing controls for `./kamerton bench run-benchmark`."""

    lock_path: Path
    routes: tuple[str, ...] = ()
    device: Literal["cpu", "gpu"] | None = None
    gpu_device_path: Path | None = None
    gpu_lock: Path | None = None
    hardware_device: Path | None = None
    blas_library: Path | None = None
    output_directory: Path | None = None
    machine_class: str | None = None
    power_mode: str | None = None
    known_defects_reviewed: bool = False
    known_defects: tuple[str, ...] = ()
    results_commit: str | None = None
    sys_root: Path = Path("/sys")
    sysfs_drm_root: Path = Path("/sys/class/drm")


def _validate_path_options(root: Path, options: CampaignOptions) -> None:
    if not options.lock_path.is_absolute() or ".." in options.lock_path.parts:
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "--lock must be a clean absolute path")
    if options.gpu_lock is not None and (
        not options.gpu_lock.is_absolute() or ".." in options.gpu_lock.parts
    ):
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "--gpu-lock must be a clean absolute path")
    if options.hardware_device is not None:
        discover_hardware_device_spec(root, explicit_path=options.hardware_device)
    if options.output_directory is not None:
        target = options.output_directory.absolute()
        if target.is_symlink():
            raise BenchmarkError(
                "BENCH_EXPORT_LOCATION", "--output-directory must not be a symlink"
            )
        if target.is_relative_to(root) or (
            target.exists() and target.resolve(strict=True).is_relative_to(root)
        ):
            raise BenchmarkError(
                "BENCH_EXPORT_LOCATION",
                "--output-directory must be outside the repository checkout",
            )
    if (
        options.results_commit is not None
        and SHA1_COMMIT_PATTERN.fullmatch(options.results_commit) is None
    ):
        raise BenchmarkError(
            "BENCH_ARGUMENTS",
            "--results-commit must be a 40-character lowercase hex Git SHA-1 commit",
        )


def validate_campaign_options(root: Path, options: CampaignOptions) -> None:
    """Validate all non-measurement-changing campaign CLI options fail-closed."""
    _validate_path_options(root, options)
    if (options.machine_class is None) != (options.power_mode is None):
        raise BenchmarkError(
            "BENCH_ARGUMENTS",
            "--machine-class and --power-mode must be provided together",
        )
    if options.machine_class is not None and options.machine_class not in MACHINE_CLASSES:
        raise BenchmarkError(
            "BENCH_ARGUMENTS", f"unsupported --machine-class: {options.machine_class}"
        )
    if options.power_mode is not None and options.power_mode not in POWER_MODES:
        raise BenchmarkError("BENCH_ARGUMENTS", f"unsupported --power-mode: {options.power_mode}")
    if options.known_defects and not options.known_defects_reviewed:
        raise BenchmarkError("BENCH_ARGUMENTS", "--known-defect requires --known-defects-reviewed")
    for defect in options.known_defects:
        if defect not in KNOWN_DEFECT_DESCRIPTIONS:
            raise BenchmarkError("BENCH_ARGUMENTS", f"unknown --known-defect: {defect!r}")


__all__ = [
    "ALL_BENCHMARK_ANCHORS",
    "SHA1_COMMIT_PATTERN",
    "CampaignOptions",
    "CampaignRoute",
    "discover_all_benchmark_routes",
    "select_campaign_routes",
    "validate_campaign_options",
]
