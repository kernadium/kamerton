"""Command-line registration for running every registered forward-session route."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from ..forward_diagnostics.diagnostic_plan import diagnose_forward_plan
from ..jsonio import JsonObject
from ..measurement.measurement_parameters import parse_fitness_overrides
from ..runtime.standalone_cpu_build import ROCM_REQUIRED_ENGINES
from ..storage.queue_control import default_actor
from ..storage.store import FileStore
from .runner import RouteRunOptions, run_routes


def _fitness_pairs(raw: list[str]) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(f"{name}={value}" for name, value in parse_fitness_overrides(raw).items())


def _diagnose(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    return diagnose_forward_plan(root, arguments.plan, store, arguments.seconds)


def _run_routes_command(arguments: argparse.Namespace, root: Path, store: FileStore) -> JsonObject:
    options = RouteRunOptions(
        lock_path=arguments.lock,
        device=str(arguments.device),
        routes=tuple(arguments.route),
        workload_profile=arguments.workload_profile,
        gpu_device_path=arguments.gpu_device_path,
        tuning_store=arguments.tuning_store,
        tuning_fill=str(arguments.tuning_fill),
        observe_runtime=not bool(arguments.no_observe_runtime),
        run_reference_check=not bool(arguments.skip_reference_check),
        retry_when_busy=bool(arguments.retry_when_busy),
        deferred_retries=True,
        dry_run=bool(arguments.dry_run),
        fitness_overrides=_fitness_pairs(list(arguments.fitness_check)),
        output_path=arguments.summary_output,
        standalone_cpu_build=bool(arguments.standalone_cpu_build),
    )
    return run_routes(root, store, options)


def _add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tuning-store",
        type=Path,
        help="absolute tuning-choice store directory (defaults to KAMERTON_TUNING_STORE if set)",
    )
    parser.add_argument(
        "--tuning-fill",
        choices=("auto", "always", "never"),
        default="auto",
        help="how to fill tuning stores on the untimed correctness plan before replay "
        "(default: auto)",
    )
    parser.add_argument(
        "--no-observe-runtime",
        action="store_true",
        help="do not launch observe-session-runtime automatically for Julia/Python routes",
    )
    parser.add_argument(
        "--skip-reference-check",
        action="store_true",
        help="skip post-run reference-check after each timed route finishes",
    )
    parser.add_argument(
        "--retry-when-busy",
        action="store_true",
        help="retry timed route runs refused only because the host was busy",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list selected routes and planned tuning-store actions without running engines",
    )
    parser.add_argument(
        "--output",
        dest="summary_output",
        type=Path,
        help="optional extra path where the canonical JSON summary is created once",
    )
    parser.add_argument(
        "--standalone-cpu-build",
        action="store_true",
        help=(
            "CPU routes only: use standalone CPU build recipes for engines that declare one "
            f"({', '.join(sorted(ROCM_REQUIRED_ENGINES))}) on hosts without ROCm; standalone "
            "CPU results are never publishable"
        ),
    )
    parser.add_argument(
        "--actor",
        default=default_actor(),
        help="audit label only; not authentication",
    )


def register_route_runner_command[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser],
    finish: Callable[..., None],
    add_fitness_check: Callable[[argparse.ArgumentParser], None],
) -> None:
    """Register the top-level run-routes benchmark command."""
    parser = commands.add_parser(
        "run-routes",
        help=(
            "prepare, fill cold tuning stores, run, and check every registered route. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    parser.add_argument(
        "--lock",
        type=Path,
        help="absolute shared machine lock path (required unless --dry-run is set)",
    )
    parser.add_argument(
        "--device",
        choices=("all", "cpu", "gpu"),
        default="all",
        help="select all registered routes, CPU routes only, or GPU routes only (default: all)",
    )
    parser.add_argument(
        "--route",
        action="append",
        default=[],
        metavar="ROUTE",
        help="select one registered route (repeatable; omit to run all routes matching --device)",
    )
    parser.add_argument(
        "--workload-profile",
        type=Path,
        help="shared diagnostic network profile; omit for the stored-answer smoke workload",
    )
    parser.add_argument(
        "--gpu-device-path",
        type=Path,
        help="GPU routes only: explicit sysfs device directory under /sys",
    )
    _add_execution_arguments(parser)
    add_fitness_check(parser)
    finish(parser, "run-routes", _run_routes_command)
    diagnostic = commands.add_parser(
        "diagnose-forward",
        help=(
            "exercise a prepared forward point after loading; does not produce a speed or bundle. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    diagnostic.add_argument("--plan", type=Path, required=True, help="prepared correctness plan")
    diagnostic.add_argument("--seconds", type=int, default=10, help="collection budget after READY")
    finish(diagnostic, "diagnose-forward", _diagnose)


__all__ = ["register_route_runner_command"]
