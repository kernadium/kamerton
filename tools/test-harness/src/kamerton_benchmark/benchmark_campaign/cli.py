"""CLI registration for `./kamerton bench run-benchmark`."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

from ..jsonio import JsonObject
from ..publication.public_rows.validation import (
    KNOWN_DEFECT_DESCRIPTIONS,
    MACHINE_CLASSES,
    POWER_MODES,
)
from ..storage.store import FileStore
from .coordinator import CampaignOptions, run_benchmark_campaign

type _Finish = Callable[..., None]


def _run_benchmark_command(
    arguments: argparse.Namespace, root: Path, store: FileStore
) -> JsonObject:
    raw_device = arguments.device
    device = cast(Literal["cpu", "gpu"] | None, raw_device)
    options = CampaignOptions(
        lock_path=arguments.lock,
        routes=tuple(arguments.route),
        device=device,
        gpu_device_path=arguments.gpu_device_path,
        gpu_lock=arguments.gpu_lock,
        hardware_device=arguments.hardware_device,
        blas_library=arguments.blas_library,
        output_directory=arguments.output_directory,
        machine_class=arguments.machine_class,
        power_mode=arguments.power_mode,
        known_defects_reviewed=arguments.known_defects_reviewed,
        known_defects=tuple(arguments.known_defect),
        results_commit=arguments.results_commit,
    )
    return run_benchmark_campaign(root, store, options)


def _register_export_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=None,
        help="optional directory outside the checkout for public campaign export outputs",
    )
    parser.add_argument(
        "--machine-class",
        choices=tuple(sorted(MACHINE_CLASSES)),
        default=None,
        help="owner-declared machine class (paired with --power-mode)",
    )
    parser.add_argument(
        "--power-mode",
        choices=tuple(sorted(POWER_MODES)),
        default=None,
        help="owner-declared machine power mode (paired with --machine-class)",
    )
    parser.add_argument(
        "--known-defects-reviewed",
        action="store_true",
        default=False,
        help="declare that curated known defects were reviewed for exported public rows",
    )
    parser.add_argument(
        "--known-defect",
        action="append",
        default=[],
        choices=tuple(sorted(KNOWN_DEFECT_DESCRIPTIONS)),
        help="curated known defect identifier (repeatable; requires --known-defects-reviewed)",
    )
    parser.add_argument(
        "--results-commit",
        default=None,
        help="optional 40-char Git results commit ID to emit portable hardware-probe-evidence.json",
    )


def register_benchmark_campaign_command[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: _Finish
) -> None:
    """Register the public `./kamerton bench run-benchmark` campaign command."""
    parser = commands.add_parser(
        "run-benchmark",
        help=(
            "run or resume the complete benchmark campaign (library references, GPU memory check, "
            "forward batch-1, forward batch-16384, and training under clause 9)"
        ),
    )
    parser.add_argument(
        "--lock",
        required=True,
        type=Path,
        help="clean absolute shared machine lock path",
    )
    parser.add_argument(
        "--route",
        action="append",
        default=[],
        metavar="ROUTE",
        help="select one route (repeatable; omit to run all 21 benchmark routes)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default=None,
        help="select only CPU routes or only GPU routes (including PyTorch anchors)",
    )
    parser.add_argument(
        "--gpu-device-path",
        type=Path,
        default=None,
        help="explicit GPU sysfs device directory under /sys",
    )
    parser.add_argument(
        "--gpu-lock",
        type=Path,
        default=None,
        help="clean absolute GPU lease lock path for library-reference probes",
    )
    parser.add_argument(
        "--hardware-device",
        type=Path,
        default=None,
        help="explicit hardware-device/v1 JSON specification path",
    )
    parser.add_argument(
        "--blas-library",
        type=Path,
        default=None,
        help="explicit OpenBLAS shared library path for CPU library-reference probes",
    )
    _register_export_arguments(parser)
    finish(parser, "run-benchmark", _run_benchmark_command)


__all__ = ["register_benchmark_campaign_command"]
