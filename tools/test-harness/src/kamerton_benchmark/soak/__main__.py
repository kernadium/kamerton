"""Command-line entry point for the standalone soak runner."""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from ..jsonio import JsonObject, JsonValue, canonical_json_bytes
from ..machine.exclusive_gpu import exclusive_gpu_lease
from .engine_driver import EngineSoakDriver
from .runner import render_soak_curves_svg, run_soak_session
from .spec import (
    DEFAULT_SOAK_SETTINGS,
    SoakSettings,
    soak_route_spec,
    soak_route_table,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kamerton_benchmark.soak",
        description="Run a standalone long-running soak session reusing existing engine commands.",
    )
    parser.add_argument("--repository-root", type=Path, default=Path())
    parser.add_argument("--list-routes", action="store_true")
    parser.add_argument("--engine")
    parser.add_argument("--backend")
    parser.add_argument(
        "--device",
        type=str.upper,
        choices=("CPU", "GPU"),
        help="required when the engine/backend pair serves both CPU and GPU",
    )
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--warmup-seconds", type=int, default=DEFAULT_SOAK_SETTINGS.warmup_seconds)
    parser.add_argument(
        "--measured-seconds", type=int, default=DEFAULT_SOAK_SETTINGS.measured_seconds
    )
    parser.add_argument(
        "--minute-interval-seconds",
        type=int,
        default=DEFAULT_SOAK_SETTINGS.minute_interval_seconds,
    )
    parser.add_argument(
        "--memory-growth-ratio-max",
        type=float,
        default=DEFAULT_SOAK_SETTINGS.memory_growth_ratio_max,
    )
    parser.add_argument(
        "--memory-growth-floor-bytes",
        type=int,
        default=DEFAULT_SOAK_SETTINGS.memory_growth_floor_bytes,
    )
    parser.add_argument(
        "--loss-explosion-ratio-max",
        type=float,
        default=DEFAULT_SOAK_SETTINGS.loss_explosion_ratio_max,
    )
    parser.add_argument(
        "--slowdown-flag-ratio-max",
        type=float,
        default=DEFAULT_SOAK_SETTINGS.slowdown_flag_ratio_max,
    )
    parser.add_argument(
        "--gpu-poll-interval-ms",
        type=int,
        default=DEFAULT_SOAK_SETTINGS.gpu_poll_interval_ns // 1_000_000,
    )
    parser.add_argument(
        "--gpu-lock",
        type=Path,
        default=None,
        help="absolute path to the machine-wide GPU authority lock file",
    )
    return parser


def _write_outputs(report: JsonObject, output_path: Path | None, svg_path: Path | None) -> None:
    payload = canonical_json_bytes(report)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(payload)
    else:
        sys.stdout.write(payload.decode("utf-8") + "\n")
    if svg_path is not None:
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(render_soak_curves_svg(report), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    repo_root = args.repository_root.resolve(strict=True)
    if args.list_routes:
        rows: list[JsonValue] = [spec._asdict() for spec in soak_route_table(repo_root)]
        sys.stdout.write(canonical_json_bytes({"routes": rows}).decode("utf-8") + "\n")
        return 0
    if not args.engine or not args.backend:
        raise SystemExit("pass --list-routes or both --engine and --backend")
    try:
        route = soak_route_spec(repo_root, args.engine, args.backend, device=args.device)
    except ValueError as error:
        parser.error(str(error))
    settings = SoakSettings(
        warmup_seconds=args.warmup_seconds,
        measured_seconds=args.measured_seconds,
        minute_interval_seconds=args.minute_interval_seconds,
        memory_growth_ratio_max=args.memory_growth_ratio_max,
        memory_growth_floor_bytes=args.memory_growth_floor_bytes,
        loss_explosion_ratio_max=args.loss_explosion_ratio_max,
        slowdown_flag_ratio_max=args.slowdown_flag_ratio_max,
        gpu_poll_interval_ns=args.gpu_poll_interval_ms * 1_000_000,
    )
    with ExitStack() as stack:
        stack.enter_context(
            exclusive_gpu_lease("standalone training soak CLI", lock_path=args.gpu_lock)
        )
        work_dir = (
            args.work_dir
            if args.work_dir is not None
            else Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="kamerton-soak-")))
        )
        driver = stack.enter_context(EngineSoakDriver(repo_root, route, work_dir))
        report = run_soak_session(route, driver, settings)
    _write_outputs(report, args.output, args.svg)
    return 0 if report.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
