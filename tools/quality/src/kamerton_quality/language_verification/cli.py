"""One explicit development/release route; direct full coverage entrypoints stay strict."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

from .. import integrated_gpu_authority
from ..gate_registry import CoveredTests, RegistryError, add_repository, require_comparison_ref
from . import release, workflow

if TYPE_CHECKING:
    from kamerton_build.gpu_authority import GpuPlan


def _gpu_plan(root: Path, arguments: argparse.Namespace) -> GpuPlan | None:
    return integrated_gpu_authority.plan_from_environment(
        root,
        time_limit_seconds=getattr(arguments, "gpu_time_limit", None),
        priority=getattr(arguments, "gpu_priority", None),
    )


def development(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    output = getattr(arguments, "development_output", None)
    if not isinstance(output, Path):
        raise RegistryError("language development verification requires --development-output")
    state = getattr(arguments, "development_state", None)
    if state is not None and not isinstance(state, Path):
        raise RegistryError("language development state must be a path or absent")
    comparison = require_comparison_ref(arguments.comparison_ref)
    resolved_state = None if state is None else root / state
    with integrated_gpu_authority.using_plan(_gpu_plan(root, arguments)):
        return workflow.run(
            root,
            comparison,
            resolved_state,
            root / output,
            fail_fast=bool(getattr(arguments, "fail_fast", False)),
        )


def register(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    ordinary: Callable[[argparse.Namespace, CoveredTests | None], bool],
) -> None:
    parser = commands.add_parser("verify-languages")
    add_repository(parser)
    parser.add_argument("--comparison-ref", required=True)
    parser.add_argument("--development-state", type=Path)
    parser.add_argument("--development-output", type=Path)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--release-output", type=Path)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--gpu-time-limit", type=float)
    parser.add_argument("--gpu-priority", type=int)

    def execute(arguments: argparse.Namespace) -> int:
        if arguments.release:
            if arguments.development_state is not None or arguments.development_output is not None:
                raise RegistryError("release verification accepts no development pass state")
            root = cast(Path, arguments.repository_root).resolve()
            if arguments.release_output is None:
                raise RegistryError("release verification requires --release-output")
            with integrated_gpu_authority.using_plan(_gpu_plan(root, arguments)):
                return release.run(
                    root,
                    lambda covered: ordinary(arguments, covered),
                    root / arguments.release_output,
                    fail_fast=bool(getattr(arguments, "fail_fast", False)),
                )
        if arguments.release_output is not None:
            raise RegistryError("development verification accepts no release output")
        return development(arguments)

    parser.set_defaults(handler=execute, require_complete=True)
