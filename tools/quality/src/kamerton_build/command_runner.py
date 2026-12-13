"""Closed subprocess execution helpers decoupled from family frontdoor adapters."""

from __future__ import annotations

import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import BinaryIO

from . import process_environment


def print_command(argv: list[str], child: Mapping[str, str] | None = None) -> None:
    """Print closed native inputs, or argv only when verification inherits the true caller."""
    command = (
        ["env", "-i", *(f"{name}={value}" for name, value in sorted(child.items())), *argv]
        if child is not None
        else argv
    )
    print("$ " + shlex.join(command), file=sys.stderr, flush=True)


def run_with_environment(
    root: Path,
    argv: list[str],
    child: Mapping[str, str],
    *,
    inputs: Mapping[str, str] | None = None,
    output: BinaryIO | None = None,
) -> int:
    """Execute one command under a prepared child environment, preserving device visibility."""
    effective = dict(child)
    effective.update(inputs or {})
    effective_argv = process_environment.preserve_device_visibility(argv, effective)
    print_command(effective_argv, effective)
    return subprocess.run(
        effective_argv,
        cwd=root,
        env=effective,
        check=False,
        stdout=output if output is not None else sys.stderr,
    ).returncode


def run_command(
    root: Path,
    argv: list[str],
    *,
    setup: bool = False,
    inputs: Mapping[str, str] | None = None,
    output: BinaryIO | None = None,
) -> int:
    """Execute one command in a closed native environment without loading family adapters."""
    child = process_environment.environment(
        process_environment.caller_environment(process_environment.CALLER_VARIABLES),
        setup=setup,
        root=root,
    )
    return run_with_environment(root, argv, child, inputs=inputs, output=output)
