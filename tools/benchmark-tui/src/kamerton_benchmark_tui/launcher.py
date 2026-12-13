"""Start the benchmark TUI against one harness state directory."""

from __future__ import annotations

import argparse
import getpass
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from .machine_interface.client import HarnessClient, HarnessLocation, validate_actor
from .machine_interface.subprocess_transport import SubprocessTransport
from .textual_frontend.app import BenchmarkApp

# The harness command line's import path: its own package and the canonical reference, through
# which it locates the stored answers it binds.
HARNESS_PATHS = ("tools/test-harness/src", "canonical-reference/src")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kamerton-benchmark-tui",
        description="Terminal front end for the Kamerton benchmark harness.",
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--state-root",
        type=Path,
        help="harness state directory below build/benchmark (default: the harness's own)",
    )
    parser.add_argument(
        "--actor",
        type=validate_actor,
        default=getpass.getuser(),
        help="audit label (default: OS username); 1-64 letters/digits/_.-; not authentication",
    )
    parser.add_argument(
        "--harness-command",
        help="override the harness command (split like a shell); defaults to this checkout's "
        "harness using the current Python interpreter",
    )
    return parser


def harness_command(repository_root: Path) -> list[str]:
    """This checkout's harness command line, run by the current Python interpreter."""
    path = ":".join(str(repository_root / relative) for relative in HARNESS_PATHS)
    return ["env", f"PYTHONPATH={path}", sys.executable, "-B", "-m", "kamerton_benchmark"]


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    repository_root: Path = arguments.repository_root.resolve()
    command = (
        shlex.split(arguments.harness_command)
        if arguments.harness_command
        else harness_command(repository_root)
    )
    transport = SubprocessTransport(command, repository_root)
    location = HarnessLocation(repository_root, arguments.state_root)
    client = HarnessClient(transport, location, arguments.actor)
    BenchmarkApp(client).run()
    return 0


def entrypoint() -> None:
    raise SystemExit(main())
