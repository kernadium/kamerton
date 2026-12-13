"""Fail-fast error reporting and child-host supervision helpers for kamerton_build."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn, cast

from . import native_rows
from .registry import BuildError


def raise_integrated_failure(
    observed: int, output: Path, data: dict[str, Any], *, fail_fast: bool
) -> NoReturn:
    """Raise the structured BuildError for a failed integrated verification run."""
    early = (
        importlib.import_module("kamerton_quality.fail_fast").read_early_stop(
            output / "report.json"
        )
        if fail_fast
        else None
    )
    if early is not None:
        data.update(stopped_early=True, fail_fast=dict(early), summary=early["summary"])
        detail = f": {early['summary']}"
    else:
        detail = ""
    raise BuildError(
        f"Integrated verification failed ({observed}){detail}; inspect {data['report']} and "
        "command output. No complete PASS is claimed.",
        observed if observed in range(1, 7) else 1,
        data,
    )


def raise_global_guard_failure(selected: Sequence[object], *, fail_fast: bool) -> NoReturn:
    """Raise the structured BuildError when shared source guards fail before native rows."""
    if fail_fast:
        fail_fast_mod = importlib.import_module("kamerton_quality.fail_fast")
        early = fail_fast_mod.early_stop_document(
            "global_checks", fail_fast_mod.component_row_count(selected)
        )
        raise BuildError(
            f"Shared manual-core/architecture guard failed: {early['summary']}; "
            "repair reported source.",
            1,
            {"stopped_early": True, "fail_fast": early, "summary": early["summary"]},
        )
    raise BuildError("Shared manual-core/architecture guard failed; repair reported source.", 1)


def raise_native_gate_failure(
    commands: list[dict[str, Any]], logs: Path, *, fail_fast: bool
) -> NoReturn:
    """Raise the structured BuildError when one or more native gate rows fail."""
    early = native_rows.early_stop_summary(commands) if fail_fast else None
    if early is not None:
        raise BuildError(
            f"Native gate failed: {early['summary']}; inspect its command output, also kept "
            f"per command in {logs}. No PASS baseline advanced.",
            1,
            {
                "stopped_early": True,
                "fail_fast": early,
                "summary": early["summary"],
                "command_logs": str(logs),
            },
        )
    raise BuildError(
        "Native gate failed; inspect its command output, also kept per command in "
        f"{logs}. No PASS baseline advanced.",
        1,
    )


def run_host_child(
    python: Path, root: Path, command: list[str], child: Mapping[str, str], *, supervised: bool
) -> tuple[int, str]:
    """Run a re-entered quality-host child either directly or under fail-fast supervision."""
    if supervised:
        return native_rows.run_supervised_host_child(python, root, command, child)
    done = subprocess.run(
        command,
        cwd=root,
        env=child,
        check=False,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
    )
    return done.returncode, done.stdout


def parse_host_child_envelope(returncode: int, stdout: str) -> dict[str, Any]:
    """Decode a re-entered quality-host JSON envelope and raise BuildError on failure."""
    try:
        envelope = json.loads(stdout)
        data, errors = envelope["data"], envelope["errors"]
        if not isinstance(data, dict) or not isinstance(errors, list):
            raise TypeError("child envelope data/errors have the wrong shape")
        messages = [item["message"] for item in errors]
        if not all(isinstance(message, str) for message in messages):
            raise TypeError("child diagnostics must be strings")
    except (ValueError, KeyError, TypeError) as error:
        raise BuildError(
            f"Quality-host child exited {returncode} without a command envelope; "
            "inspect the printed command and stderr, then repair that child failure.",
            1,
        ) from error
    if returncode:
        raise BuildError(
            "; ".join(messages) or f"Quality-host child exited {returncode}; inspect stderr.",
            returncode if returncode in range(1, 7) else 1,
            data,
        )
    return cast(dict[str, Any], data)
