"""Run the existing coverage CLI and attest the collector it actually used."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from coverage import Coverage
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from .. import execution_resources
from ..coverage_core.coverage_gate import CoverageError
from .coverage_python_core_policy import SUITES, enabled, select_core, validate_selection

MARKER = "KAMERTON_COVERAGE_CORE="
_MINIMUM_ARGUMENTS = 2
_MAXIMUM_MARKERS = 2


def wrapped_argv(root: Path, command_id: object, argv: tuple[str, ...]) -> tuple[str, ...]:
    """The registered argv remains the scope authority; no independent suite list exists."""
    if not enabled(root):
        return argv
    if command_id not in SUITES and argv[1:4] != ("-m", "coverage", "run"):
        return argv
    if command_id not in SUITES:
        raise CoverageError(
            "COV001_INVALID_INPUT", "Python coverage suite has no source-floor binding"
        )
    if argv[1:4] != ("-m", "coverage", "run"):
        raise CoverageError("COV001_INVALID_INPUT", "Python coverage invocation differs")
    try:
        module_index = argv.index("-m", 4)
    except ValueError as error:
        raise CoverageError(
            "COV001_INVALID_INPUT", "Python coverage module target is absent"
        ) from error
    if argv[module_index + 1 : module_index + 2] != ("pytest",):
        raise CoverageError("COV001_INVALID_INPUT", "Python coverage suite target differs")
    return (*argv[:module_index], "-m", __name__, str(command_id), *argv[module_index:])


def observation(stderr: bytes, command_id: str) -> tuple[Mapping[str, object], bytes]:
    lines = stderr.decode("utf-8", errors="replace").splitlines(keepends=True)
    records = [line[len(MARKER) :] for line in lines if line.startswith(MARKER)]
    if len(records) != 1:
        raise CoverageError(
            "COV001_PYTHON_CORE", "actual Python coverage core was not recorded once"
        )
    try:
        record = loads_unique_json(records[0])
    except (StrictJsonError, UnicodeError, RecursionError) as error:
        raise CoverageError("COV001_PYTHON_CORE", "Python core marker JSON is malformed") from error
    if not isinstance(record, dict) or record.get("command_id") != command_id:
        raise CoverageError("COV001_PYTHON_CORE", "Python coverage core observation differs")
    return record, "".join(line for line in lines if not line.startswith(MARKER)).encode()


def run_child(
    argv: Sequence[str],
    root: Path,
    environment: Mapping[str, str],
    log_stem: Path | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Stream real suite output immediately; retain only a bounded attestation census."""
    markers: list[bytes] = []

    def retain(line: bytes) -> bool:
        if line.startswith(MARKER.encode()) and len(markers) < _MAXIMUM_MARKERS:
            markers.append(line)
            return True
        return False

    status = execution_resources.run_forwarded(
        argv,
        cwd=root,
        env=environment,
        log_stem=log_stem,
        route=execution_resources.StreamRoute(retain_stderr_line=retain),
    )
    return subprocess.CompletedProcess(argv, status, stderr=b"".join(markers))


def validate_record(record: object, command_id: str, *, root: Path) -> None:
    """Passing retained receipts must carry a matching real collector and a lawful selection."""
    if not isinstance(record, dict) or record.get("command_id") != command_id:
        raise CoverageError(
            "COV001_PYTHON_CORE", "Python core record is absent or names another suite"
        )
    expected = record.get("expected_core")
    if (
        expected != "SysMonitor"
        or record.get("actual_core") != expected
        or record.get("status") != "passed"
    ):
        raise CoverageError("COV001_PYTHON_CORE", "actual Python collector differs from selection")
    validate_selection(root, record, command_id)


def observation_fields(
    record: Mapping[str, object],
    command_id: object,
    required: bool,
    root: Path | None = None,
) -> set[str]:
    fields = {"argv", "id", "observed_exit"}
    if required and command_id in SUITES:
        if root is None:
            raise CoverageError("COV001_PYTHON_CORE", "Python core repository root is required")
        fields.add("python_coverage_core")
        validate_record(record.get("python_coverage_core"), str(command_id), root=root)
    return fields


def validate_command_observation(
    observation: Mapping[str, object],
    command: Mapping[str, object],
    required: bool,
    root: Path | None = None,
) -> None:
    argv = command.get("argv")
    if (
        required
        and command.get("id") in SUITES
        and (not isinstance(argv, list) or argv[1:4] != ["-m", "coverage", "run"])
    ):
        raise CoverageError("COV001_PYTHON_CORE", "Python coverage invocation differs")
    if (
        required
        and isinstance(argv, list)
        and argv[1:4] == ["-m", "coverage", "run"]
        and command.get("id") not in SUITES
    ):
        raise CoverageError("COV001_PYTHON_CORE", "Python suite source-floor binding is absent")
    fields = observation_fields(observation, command.get("id"), required, root)
    if (
        set(observation) != fields
        or observation.get("argv") != command.get("argv")
        or observation.get("id") != command.get("id")
        or type(observation.get("observed_exit")) is not int
        or observation.get("observed_exit") != command.get("expected_exit")
    ):
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "command observation differs")


def run(command_id: str, arguments: Sequence[str]) -> int:
    root = Path.cwd().resolve()
    selected = dict(select_core(root, command_id))
    expected = selected["expected_core"]
    argv = list(arguments)
    if argv[:2] != ["-m", "pytest"]:
        raise CoverageError(
            "COV001_INVALID_INPUT", "coverage core wrapper only runs pytest modules"
        )
    collector = Coverage.current()
    actual: object = None
    previous_argv = sys.argv
    try:
        if collector is not None:
            actual = dict(collector.sys_info()).get("core")
        if actual != expected:
            raise CoverageError(
                "COV001_PYTHON_CORE", f"expected {expected}, actually used {actual}"
            )
        sys.argv = argv[1:]
        runpy.run_module("pytest", run_name="__main__", alter_sys=True)
        result = 0
    except SystemExit as error:
        result = 0 if error.code is None else error.code if isinstance(error.code, int) else 1
        if error.code is not None and not isinstance(error.code, int):
            print(error.code, file=sys.stderr)
    finally:
        sys.argv = previous_argv
        if collector is not None:
            actual = dict(collector.sys_info()).get("core")
        selected.update(actual_core=actual, status="passed" if actual == expected else "failed")
        print(MARKER + json.dumps(selected, sort_keys=True, separators=(",", ":")), file=sys.stderr)
    if actual != expected:
        raise CoverageError("COV001_PYTHON_CORE", f"expected {expected}, actually used {actual}")
    return result


def main(arguments: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if arguments is None else arguments)
    try:
        if len(argv) < _MINIMUM_ARGUMENTS or argv[0] not in SUITES:
            raise CoverageError("COV001_INVALID_INPUT", "Python coverage suite is not registered")
        return run(argv[0], argv[1:])
    except (OSError, ValueError, SyntaxError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
