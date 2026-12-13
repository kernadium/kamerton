"""Find CMake script tests selected by the registered, unfiltered CTest commands."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from .gate_registry import RegistryError

_PARALLEL_COUNT = re.compile(r"[1-9][0-9]*")
_MIN_CTEST_TOKENS = 4
_PARALLEL_ARG_COUNT = 2


def ctest_test_dir(command: Sequence[str]) -> str:
    """Validate an unfiltered CTest command (allowing --parallel N only on CPU host builds)."""
    if (
        list(command[1:2]) != ["--test-dir"]
        or len(command) < _MIN_CTEST_TOKENS
        or command[3] != "--output-on-failure"
    ):
        raise RegistryError(f"Cannot trace CTest selection: {list(command)}")
    test_dir = command[2]
    rest = list(command[4:])
    if not rest:
        return test_dir
    if (
        len(rest) == _PARALLEL_ARG_COUNT
        and rest[0] == "--parallel"
        and _PARALLEL_COUNT.fullmatch(rest[1])
    ):
        if "gate-device" in test_dir or "rocm" in Path(test_dir).name:
            raise RegistryError(
                f"GPU device CTest row must stay serial without --parallel: {list(command)}"
            )
        return test_dir
    raise RegistryError(f"Cannot trace CTest selection: {list(command)}")


def _is_disabled_entry(entry: dict[str, Any], context: str) -> bool:
    properties = entry.get("properties", [])
    if not isinstance(properties, list) or not all(isinstance(prop, dict) for prop in properties):
        raise RegistryError(f"Malformed CTest JSON listing for {context}: invalid 'properties'")
    return any(prop.get("name") == "DISABLED" and bool(prop.get("value")) for prop in properties)


def enabled_ctest_commands(raw_stdout: str, context: str) -> list[tuple[str | None, list[str]]]:
    """Parse CTest --show-only=json-v1 output and return (name, argv) for enabled entries."""
    payload = json.loads(raw_stdout)
    tests = payload.get("tests") if isinstance(payload, dict) else None
    if not isinstance(tests, list) or not all(isinstance(entry, dict) for entry in tests):
        raise RegistryError(f"Malformed CTest JSON listing for {context}: missing 'tests' list")
    entries: list[tuple[str | None, list[str]]] = []
    for test in cast(list[dict[str, Any]], tests):
        if _is_disabled_entry(test, context):
            continue
        argv = test.get("command", [])
        if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
            raise RegistryError(f"Malformed CTest JSON listing for {context}: invalid 'command'")
        raw_name = test.get("name")
        entries.append((raw_name if isinstance(raw_name, str) else None, cast(list[str], argv)))
    return entries


def unrun_scripts(root: Path, files: list[str], commands: list[list[str]]) -> list[str]:
    scripts = {name for name in files if "/tests/" in name and name.endswith(".cmake")}
    if not scripts:
        return []
    for command in commands:
        if Path(command[0]).name != "ctest":
            continue
        test_dir = ctest_test_dir(command)
        listing = subprocess.run(
            [command[0], "--test-dir", test_dir, "--output-on-failure", "--show-only=json-v1"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        for _name, argv in enabled_ctest_commands(listing.stdout, test_dir):
            if not argv or Path(argv[0]).name != "cmake" or "-P" not in argv:
                continue
            mode = argv.index("-P")
            if not all(arg.startswith("-D") for arg in argv[1:mode]) or mode + 1 >= len(argv):
                continue
            script = Path(argv[mode + 1])
            if script.is_absolute() and script.is_relative_to(root):
                scripts.discard(script.relative_to(root).as_posix())
    return sorted(scripts)
