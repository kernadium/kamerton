"""Synthetic reports, inputs and evidence fixtures for canonical-suite coverage controls."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import (
    CANONICAL_REFERENCE_SOURCE_ROOT,
    CensusFile,
    sha256_bytes,
)
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.coverage_rust import coverage_rust_input

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_INPUT_SHA256 = "a" * 64
_CANONICAL = f"{CANONICAL_REFERENCE_SOURCE_ROOT}/source.py"
_OTHER = "tools/other/source.py"
_SUITE_NAME = coverage_artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME
_SUITE_PATH = coverage_artifacts.PYTHON_CANONICAL_SUITE_RAW_PATH
_SUITE_COMMAND = coverage_artifacts.PYTHON_CANONICAL_SUITE_COMMAND_ID
_PYTHON = coverage_artifacts.PYTHON_CLI_INPUT
_SUITE = coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT
_DOTNET = coverage_artifacts.DOTNET_CLI_INPUT
_RUST = coverage_rust_input.RUST_CLI_INPUT
_FOUR_ENGINES = ("dotnet_educational", "dotnet_optimized", "python_triton", "rust_educational")
_ORPHANS = Path("build/coverage/python/failed/orphans")


def _file(covered: int, total: int, branches: tuple[int, int] = (0, 0)) -> dict[str, object]:
    return {
        "excluded_lines": [],
        "summary": {
            "covered_branches": branches[0],
            "covered_lines": covered,
            "excluded_lines": 0,
            "num_branches": branches[1],
            "num_statements": total,
        },
    }


def _report(files: Mapping[str, object], version: str = "7.18.0") -> dict[str, object]:
    return {"files": dict(files), "meta": {"branch_coverage": True, "version": version}}


def _census(root: Path, *rows: tuple[str, str]) -> tuple[CensusFile, ...]:
    census: list[CensusFile] = []
    for relative, owner in rows:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n", encoding="utf-8")
        content = path.read_bytes()
        census.append(CensusFile(relative, len(content), sha256_bytes(content), owner))
    return tuple(census)


def _decision() -> dict[str, Any]:
    path = _REPOSITORY_ROOT / "spec/decisions/COV-001.json"
    return cast(dict[str, Any], json.loads(path.read_bytes()))


def _with_inputs(execution: Mapping[str, object], inputs: tuple[str, ...]) -> dict[str, object]:
    commands = [
        dict(command) for command in cast(list[Mapping[str, object]], execution["commands"])
    ]
    argv = cast(list[str], commands[-1]["argv"])
    kept = [
        token for index, token in enumerate(argv) if "--input" not in argv[index - 1 : index + 1]
    ]
    marker = kept.index("--output-root")
    replaced = [token for item in inputs for token in ("--input", item)]
    commands[-1]["argv"] = [*kept[:marker], *replaced, *kept[marker:]]
    return {**execution, "commands": commands}


def _write(root: Path, relative: str, content: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _verify_command() -> dict[str, object]:
    argv = ["verify", "--input", _PYTHON, "--input", _SUITE, "--output-root", "out"]
    return {"argv": argv, "expected_exit": 0, "id": "coverage_verify"}


def _boundary_report(command: Mapping[str, object]) -> dict[str, object]:
    return {
        "coverage_input_sha256": _INPUT_SHA256,
        "execution": {
            "self_verifying_command": {
                "argv": command["argv"],
                "expected_exit": command["expected_exit"],
                "id": command["id"],
                "observation_boundary": "outer coverage execute runner",
            }
        },
    }


def _write_generation(directory: Path, payloads: Mapping[str, bytes]) -> Path:
    directory.mkdir(parents=True)
    for name, content in payloads.items():
        (directory / name).write_bytes(content)
    coverage_artifacts.write_sums(directory, tuple(directory / name for name in payloads))
    return directory


def _official_state(root: Path) -> coverage_execution._RunState:
    return coverage_execution._RunState(
        root,
        coverage_execution.default_coverage_paths(root),
        {},
        True,
        bound=(_INPUT_SHA256, {}),
        journal_started=True,
        prebuild_sha256=_INPUT_SHA256,
        canonical_suite_active=True,
    )
