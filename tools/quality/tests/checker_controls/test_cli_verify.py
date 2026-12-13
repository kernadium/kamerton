"""Coverage verify CLI routing and input binding controls."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality import cli
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_cpp import coverage_cpp, coverage_cpp_input
from kamerton_quality.coverage_evidence import coverage_evidence
from kamerton_quality.coverage_evidence.coverage_evidence import RetentionRequest
from kamerton_quality.coverage_julia import coverage_julia_bridge, coverage_julia_input
from kamerton_quality.coverage_rust import coverage_rust_input
from kamerton_quality.gate_registry import load_json_object

_INPUT_SHA256 = "a" * 64
_RAW = coverage_cpp.CPP_RAW_PATH


def test_should_leave_reference_dependencies_unloaded_when_importing_quality_cli() -> None:
    # Given: a fresh interpreter using this test process's import paths.
    program = (
        f"import sys; sys.path[:] = {sys.path!r}; "
        "import kamerton_quality.cli; "
        "blocked = {'numpy', 'kamerton_canonical', 'kamerton_benchmark', "
        "'kamerton_quality.checker_controls.reference_answer_mutations'}; "
        "assert not (loaded := blocked & sys.modules.keys()), sorted(loaded)"
    )
    # When: it imports the quality CLI.
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, check=False)
    # Then: it can import the CLI without loading any reference-answer dependencies.
    assert result.returncode == 0, result.stderr.decode()


def _retain_request(
    requests: list[RetentionRequest], retained: Path, request: RetentionRequest
) -> Path:
    requests.append(request)
    return retained


def _execution() -> dict[str, object]:
    root = Path(__file__).resolve().parents[4]
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    execution = cast(Mapping[str, object], decision["execution"])
    registered = cast(list[Mapping[str, object]], execution["admitted_language_commands"])
    return {
        "shell": False,
        "commands": [{"id": "coverage_verify", "argv": ["verify", "--output-root", "out"]}],
        "admitted_language_commands": [
            row for row in registered if row.get("activation_quality_component_id") == "julia"
        ],
        "dotnet_preparation_commands": [],
    }


@pytest.mark.parametrize(
    ("julia_active", "omit_julia_input"),
    ((False, False), (True, False), (True, True)),
    ids=("pre-julia", "julia-native-and-bridge", "missing-julia-inputs"),
)
def test_should_verify_report_when_census_and_input_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, julia_active: bool, omit_julia_input: bool
) -> None:
    # Given: a coverage report whose census and input identities match
    arguments = cli.build_parser().parse_args(
        [
            "coverage",
            "verify",
            "--repository-root",
            str(tmp_path),
            "--census",
            "census.json",
            "--checker-receipt",
            "check.json",
            "--mutation-receipt",
            "mutate.json",
            "--input",
            "python=build/coverage/python/coverage.json",
            "--output-root",
            "build/coverage/results",
        ]
    )
    if julia_active and not omit_julia_input:
        arguments.input.extend(
            [
                "julia=build/coverage/julia/coverage.info",
                coverage_julia_input.JULIA_BRIDGE_CLI_INPUT,
            ]
        )
    retained = tmp_path / "build/coverage/results" / _INPUT_SHA256
    monkeypatch.setattr(cli, "coverage_input", lambda *_args: (_INPUT_SHA256, {}, (), ()))
    monkeypatch.setattr(
        cli,
        "load_json_object",
        lambda path: (
            {"coverage_input_sha256": _INPUT_SHA256}
            if path.name == "census.json"
            else {
                "execution": _execution(),
                "denominator": {"julia": {"llvm_bridge": {}}},
                "toolchain": {"cpp": {}},
            }
        ),
    )
    monkeypatch.setattr(
        cli, "load_engine_ids", lambda _path, **_kwargs: ("julia",) if julia_active else ()
    )
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    requests: list[RetentionRequest] = []
    monkeypatch.setattr(
        cli, "verify_and_retain", lambda request: _retain_request(requests, retained, request)
    )
    # When: report verification runs
    if omit_julia_input:
        with pytest.raises(CoverageError, match="coverage input list differs"):
            cli._run_verify(arguments)
        exit_code = None
    else:
        exit_code = cli._run_verify(arguments)
    # Then: the matching report is accepted
    if omit_julia_input:
        assert not requests
        return
    assert exit_code == 0
    assert retained.relative_to(tmp_path).parts[0] == "build"
    assert requests[0].julia_input is not None
    assert requests[0].julia_input.engine_ids == (("julia",) if julia_active else ())
    assert requests[0].julia_input.raw_path == (
        tmp_path / "build/coverage/julia/coverage.info" if julia_active else None
    )
    assert requests[0].julia_input.bridge_raw_path == (
        tmp_path / coverage_julia_bridge.BRIDGE_RAW_PATH if julia_active else None
    )
    assert requests[0].commands is not None
    assert tuple(row["id"] for row in requests[0].commands) == (
        (*coverage_julia_input.JULIA_COMMAND_IDS, "coverage_verify")
        if julia_active
        else ("coverage_verify",)
    )


def test_should_hand_the_cpp_input_to_retention_when_verify_names_its_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an active cpp_hip component and a verify command line ending in the C++ export
    verify = {
        "argv": [
            "v",
            "--input",
            "python=build/coverage/python/coverage.json",
            "--output-root",
            "o",
        ],
        "expected_exit": 0,
        "id": "coverage_verify",
    }
    rows = [
        {
            "activation_quality_component_id": (
                "cpp_kokkos"
                if command_id in coverage_cpp_input.CPP_KOKKOS_COMMAND_IDS
                else "cpp_hip"
            ),
            "argv": ["cmake", command_id],
            "environment_id": "cpp_coverage_child",
            "expected_exit": 0,
            "id": command_id,
            "phase": "before_verify",
            **({"stdout_path": _RAW} if command_id == "cpp_llvm_cov_json" else {}),
        }
        for command_id in coverage_cpp_input.CPP_FAMILY_COMMAND_IDS
    ]
    decision = {
        "execution": {"admitted_language_commands": rows, "commands": [verify], "shell": False},
        "toolchain": {"cpp": {"cmake": {"version": "4.3.0"}}},
    }
    arguments = cli.build_parser().parse_args(
        [
            "coverage",
            "verify",
            "--repository-root",
            str(tmp_path),
            "--census",
            "c.json",
            "--checker-receipt",
            "k.json",
            "--mutation-receipt",
            "m.json",
            "--input",
            "python=build/coverage/python/coverage.json",
            "--input",
            coverage_cpp_input.CPP_CLI_INPUT,
            "--output-root",
            "build/coverage/results",
        ]
    )
    requests: list[coverage_evidence.RetentionRequest] = []

    def retain(request: coverage_evidence.RetentionRequest) -> Path:
        requests.append(request)
        return tmp_path

    monkeypatch.setattr(cli, "coverage_input", lambda *_args: (_INPUT_SHA256, {}, (), ()))
    monkeypatch.setattr(
        cli,
        "load_json_object",
        lambda path: (
            {"coverage_input_sha256": _INPUT_SHA256} if path.name == "c.json" else decision
        ),
    )
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path, **_kwargs: ("cpp_hip", "cpp_kokkos"))
    monkeypatch.setattr(
        coverage_rust_input, "load_component_ids", lambda *_args: ("cpp_hip", "cpp_kokkos")
    )
    monkeypatch.setattr(cli, "verify_and_retain", retain)
    # When: the exact form is verified, then the form without the C++ input
    cli._run_verify(arguments)
    cast(list[str], arguments.input).remove(coverage_cpp_input.CPP_CLI_INPUT)
    with pytest.raises(CoverageError, match="COV001_INVALID_INPUT: coverage input list differs"):
        cli._run_verify(arguments)
    # Then: only the exact form reached retention, with the C++ raw path and toolchain pins
    cpp_inputs = [cast(Any, request.cpp_input) for request in requests]
    assert [(item.raw_path, dict(item.toolchain)) for item in cpp_inputs] == [
        (tmp_path / _RAW, cast(Mapping[str, object], decision["toolchain"])["cpp"])
    ]
