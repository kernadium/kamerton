"""The C++ path through the gate, executor, publication, retention and the verify command."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality import execution_resources
from kamerton_quality.coverage_core import coverage_artifacts, coverage_gate
from kamerton_quality.coverage_core.coverage_floor_report import stating
from kamerton_quality.coverage_core.coverage_gate import (
    CensusFile,
    CoverageError,
    PythonRawReports,
    canonical_json_bytes,
    evaluate_raw_report,
    sha256_bytes,
)
from kamerton_quality.coverage_core.coverage_source import CoverageCounts
from kamerton_quality.coverage_cpp import (
    coverage_cpp,
    coverage_cpp_environment,
    coverage_cpp_input,
    coverage_cpp_mutations,
)
from kamerton_quality.coverage_evidence import coverage_evidence
from kamerton_quality.coverage_execution import coverage_execution, coverage_execution_commands
from kamerton_quality.coverage_rust import coverage_rust_input
from kamerton_quality.gate_registry import load_json_object

from tools.quality.tests.coverage_core.coverage_core_test_support import (
    decision,
    stage_aborted_raw_round,
)
from tools.quality.tests.coverage_evidence.test_coverage_evidence import _install_component_minimum
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_INPUT_SHA256 = "a" * 64
_RAW = coverage_cpp.CPP_RAW_PATH
_ORPHANS = Path("build/coverage/cpp/failed/orphans")
_ENGINE_FILE = CensusFile("src/cpp/hip/source/engine.cpp", 1, "0" * 64, "engine:cpp_hip")
_VERSIONS = {"clang": "AMD clang 23.0.0git abc", "llvm_cov": "AMD LLVM 23.0.0git"}


def _write(root: Path, relative: str, content: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _python_report(path: str) -> dict[str, object]:
    summary = {
        "covered_branches": 0,
        "covered_lines": 10,
        "excluded_lines": 0,
        "num_branches": 0,
        "num_statements": 10,
    }
    return {
        "files": {path: {"excluded_lines": [], "summary": summary}},
        "meta": {"branch_coverage": True, "version": "7.18.0"},
    }


def _cpp_report(covered: int, total: int) -> coverage_cpp.CppCoverageReport:
    counts = CoverageCounts(covered - 1, total - 1, 1, 1)
    return coverage_cpp.CppCoverageReport(
        (coverage_cpp.CppFileCoverage(_ENGINE_FILE, counts),),
        counts,
        ((_ENGINE_FILE.path, counts),),
    )


def test_should_state_the_cpp_hip_floor_line_when_the_engine_is_registered(
    tmp_path: Path,
) -> None:
    # Given: a registered cpp_hip engine at the measured 26,177 of 29,040 units
    _write(tmp_path, "python_fixture.py", b"value = 1\n")
    python = _python_report("python_fixture.py")
    census = (CensusFile("python_fixture.py", 10, "0" * 64, "shared"),)
    contributions = coverage_cpp_input.coverage_contributions(
        _cpp_report(26177, 29040), ("cpp_hip",)
    )
    lines: list[str] = []
    # When: the gate states its figures and judges the round
    with stating(lines.append):
        result = evaluate_raw_report(
            tmp_path, PythonRawReports(python, python), census, ("cpp_hip",), contributions
        )
    # Then: the engine line carries the C++ figure against the 8,000 floor, and it passes
    assert (
        "coverage floor engine cpp_hip: covered_units=26177 total_units=29040 "
        "basis_points=9014 minimum=8000 passed"
    ) in lines
    assert result["engine_floor_status"] == "passed"


def _cpp_runner_path() -> str:
    staged = Path(__file__).resolve().parents[4] / coverage_cpp_environment.CPP_TOOL_DIRECTORY
    if staged.is_dir() and all(
        (staged / name).exists() for name in coverage_cpp_environment.CPP_PATH_TOOLS
    ):
        return str(staged)
    return os.pathsep.join(
        dict.fromkeys(
            str(fixture_executable(name).parent) for name in coverage_cpp_environment.CPP_PATH_TOOLS
        )
    )


def _cpp_state(root: Path, runner: Mapping[str, str] | None = None) -> coverage_execution._RunState:
    return coverage_execution._RunState(
        root,
        coverage_execution.default_coverage_paths(root),
        {},
        True,
        bound=(_INPUT_SHA256, {}),
        journal_started=True,
        prebuild_sha256=_INPUT_SHA256,
        cpp_active=True,
        cpp_environment=coverage_cpp_environment.activate_cpp_environment(
            root,
            runner if runner is not None else {"PATH": _cpp_runner_path()},
        ),
    )


def test_should_pass_separate_package_roots_when_configuring_kokkos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the real registration and independent explicit package and ROCm locations.
    core = tmp_path / "core sdk"
    kernels = tmp_path / "kernels sdk"
    core.mkdir()
    kernels.mkdir()
    rocm = tmp_path / "rocm sdk"
    rocm.symlink_to(coverage_cpp_environment.CPP_ROCM_LINK.resolve())
    state = _cpp_state(
        tmp_path,
        {
            "PATH": _cpp_runner_path(),
            "Kokkos_ROOT": str(core),
            "KokkosKernels_ROOT": str(kernels),
            "ROCM_PATH": str(rocm),
        },
    )
    decision_path = Path(__file__).resolve().parents[4] / "spec/decisions/COV-001.json"
    execution = cast(Mapping[str, object], load_json_object(decision_path)["execution"])
    rows = coverage_cpp_input.admitted_commands(execution, diagnostics_active=True)
    launched: list[tuple[tuple[str, ...], Mapping[str, str]]] = []

    def capture(
        argv: tuple[str, ...], *, cwd: Path, env: Mapping[str, str], log_stem: Path | None
    ) -> int:
        assert cwd == tmp_path and log_stem is None
        launched.append((argv, env))
        return 0

    monkeypatch.setattr(execution_resources, "run_forwarded", capture)
    # When: the real launch path prepares HIP and Kokkos configure.
    for row in (rows[0], rows[3]):
        argv = tuple(cast(list[str], row["argv"]))
        assert coverage_execution_commands._launch_cpp_command(state, row, argv) == (argv, 0)
    # Then: HIP and the closed environment are unchanged; only Kokkos gets the explicit roots.
    (hip, hip_env), (kokkos, kokkos_env) = launched
    assert hip[1:] == tuple(cast(list[str], rows[0]["argv"]))[1:]
    assert kokkos[1:] == (
        *(
            arg
            for arg in cast(list[str], rows[3]["argv"])[1:]
            if not arg.startswith("-DKokkos_DIR=")
        ),
        f"-DKokkos_ROOT={core}",
        f"-DKokkosKernels_ROOT={kernels}",
    )
    assert hip_env == kokkos_env
    assert kokkos_env["ROCM_PATH"] == str(rocm.resolve())
    assert not {"Kokkos_ROOT", "KokkosKernels_ROOT"} & kokkos_env.keys()


def test_should_create_the_raw_from_stdout_when_the_export_command_launches(
    tmp_path: Path,
) -> None:
    # Given: the closed C++ child and an export command whose stdout is the raw report
    state = _cpp_state(tmp_path)
    command = {
        "argv": ["cmake", "-E", "echo", "{}"],
        "expected_exit": 0,
        "id": "cpp_llvm_cov_json",
        "stdout_path": _RAW,
    }
    # When: the executor checks freshness and launches the command
    coverage_execution._before_cpp_command(tmp_path, "cpp_llvm_cov_json")
    _argv, observed_exit = coverage_execution._launch_command(state, command)
    # Then: the raw report is the command's stdout, created once at its canonical path
    assert (observed_exit, (tmp_path / _RAW).read_bytes()) == (0, b"{}\n")


@pytest.mark.parametrize(
    "command_id",
    (
        pytest.param("cpp_kokkos_coverage_configure", id="kokkos-configure"),
        pytest.param("cpp_kokkos_coverage_build", id="kokkos-build"),
        pytest.param("cpp_kokkos_coverage_test", id="kokkos-test"),
    ),
)
def test_should_use_the_existing_closed_child_when_the_kokkos_collection_launches(
    tmp_path: Path,
    command_id: str,
) -> None:
    # Given: the current native closed child and an admitted prospective command ID
    state = _cpp_state(tmp_path)
    command = {
        "argv": ["cmake", "-E", "true"],
        "environment_id": coverage_cpp_environment.CPP_ENVIRONMENT_ID,
        "expected_exit": 0,
        "id": command_id,
    }
    # When: the existing executor launches a harmless actual tool, not a build or GPU job
    _argv, observed_exit = coverage_execution._launch_command(state, command)
    # Then: the additional command remains inside the attested native environment
    assert observed_exit == 0


def test_should_preserve_hip_profiles_when_the_second_engine_configures(tmp_path: Path) -> None:
    # Given: this round's first-engine profile, already collected after the initial clear
    profiles = tmp_path / coverage_cpp_input.CPP_PROFILE_DIRECTORY
    profiles.mkdir(parents=True)
    profile = profiles / "hip.profraw"
    profile.write_bytes(b"first-engine-profile")
    # When: the Kokkos configure hook runs within the same language collection
    coverage_execution._before_cpp_command(tmp_path, "cpp_kokkos_coverage_configure")
    # Then: only the first configure owns stale clearing; both engine profiles survive to merge
    assert profile.read_bytes() == b"first-engine-profile"


def test_should_refuse_a_prior_export_when_the_export_command_is_about_to_run(
    tmp_path: Path,
) -> None:
    # Given: residue at the C++ raw path from an earlier round
    residue = _write(tmp_path, _RAW, b"earlier round")
    # When: the executor prepares the export command
    with pytest.raises(coverage_cpp.CppStaleRawError) as refusal:
        coverage_execution._before_cpp_command(tmp_path, "cpp_llvm_cov_json")
    # Then: the stale raw is refused and kept for manual recovery
    assert (refusal.value.rule_id, residue.read_bytes()) == (
        "COV001_CPP_STALE_RAW",
        b"earlier round",
    )


def test_should_move_a_created_export_to_its_orphan_path_when_the_round_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an official round whose export command writes its raw and then aborts
    state = _cpp_state(tmp_path)
    verify = {"argv": ["verify"], "expected_exit": 0, "id": "coverage_verify"}
    commands = ({"argv": ["export"], "expected_exit": 0, "id": "cpp_llvm_cov_json"}, verify)
    stage_aborted_raw_round(monkeypatch, state, commands, _RAW, attempt_digest="d" * 64)
    # When: the round terminates through the controlled-abort path
    with pytest.raises(KeyboardInterrupt):
        coverage_execution.run_execute(tmp_path)
    # Then: the export moved losslessly to its orphan path and the canonical name is free
    orphan = tmp_path / _ORPHANS / ("d" * 64) / "attempt-00000000" / Path(_RAW).name
    assert orphan.read_bytes() == b"created by the aborted round"
    assert not (tmp_path / _RAW).exists()


def _verify_command() -> dict[str, object]:
    argv = ["verify", "--input", coverage_cpp_input.CPP_CLI_INPUT, "--output-root", "out"]
    return {"argv": argv, "expected_exit": 0, "id": "coverage_verify"}


def _stage(root: Path, cpp_bytes: bytes) -> None:
    command = _verify_command()
    report = {
        "coverage_input_sha256": _INPUT_SHA256,
        "execution": {
            "self_verifying_command": {
                "argv": command["argv"],
                "expected_exit": 0,
                "id": "coverage_verify",
                "observation_boundary": "outer coverage execute runner",
            }
        },
    }
    directory = root / "build/coverage/evidence-pending" / _INPUT_SHA256
    payloads = {
        "coverage-report.json": canonical_json_bytes(report),
        "python-coverage.json": b"{}",
        coverage_cpp.CPP_RETAINED_NAME: cpp_bytes,
    }
    for name, content in payloads.items():
        _write(directory, name, content)
    coverage_artifacts.write_sums(directory, tuple(directory / name for name in payloads))


@pytest.mark.parametrize(
    ("raw", "consumed"),
    (
        pytest.param(b'{"cpp":"exact"}', True, id="identical-copy"),
        pytest.param(b'{"cpp":"different"}', False, id="differing-copy"),
    ),
)
def test_should_consume_the_cpp_raw_only_when_its_published_copy_is_identical(
    tmp_path: Path, raw: bytes, consumed: bool
) -> None:
    # Given: staged evidence retaining the C++ export and the working raw beside it
    _stage(tmp_path, b'{"cpp":"exact"}')
    working = _write(tmp_path, _RAW, raw)
    # When: the outer verify exit is observed and the evidence is published
    try:
        coverage_execution.finalize_outer_observation(tmp_path, _INPUT_SHA256, _verify_command(), 0)
        refused = False
    except CoverageError:
        refused = True
    # Then: an identical raw is consumed; a differing one is refused and kept for diagnosis
    assert (working.exists(), refused) == (not consumed, not consumed)


def _decision() -> dict[str, object]:
    return {
        "denominator": {"generated_source_exclusions": [], "vendor_source_exclusions": []},
        "execution": {"environment": {}, "shell": False, "working_directory": "root"},
        "thresholds": decision()["thresholds"],
        "toolchain": {"cpp": {}},
    }


def test_should_retain_and_identify_the_cpp_export_when_it_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an active C++ verification input whose export normalizes and whose tools are pinned
    python = _python_report("python_fixture.py")
    cpp_bytes = b'{"cpp":"export"}'
    _write(tmp_path, coverage_artifacts.PYTHON_RAW_PATH, canonical_json_bytes(python))
    _write(tmp_path, _RAW, cpp_bytes)
    for name in ("check.json", "mutation.json"):
        _write(tmp_path, name, b"{}")
    report = _cpp_report(26177, 29040)
    cpp_input = coverage_cpp_input.CppVerificationInput(
        tmp_path, tmp_path / _RAW, tmp_path / "o.json", ("cpp_hip",), ("cpp_hip",), {}, {}
    )
    request = coverage_evidence.RetentionRequest(
        tmp_path,
        tmp_path / coverage_artifacts.PYTHON_RAW_PATH,
        tmp_path / "build/coverage/results",
        _INPUT_SHA256,
        {},
        (),
        ("cpp_hip",),
        tmp_path / "check.json",
        tmp_path / "mutation.json",
        tmp_path / "execution.json",
        commands=(_verify_command(),),
        cpp_input=cpp_input,
    )
    receipt = {"raw_coverage": {}, "status": "passed"}
    _install_component_minimum(tmp_path)
    monkeypatch.setattr(coverage_cpp_input, "load_raw_report", lambda _input: (cpp_bytes, report))
    monkeypatch.setattr(coverage_cpp_input, "observed_tool_versions", lambda _input: _VERSIONS)
    monkeypatch.setattr(coverage_evidence, "load_integrity_receipt", lambda *_a, **_k: receipt)
    monkeypatch.setattr(coverage_evidence, "load_json_object", lambda _path: _decision())
    monkeypatch.setattr(coverage_evidence, "load_execution_observations", lambda *_a: (receipt, ()))
    monkeypatch.setattr(
        coverage_evidence,
        "evaluate_raw_report",
        lambda *_args: {
            "engine_floor_status": "passed",
            "engines": [{"engine_id": "cpp_hip"}],
            "files": [
                {
                    "path": _ENGINE_FILE.path,
                    "owner": _ENGINE_FILE.owner,
                    "counts": {
                        "covered_statements": 26176,
                        "total_statements": 29039,
                        "covered_branches": 1,
                        "total_branches": 1,
                    },
                }
            ],
            "status": "passed",
        },
    )
    # When: the evidence is verified and retained
    staged = coverage_evidence.verify_and_retain(request)
    # Then: the export is retained exactly, checksummed, and identity-bound with its tool versions
    normalized = json.loads((staged / "coverage-report.json").read_bytes())
    identity = normalized["raw_reports"]["cpp"]
    assert (staged / coverage_cpp.CPP_RETAINED_NAME).read_bytes() == cpp_bytes
    assert f"{sha256_bytes(cpp_bytes)}  {coverage_cpp.CPP_RETAINED_NAME}\n" in (
        staged / "SHA256SUMS"
    ).read_text(encoding="ascii")
    assert (identity["raw_sha256"], identity["tool_versions"]) == (
        sha256_bytes(cpp_bytes),
        _VERSIONS,
    )
    assert normalized["tool_versions"]["observed"]["cpp_llvm_cov"] == "AMD LLVM 23.0.0git"


def _retained_export(root: Path, counts: CoverageCounts) -> bytes:
    document = coverage_cpp_mutations.export_document(root, ((_ENGINE_FILE.path, counts),))
    return canonical_json_bytes(document)


def test_should_refuse_replay_when_the_retained_export_semantics_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a retained C++ export whose counts differ from the replayed collection
    census = coverage_cpp.CppCoverageCensus((_ENGINE_FILE,), (), (_ENGINE_FILE,), ())
    retained = _retained_export(tmp_path, CoverageCounts(1, 2, 1, 2))
    _write(tmp_path / "generation", coverage_cpp.CPP_RETAINED_NAME, retained)
    monkeypatch.setattr(coverage_cpp_input, "build_census", lambda *_args: census)
    cpp_input = coverage_cpp_input.CppVerificationInput(
        tmp_path, tmp_path / _RAW, tmp_path / "o.json", ("cpp_hip",), ("cpp_hip",), {}
    )
    # When: replay authenticates the retained export against the current report
    with pytest.raises(CoverageError, match="retained C\\+\\+ semantics differ"):
        # Then: a semantic difference is refused as tampering
        coverage_evidence._replayed_cpp_matches(
            tmp_path / "generation", cpp_input, _cpp_report(3, 4)
        )


def test_should_bind_the_cpp_census_into_the_input_when_cpp_hip_is_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the repository's approved inputs with the C++ component active and Rust inactive
    root = Path(__file__).resolve().parents[4]
    census = coverage_cpp.CppCoverageCensus((), (), (), ())
    bound = {"cpp_coverage_adapter_version": 1, "cpp_coverage_source_census": {"files": []}}
    monkeypatch.setattr(coverage_gate, "load_engine_ids", lambda _path, **_kwargs: ())
    monkeypatch.setattr(coverage_gate, "build_census", lambda *_args: ((), ()))
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ("cpp_hip",))
    monkeypatch.setattr(coverage_cpp_input, "build_census", lambda *_args: census)
    monkeypatch.setattr(coverage_cpp_input, "input_fields", lambda *_args: bound)
    monkeypatch.setattr(
        coverage_gate,
        "_execution_context_fields",
        lambda *_args: {"test_execution_context_sha256": "0" * 64},
    )
    # When: the coverage input is computed
    _sha256, digests, _production, _tests = coverage_gate.coverage_input(
        root, coverage_execution.default_coverage_paths(root)
    )
    # Then: the C++ census and manifest bindings enter the digest-bound input
    assert {key: digests[key] for key in bound} == bound
