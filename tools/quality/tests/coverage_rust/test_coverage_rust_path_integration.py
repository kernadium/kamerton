"""CLI-to-evidence integration tests for active Rust coverage input."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import rocm_environment
from kamerton_build.adapters import rust_native_inputs
from kamerton_quality import cli, gate_registry
from kamerton_quality.coverage_core import coverage_artifacts, coverage_source
from kamerton_quality.coverage_core.coverage_gate import CoverageError, canonical_json_bytes
from kamerton_quality.coverage_evidence import coverage_evidence
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_input
from kamerton_quality.coverage_rust import coverage_rust_environment as rust_environment
from kamerton_quality.registry_values import SourceBudgets

from tools.quality.tests.coverage_evidence.shared_rust_fixture import shared_rust_retention_fixture
from tools.quality.tests.coverage_rust.test_coverage_rust_environment import (
    _executable,
    _native_installation,
)

_INPUT_SHA256 = "a" * 64
pytestmark = pytest.mark.usefixtures("isolated_rust_source")
_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _relocated_tool_settings(tmp_path: Path) -> dict[str, str]:
    data = tmp_path / "relocated LLVM data"
    (data / "tracel/tracel-llvm-23.1.0-4").mkdir(parents=True)
    cache = tmp_path / "relocated bundle cache"
    cache.mkdir()
    rocm = tmp_path / "relocated ROCm"
    _executable(rocm / "bin/hipconfig")
    return {
        "KAMERTON_LLVM_DATA_HOME": str(data),
        "KAMERTON_LLVM_BUNDLE_CACHE": str(cache),
        "ROCM_PATH": str(rocm),
        "PATH": str(rocm / "bin"),
    }


def test_should_bind_the_same_roots_when_a_registered_build_is_reentered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, _, runner = _native_installation(tmp_path, monkeypatch)
    # Given: a relocated ROCm and LLVM installation selected for an ordinary gate.
    configured = {**runner, **_relocated_tool_settings(tmp_path)}
    component = gate_registry.QualityComponent(
        "rust_cubecl",
        "engine",
        Path("src/rust/cubecl"),
        {"build": (("cargo", "build"),)},
        SourceBudgets(1, 1, 1, 1),
    )
    expected = {
        "ROCM_PATH": configured["ROCM_PATH"],
        "XDG_DATA_HOME": configured["KAMERTON_LLVM_DATA_HOME"],
        "KAMERTON_LLVM_BUNDLE_CACHE": configured["KAMERTON_LLVM_BUNDLE_CACHE"],
    }
    # When: bind the registered build inputs.
    bound = rust_environment.registered_gate_inputs(
        root, (component,), configured, fixed_image=False
    )
    # Then: reentry uses the same roots; fixed-image mode refuses the relocation.
    assert bound == expected
    assert (
        rust_native_inputs.registered_native_inputs(
            root, {**configured, **bound}, selected_engines=frozenset({"rust_cubecl"})
        )
        == expected
    )
    with pytest.raises(rust_environment.RustEnvironmentError, match="cannot be authenticated"):
        rust_environment.registered_gate_inputs(root, (component,), configured)


def test_should_use_image_defaults_when_no_root_override_is_supplied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, _, runner = _native_installation(tmp_path, monkeypatch)
    # Given: a prepared image with no explicit data-home override.
    monkeypatch.setattr(rocm_environment, "DEFAULT_ROCM_ROOT", tmp_path / "rocm")
    runner["PATH"] = str(tmp_path / "rocm/bin")
    data = runner.pop("KAMERTON_LLVM_DATA_HOME")
    # When: ordinary mode resolves its native tool paths.
    result = rust_environment.registered_native_inputs(root, runner, fixed_image=False)
    # Then: each path identifies the expected installed tool or cache.
    assert result == {
        "ROCM_PATH": str(tmp_path / "rocm"),
        "XDG_DATA_HOME": data,
        "KAMERTON_LLVM_BUNDLE_CACHE": str(tmp_path / "llvm-image-cache"),
    }


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        ("KAMERTON_LLVM_DATA_HOME", "relative", "KAMERTON_LLVM_DATA_HOME is"),
        ("KAMERTON_LLVM_BUNDLE_CACHE", "", "KAMERTON_LLVM_BUNDLE_CACHE is"),
        ("XDG_DATA_HOME", "/different", "caller XDG_DATA_HOME differs"),
        ("kamerton_llvm_data_home", "/different", "exact setting name"),
        ("ROCM_PATH", "relative", "ROCM_PATH must be"),
        ("PATH", "", "PATH must select hipconfig"),
    ],
    ids=("relative-data", "empty-cache", "foreign-xdg", "case-mismatch", "relative-rocm", "no-hip"),
)
def test_should_refuse_the_build_when_a_native_tool_setting_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str, reason: str
) -> None:
    root, _, _, runner = _native_installation(tmp_path, monkeypatch)
    # Given: one invalid setting in an otherwise complete installation.
    configured = {**runner, **_relocated_tool_settings(tmp_path), name: value}
    # When: resolve the ordinary native inputs.
    # Then: the error identifies the invalid setting instead of falling back.
    with pytest.raises(rust_environment.RustEnvironmentError, match=reason):
        rust_environment.registered_native_inputs(root, configured, fixed_image=False)


def test_should_refuse_hipconfig_when_it_belongs_to_another_sdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, _, runner = _native_installation(tmp_path, monkeypatch)
    # Given: the selected SDK and the executable on PATH belong to different installations.
    configured = {
        **runner,
        **_relocated_tool_settings(tmp_path),
        "PATH": str(tmp_path / "rocm/bin"),
    }
    # When: resolve the executable used by the native build.
    # Then: an existing but foreign hipconfig cannot pass.
    with pytest.raises(rust_environment.RustEnvironmentError, match="hipconfig differs"):
        rust_environment.registered_native_inputs(root, configured, fixed_image=False)


def test_should_map_image_data_home_when_registered_native_cargo_rows_are_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the real registered native rows and an image without global XDG_DATA_HOME.
    root, _cargo_home, _rustup_home, runner = _native_installation(tmp_path, monkeypatch, True)
    components = gate_registry.load_quality_components(
        _REPOSITORY_ROOT / "spec/quality-gates.json", _REPOSITORY_ROOT
    )
    assert "XDG_DATA_HOME" not in runner
    rows = 0
    # When: each actual Cargo invocation independently selects its registered inputs.
    for component in components:
        if component.component_id not in {"rust_burn", "rust_cubecl"}:
            continue
        for commands in component.gates.values():
            for command in commands:
                if "cargo" in command:
                    selected = gate_registry.QualityComponent(
                        component.component_id,
                        component.kind,
                        component.path,
                        {"build": (command,)},
                        component.source_budgets,
                    )
                    inputs = rust_environment.registered_gate_inputs(root, (selected,), runner)
                    # Then: build, test, lint and documentation share the explicit image mapping.
                    assert inputs["XDG_DATA_HOME"] == runner["KAMERTON_LLVM_DATA_HOME"]
                    rows += 1
    assert rows > 0


@pytest.mark.parametrize(
    "mutation",
    ["absent", "relative", "crossed", "case"],
    ids=("absent", "relative", "crossed", "case"),
)
def test_should_refuse_image_data_home_when_its_binding_is_not_exact_and_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: an actual native registration with one invalid image data setting.
    root, cargo_home, rustup_home, runner = _native_installation(tmp_path, monkeypatch, True)
    data = runner.pop("KAMERTON_LLVM_DATA_HOME")
    mutations = {
        "absent": {},
        "relative": {"KAMERTON_LLVM_DATA_HOME": "llvm-image-data"},
        "crossed": {"KAMERTON_LLVM_DATA_HOME": str(tmp_path)},
        "case": {"kamerton_llvm_data_home": data},
    }
    runner.update(mutations[mutation])
    # When: ordinary and coverage commands select their native inputs.
    # Then: neither can fall back to HOME, XDG_DATA_HOME or a case-folded image setting.
    reason = "caller KAMERTON_LLVM_DATA_HOME root differs"
    with pytest.raises(rust_environment.RustEnvironmentError, match=reason):
        rust_environment.registered_native_inputs(root, runner)
    with pytest.raises(rust_environment.RustEnvironmentError, match=reason):
        rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)


@pytest.mark.parametrize(
    "name", ["cc", "c++", "ar", "as"], ids=["CC", "CXX", "archive", "assembler"]
)
@pytest.mark.parametrize("mutation", ["missing", "substituted"], ids=["missing", "substituted"])
def test_should_refuse_native_tool_when_the_selected_build_host_is_unavailable_or_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, mutation: str
) -> None:
    # Given: one absent native tool, or a selected native tool redirected after activation.
    root, cargo_home, rustup_home, runner = _native_installation(tmp_path, monkeypatch)
    if mutation == "missing":
        (tmp_path / "runner-bin" / name).unlink()
    else:
        host = rust_environment.activate_rust_environment(
            root, runner, cargo_home, rustup_home
        ).host
        entry = host.ld_entry.parent / name
        entry.unlink()
        entry.symlink_to(host.native_ld)
    # When: the existing activation or immediate process-preparation boundary authenticates it.
    # Then: no absent or substituted C++ compiler/archive/assembler is silently accepted.
    with pytest.raises(rust_environment.RustEnvironmentError):
        if mutation == "missing":
            rust_environment.activate_rust_environment(root, runner, cargo_home, rustup_home)
        else:
            rust_environment.require_cargo_process_argv(("cargo", "test"), host)


def _command() -> dict[str, object]:
    return {
        "argv": [
            "fixture",
            "coverage_verify",
            "--input",
            coverage_artifacts.PYTHON_CLI_INPUT,
            "--input",
            coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT,
            "--input",
            coverage_rust_input.RUST_CLI_INPUT,
            "--output-root",
            "evidence",
        ],
        "expected_exit": 0,
        "id": "coverage_verify",
    }


def _admitted_language_command() -> dict[str, object]:
    return {
        "activation_quality_component_id": coverage_rust_input.RUST_QUALITY_COMPONENT_ID,
        "argv": ["cargo", "llvm-cov"],
        "environment_id": "rust_coverage_child",
        "expected_exit": 0,
        "id": "rust_llvm_cov_json",
        "phase": "before_verify",
    }


def _execution() -> dict[str, object]:
    return {
        "admitted_language_commands": [_admitted_language_command()],
        "commands": [_command()],
        "shell": False,
    }


def _raw() -> dict[str, object]:
    return {
        "files": {},
        "meta": {"branch_coverage": True, "timestamp": "now", "version": "7.18.0"},
    }


def _report() -> dict[str, object]:
    return {
        "execution": {
            "self_verifying_command": {
                **_command(),
                "observation_boundary": "outer coverage execute runner",
            }
        }
    }


def test_should_verify_exact_rust_input_when_quality_component_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Rust quality activation without Rust engine registration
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
            coverage_artifacts.PYTHON_CLI_INPUT,
            "--input",
            coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT,
            "--input",
            coverage_rust_input.RUST_CLI_INPUT,
            "--output-root",
            "build/coverage/results",
        ]
    )
    retained = tmp_path / "build/coverage/results" / _INPUT_SHA256
    requests: list[coverage_evidence.RetentionRequest] = []
    monkeypatch.setattr(cli, "coverage_input", lambda *_args: (_INPUT_SHA256, {}, (), ()))
    monkeypatch.setattr(
        cli,
        "load_json_object",
        lambda path: (
            {"coverage_input_sha256": _INPUT_SHA256}
            if path.name == "census.json"
            else {"execution": _execution()}
        ),
    )
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path, **_kwargs: ())
    monkeypatch.setattr(
        coverage_rust_input,
        "load_component_ids",
        lambda *_args: (coverage_rust_input.RUST_QUALITY_COMPONENT_ID,),
    )

    def retain(request: coverage_evidence.RetentionRequest) -> Path:
        requests.append(request)
        return retained

    monkeypatch.setattr(cli, "verify_and_retain", retain)
    # When: the exact two-language form is verified
    assert cli._run_verify(arguments) == 0
    # Then: evidence receives the exact active Rust artifact without engine inference
    request = requests[0]
    assert request.engine_ids == ()
    assert request.rust_input is not None
    assert request.rust_input.raw_path == tmp_path / coverage_rust.RUST_RAW_PATH
    assert request.rust_input.component_ids == ("rust_educational",)
    assert request.commands is not None
    assert cast(list[str], request.commands[-1]["argv"])[-4:-2] == [
        "--input",
        coverage_rust_input.RUST_CLI_INPUT,
    ]
    cast(list[str], arguments.input).reverse()
    with pytest.raises(CoverageError, match="COV001_INVALID_INPUT"):
        cli._run_verify(arguments)


def test_should_project_and_retain_exact_rust_raw_when_component_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: active Rust quality evidence without an engine registration
    request, source, counts, rust_report = shared_rust_retention_fixture(
        tmp_path, _INPUT_SHA256, _command()
    )
    request = replace(
        request,
        canonical_suite_raw_path=tmp_path / coverage_artifacts.PYTHON_CANONICAL_SUITE_RAW_PATH,
    )
    rust_bytes = b'{"rust":"exact"}'
    contexts: list[coverage_artifacts.NormalizationContext] = []
    contributions: list[coverage_source.CoverageContribution] = []
    raw = _raw()
    monkeypatch.setattr(coverage_evidence, "load_integrity_receipt", lambda *_args, **_kw: {})
    monkeypatch.setattr(
        coverage_evidence,
        "load_json_object",
        lambda _path: {
            "execution": {"commands": []},
            "thresholds": {"protected_source_subfloors": []},
        },
    )
    monkeypatch.setattr(
        coverage_evidence, "load_raw_report", lambda _path: (canonical_json_bytes(raw), raw)
    )
    monkeypatch.setattr(coverage_evidence, "load_execution_observations", lambda *_args: ({}, ()))
    monkeypatch.setattr(coverage_evidence, "_load_rust", lambda _request: (rust_bytes, rust_report))

    def evaluate(*args: object) -> dict[str, object]:
        contributions.extend(cast(tuple[coverage_source.CoverageContribution, ...], args[4]))
        return {
            "status": "passed",
            "engines": [],
            "files": [
                {
                    "path": source.path,
                    "owner": source.owner,
                    "counts": coverage_source.counts_document(counts),
                }
            ],
        }

    def normalize(
        _request: object,
        _raw_document: object,
        _result: object,
        context: coverage_artifacts.NormalizationContext,
    ) -> dict[str, object]:
        contexts.append(context)
        return _report()

    monkeypatch.setattr(coverage_evidence, "evaluate_raw_report", evaluate)
    monkeypatch.setattr(coverage_evidence, "_normalized_document", normalize)
    # When: the ordinary evidence path verifies and stages the report
    retained = coverage_evidence.verify_and_retain(request)
    # Then: Rust contributes informational counts and exact retained raw bytes
    assert [item.language_id for item in contributions] == ["rust"]
    assert contributions[0].language_total == {
        "counts": coverage_source.counts_document(counts),
        "language_id": "rust",
    }
    assert (retained / coverage_rust.RUST_RETAINED_NAME).read_bytes() == rust_bytes
    assert {path.name for path in retained.iterdir()} == {
        *coverage_artifacts.BASE_EVIDENCE_NAMES,
        coverage_artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME,
        coverage_rust.RUST_RETAINED_NAME,
    }
    coverage_artifacts.validate_evidence_directory(
        retained,
        False,
        (
            coverage_artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME,
            coverage_rust.RUST_RETAINED_NAME,
        ),
    )
    assert cast(dict[str, object], contexts[0].raw_report_identities["rust"])["semantic_sha256"]


def test_should_replay_semantic_rust_report_when_manifest_paths_differ(
    tmp_path: Path,
) -> None:
    # Given: retained and current exports with clone-local manifest paths but one semantic identity
    retained_raw = b'{"manifest_path":"/clone-a/src/rust/Cargo.toml","data":[]}'
    current_raw = b'{"data":[],"manifest_path":"/clone-b/src/rust/Cargo.toml"}'
    retained_report = _report()
    retained_report["raw_reports"] = {
        "rust": {
            "raw_sha256": coverage_artifacts.sha256_bytes(retained_raw),
            "semantic_sha256": "c" * 64,
        }
    }
    current_report = _report()
    current_report["raw_reports"] = {
        "rust": {
            "raw_sha256": coverage_artifacts.sha256_bytes(current_raw),
            "semantic_sha256": "c" * 64,
        }
    }
    directory = tmp_path / _INPUT_SHA256
    assert coverage_artifacts.retain_new(
        directory,
        {
            "coverage-report.json": canonical_json_bytes(retained_report),
            "python-coverage.json": canonical_json_bytes(_raw()),
            coverage_rust.RUST_RETAINED_NAME: retained_raw,
        },
    )
    # When: the existing generation is replayed from the second clone
    replayed = coverage_evidence._verify_existing(
        directory,
        _raw(),
        canonical_json_bytes(current_report),
        (None, current_raw),
    )
    # Then: checksums protect retained bytes while portable semantic equality admits the replay
    assert replayed == directory
    assert (replayed / coverage_rust.RUST_RETAINED_NAME).read_bytes() == retained_raw


def test_should_reject_rust_replay_when_governed_semantics_change(tmp_path: Path) -> None:
    # Given: retained Rust bytes and a replay bound to a different line-and-branch projection.
    retained_raw = b'{"manifest_path":"/clone-a/src/rust/Cargo.toml","data":[]}'
    current_raw = b'{"data":[],"manifest_path":"/clone-b/src/rust/Cargo.toml"}'
    retained_report = _report()
    retained_report["raw_reports"] = {
        "rust": {
            "raw_sha256": coverage_artifacts.sha256_bytes(retained_raw),
            "semantic_sha256": "c" * 64,
        }
    }
    current_report = _report()
    current_report["raw_reports"] = {
        "rust": {
            "raw_sha256": coverage_artifacts.sha256_bytes(current_raw),
            "semantic_sha256": "d" * 64,
        }
    }
    directory = tmp_path / _INPUT_SHA256
    assert coverage_artifacts.retain_new(
        directory,
        {
            "coverage-report.json": canonical_json_bytes(retained_report),
            "python-coverage.json": canonical_json_bytes(_raw()),
            coverage_rust.RUST_RETAINED_NAME: retained_raw,
        },
    )

    # When: replay compares the complete normalized semantic projection.
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: a governed Rust semantic change fails despite valid retained bytes.
        coverage_evidence._verify_existing(
            directory,
            _raw(),
            canonical_json_bytes(current_report),
            (None, current_raw),
        )


def test_should_reject_rust_replay_when_retained_raw_is_tampered(tmp_path: Path) -> None:
    # Given: a retained Rust raw changed after its SHA256SUMS entry was created.
    retained_raw = b'{"data":[],"manifest_path":"/clone-a/src/rust/Cargo.toml"}'
    report = _report()
    report["raw_reports"] = {
        "rust": {
            "raw_sha256": coverage_artifacts.sha256_bytes(retained_raw),
            "semantic_sha256": "c" * 64,
        }
    }
    directory = tmp_path / _INPUT_SHA256
    assert coverage_artifacts.retain_new(
        directory,
        {
            "coverage-report.json": canonical_json_bytes(report),
            "python-coverage.json": canonical_json_bytes(_raw()),
            coverage_rust.RUST_RETAINED_NAME: retained_raw,
        },
    )
    (directory / coverage_rust.RUST_RETAINED_NAME).write_bytes(retained_raw + b" ")

    # When: replay authenticates the retained evidence set.
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: checksum failure wins over semantic equivalence.
        coverage_evidence._verify_existing(
            directory,
            _raw(),
            canonical_json_bytes(report),
            (None, retained_raw),
        )
