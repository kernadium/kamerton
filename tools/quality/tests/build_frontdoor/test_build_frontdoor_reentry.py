"""Real native-input binding under the captured quality-host environment, HOST only."""

from __future__ import annotations

import io
import json
import os
import shlex
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import cli, execution
from kamerton_build.registry import Registry
from kamerton_quality import cli as quality_cli
from kamerton_quality.coverage_cpp import coverage_cpp_environment as cpp_environment
from kamerton_quality.coverage_rust import coverage_rust_environment as rust_environment
from kamerton_quality.gate_registry import load_quality_components

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.coverage_rust.test_coverage_rust_environment import _native_installation
from tools.quality.tests.shared_tools.shared_tools_support import quality_environment

_USAGE = 2


@pytest.mark.parametrize(
    "mode",
    (
        pytest.param(("--changed", "--development-output"), id="development"),
        pytest.param(("--cha", "--development-output"), id="abbreviated-development"),
        pytest.param(("--full", "--release-output"), id="release"),
        pytest.param(("--ful", "--release-output"), id="abbreviated-release"),
    ),
)
@pytest.mark.parametrize(
    "override",
    (None, "CARGO_NET_OFFLINE", "RUSTUP_AUTO_INSTALL", "RUSTFLAGS", "CC", "LLVM_SYS_201_PREFIX"),
    ids=("true-caller", "cargo-offline", "rustup-install", "rust-flags", "compiler", "llvm-prefix"),
)
def test_should_preserve_caller_admission_when_both_integrated_verification_hops_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    override: str | None,
    mode: tuple[str, str],
) -> None:
    # Given: real public parsing/reentry and the real Rust override guard, no native execution.
    repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    caller = {
        "PATH": os.defpath,
        "PRIVATE_TEST_TOKEN": "not-logged-test-token",
        "KAMERTON_ANSWERS_ROOT": str(tmp_path / "external-answers"),
    }
    if override is not None:
        caller[override] = "injected"
    monkeypatch.setattr(os, "environ", caller)
    monkeypatch.setattr(execution, "selected_quality_host", lambda _root: False)
    monkeypatch.setattr(execution, "_quality_ready", lambda _root: None)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: {})
    environments: list[dict[str, str]] = []

    def child(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        environment = cast(dict[str, str], options["env"])
        environments.append(dict(environment))
        if command[1].endswith("kamerton_build/entry.py"):
            captured = io.StringIO()
            with monkeypatch.context() as patch, redirect_stdout(captured):
                patch.setattr(os, "environ", environment)
                patch.setattr(execution, "selected_quality_host", lambda _root: True)
                code = cli.main(command[2:])
            return subprocess.CompletedProcess(command, code, captured.getvalue())
        assert command[1:4] == ["-m", "kamerton_quality", "verify-languages"]
        try:
            rust_environment.reject_caller_overrides(environment)
        except rust_environment.RustSemanticOverrideError as error:
            print(str(error), file=sys.stderr)
            return subprocess.CompletedProcess(command, 1, "")
        print("verification child diagnostic", file=sys.stderr)
        return subprocess.CompletedProcess(command, 0, "")

    monkeypatch.setattr(subprocess, "run", child)
    # When: actual outer reentry invokes actual inner command construction/environment ownership.
    mode_flag, output_flag = mode
    code = cli.main(
        [
            "check",
            mode_flag,
            "--comparison-ref",
            "a" * 40,
            output_flag,
            "build/verification",
            "--repository-root",
            str(tmp_path),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    # Then: no owned Cargo/Rust injection; genuine caller overrides survive BOTH hops and fail.
    outer, inner = environments
    assert outer == inner
    assert inner["KAMERTON_ANSWERS_ROOT"] == str(tmp_path / "external-answers")
    assert code == int(override is not None)
    assert envelope["status"] == ("failed" if override else "success")
    assert "not-logged-test-token" not in captured.err
    if override is None:
        assert "CARGO_NET_OFFLINE" not in inner
        assert "RUSTUP_AUTO_INSTALL" not in inner
        assert "verification child diagnostic" in captured.err
    else:
        assert inner[override] == "injected"
        assert "caller environment contains rejected name " + override in captured.err


@pytest.mark.parametrize(
    "scenario",
    (
        pytest.param(("changed", False, 0), id="development"),
        pytest.param(("changed", True, 0), id="authenticated-development-state"),
        pytest.param(("full", False, 0), id="release"),
        pytest.param(("changed", False, 1), id="development-failure"),
        pytest.param(("full", False, 2), id="release-usage-failure"),
        pytest.param(("full", False, 17), id="unexpected-child-failure"),
    ),
)
def test_should_forward_current_verification_mode_when_integrated_checks_are_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: tuple[str, bool, int],
) -> None:
    # Given: real registry/parser routing with a captured execution seam, not a release run.
    mode, with_state, observed = scenario
    repository(tmp_path)
    monkeypatch.setattr(execution, "selected_quality_host", lambda _root: True)
    monkeypatch.setattr(execution, "_quality_ready", lambda _root: None)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: {})
    commands: list[list[str]] = []

    def child(root: Path, command: list[str], *, supervised: bool = False) -> int:
        assert root == tmp_path and supervised is False
        commands.append(command)
        return observed

    monkeypatch.setattr(execution, "run_verification", child)
    output_flag = "--release-output" if mode == "full" else "--development-output"
    arguments = [
        "check",
        "--" + mode,
        output_flag,
        "build/verification",
        "--comparison-ref",
        "a" * 40,
        "--repository-root",
        str(tmp_path),
        "--json",
    ]
    if with_state:
        arguments.extend(("--development-state", "build/passes.json"))
    # When: the public alias forwards to the actual current verification parser.
    code = cli.main(arguments)
    envelope = json.loads(capsys.readouterr().out)
    assert len(commands) == 1
    assert commands[0][:4] == [sys.executable, "-m", "kamerton_quality", "verify-languages"]
    forwarded = quality_cli.build_parser().parse_args(commands[0][3:])
    # Then: exactly one existing mode owns selection/reuse; failures remain JSON failures.
    assert forwarded.release is (mode == "full")
    assert forwarded.comparison_ref == "a" * 40
    assert forwarded.repository_root == tmp_path
    assert forwarded.development_state == (Path("build/passes.json") if with_state else None)
    assert getattr(forwarded, output_flag[2:].replace("-", "_")) == Path("build/verification")
    assert code == (observed if observed in range(7) else 1)
    assert envelope["status"] == ("failed" if observed else "success")
    assert envelope["data"]["check_kind"] == ("release" if mode == "full" else "development")
    assert envelope["data"]["release_evidence"] is (mode == "full" and not observed)
    assert envelope["data"]["report"] == "build/verification/report.json"


def _quality_host_locator(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The native fixture's interpreter, moved behind the shared-tools locator setup leaves."""
    interpreter = (root / ".venv/bin/python").resolve(strict=True)
    shutil.rmtree(root / ".venv")
    quality_environment(monkeypatch, root, interpreter)


def _registered_repository(path: Path) -> Registry:
    registry = repository(path)
    census = json.loads((path / "spec/engines.json").read_text())
    references = {
        reference for row in census["engines"] for reference in row["documentation"].values()
    }
    for relative in sorted(references):
        destination = path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    return registry


@pytest.mark.parametrize(
    "selection",
    (
        pytest.param("rust_cubecl", id="cubecl"),
        pytest.param("rust_burn", id="burn"),
        pytest.param("rust", id="rust-family"),
        pytest.param("all", id="unscoped"),
    ),
)
def test_should_bind_real_native_inputs_when_quality_host_reentry_preserves_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    selection: str,
) -> None:
    # Given: real registered components and canonical HOST filesystem fixtures, not SDK tools.
    root, _cargo, _rustup, caller = _native_installation(tmp_path, monkeypatch, True)
    registry = _registered_repository(root)
    _quality_host_locator(root, monkeypatch)
    caller.update(
        ROCM_PATH=str(cpp_environment.CPP_ROCM_LINK),
        XDG_DATA_HOME=str(rust_environment._LLVM_IMAGE_DATA_ROOT),
        KAMERTON_LLVM_BUNDLE_CACHE=str(rust_environment._LLVM_IMAGE_CACHE_ROOT),
        KAMERTON_CANONICAL_PYTHON=str(root / ".venv/bin/python"),
    )
    selected = (
        registry.select("rust", None)
        if selection == "rust"
        else registry.select(None, None if selection == "all" else selection)
    )
    identifiers = {row["component_id"] for row in selected}
    components = tuple(
        component
        for component in load_quality_components(root / "spec/quality-gates.json", root)
        if selection == "all" or component.component_id in identifiers
    )
    child_environments: list[dict[str, str]] = []

    def child(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        environment = cast(dict[str, str], options["env"])
        child_environments.append(environment)
        inputs = rust_environment.registered_gate_inputs(root, components, environment)
        return subprocess.CompletedProcess(
            argv, 0, json.dumps({"data": dict(inputs), "errors": []})
        )

    monkeypatch.setattr(os, "environ", caller)
    monkeypatch.setattr(subprocess, "run", child)
    arguments = ["check"]
    if selection == "rust":
        arguments.extend(("--family", "rust"))
    elif selection != "all":
        arguments.extend(("--engine", selection))
    # When: actual reentry constructs/prints its child env and the REAL helper consumes it.
    data = execution.dispatch_quality_host(registry, arguments)
    printed = shlex.split(capsys.readouterr().err.removeprefix("$ ").strip())
    # Then: required discovery survives and actual selected bindings reach the native input map.
    assert data["XDG_DATA_HOME"] == caller["KAMERTON_LLVM_DATA_HOME"]
    assert data["KAMERTON_LLVM_BUNDLE_CACHE"] == caller["KAMERTON_LLVM_BUNDLE_CACHE"]
    assert data["ROCM_PATH"] == caller["ROCM_PATH"]
    assert child_environments == [execution.environment(root=root)]
    assert f"KAMERTON_LLVM_DATA_HOME={caller['KAMERTON_LLVM_DATA_HOME']}" in printed
    if selection != "rust_cubecl":
        assert data["KAMERTON_CANONICAL_PYTHON"] == str(root / ".venv/bin/python")
    else:
        assert "KAMERTON_CANONICAL_PYTHON" not in data


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("stripped-data", id="actual-allowlist-defect"),
        pytest.param("wrong-rocm", id="untrusted-rocm"),
        pytest.param("wrong-xdg", id="untrusted-xdg"),
    ),
)
def test_should_refuse_real_native_binding_when_reentry_drops_or_changes_its_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    # Given: the native fixture and one defect applied before the actual reentry boundary.
    root, _cargo, _rustup, caller = _native_installation(tmp_path, monkeypatch)
    registry = _registered_repository(root)
    _quality_host_locator(root, monkeypatch)
    components = tuple(
        component
        for component in load_quality_components(root / "spec/quality-gates.json", root)
        if component.component_id == "rust_cubecl"
    )
    if defect == "stripped-data":
        monkeypatch.setattr(
            execution,
            "CALLER_VARIABLES",
            execution.CALLER_VARIABLES - {"KAMERTON_LLVM_DATA_HOME"},
        )
    elif defect == "wrong-rocm":
        caller["ROCM_PATH"] = str(tmp_path / "foreign-rocm")
    else:
        caller["XDG_DATA_HOME"] = str(tmp_path / "foreign-data")

    def child(_argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        rust_environment.registered_gate_inputs(
            root, components, cast(dict[str, str], options["env"])
        )
        pytest.fail("a defective discovery input reached the native launch")

    monkeypatch.setattr(os, "environ", caller)
    monkeypatch.setattr(subprocess, "run", child)
    # When: the REAL helper receives precisely the environment built by reentry.
    with pytest.raises(rust_environment.RustEnvironmentError) as caught:
        execution.dispatch_quality_host(registry, ["build", "--engine", "rust_cubecl"])
    # Then: required discovery stripping and caller substitutions cannot become success.
    expected = {
        "stripped-data": "caller KAMERTON_LLVM_DATA_HOME root differs",
        "wrong-rocm": "ROCm root cannot be authenticated",
        "wrong-xdg": "caller XDG_DATA_HOME differs",
    }
    assert expected[defect] in str(caught.value)


@pytest.mark.parametrize(
    "engine",
    (
        pytest.param("rust_educational", id="educational"),
        pytest.param("rust_optimized", id="optimized"),
    ),
)
def test_should_not_require_llvm_or_rocm_roots_when_only_a_cpu_rust_engine_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str
) -> None:
    # Given: the FULL registry census but absent LLVM/ROCm roots and no native discovery values.
    registry = _registered_repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    absent = tmp_path / "absent-native-root"
    monkeypatch.setattr(rust_environment, "_LLVM_IMAGE_DATA_ROOT", absent)
    monkeypatch.setattr(rust_environment, "_LLVM_IMAGE_CACHE_ROOT", absent)
    monkeypatch.setattr(cpp_environment, "CPP_ROCM_LINK", absent)
    components = tuple(
        component
        for component in load_quality_components(tmp_path / "spec/quality-gates.json", tmp_path)
        if component.component_id == engine
    )

    def child(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        inputs = rust_environment.registered_gate_inputs(
            tmp_path, components, cast(dict[str, str], options["env"])
        )
        return subprocess.CompletedProcess(
            argv, 0, json.dumps({"data": dict(inputs), "errors": []})
        )

    monkeypatch.setattr(os, "environ", {"PATH": "/captured-host-only"})
    monkeypatch.setattr(subprocess, "run", child)
    # When: actual quality-host reentry binds just the selected CPU engine.
    data = execution.dispatch_quality_host(registry, ["build", "--engine", engine])
    # Then: other registered engines do not cause native bundle/root requirements or creation.
    assert data == {} and not absent.exists()
    assert len(registry.select("rust", None)) > 1


def test_should_refuse_unknown_native_selection_when_the_real_binder_admits_engine_ids(
    tmp_path: Path,
) -> None:
    # Given: the actual registered census and a foreign selected native engine ID.
    _registered_repository(tmp_path)
    # When: the same native-input helper admits that selection.
    with pytest.raises(
        rust_environment.RustEnvironmentError, match="outside the registered census"
    ):
        rust_environment.registered_native_inputs(
            tmp_path, {}, selected_engines=frozenset({"unknown-engine"})
        )
    # Then: an unregistered selection cannot silently bypass native input binding.
    assert not (tmp_path / "build").exists()


@pytest.mark.parametrize(
    "field",
    ("pin_format", "shared_dependencies", "probe", "tools"),
    ids=("pin-format", "shared-dependencies", "probe", "tools"),
)
@pytest.mark.parametrize(
    "defect",
    ("missing", "wrong-type", "invalid-value"),
    ids=("missing-field", "wrong-field-type", "invalid-field-value"),
)
def test_should_name_quality_registry_when_family_fields_are_missing_or_malformed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], field: str, defect: str
) -> None:
    # Given: an admitted registry, then one missing or malformed family field.
    repository(tmp_path)
    path = tmp_path / "spec/quality-gates.json"
    document = json.loads(path.read_text())
    metadata = document["frontdoor"]["families"]["rust"]
    if defect == "missing":
        metadata.pop(field)
    elif defect == "wrong-type":
        metadata[field] = None
    else:
        metadata[field] = "unknown-format" if field == "pin_format" else [""]
    path.write_text(json.dumps(document))
    # When: input admission runs, before doctor/list consumers or any child.
    code = cli.main(["list", "--json", "--repository-root", str(tmp_path)])
    message = json.loads(capsys.readouterr().out)["errors"][0]["message"]
    # Then: the actual malformed file and field are usage2, never a failed-child/tool defect1.
    assert code == _USAGE and str(path) in message and field in message
    assert "report the tool failure" not in message


@pytest.mark.parametrize(
    "defect",
    (
        pytest.param("families-type", id="families-not-object"),
        pytest.param("families-empty", id="empty-families"),
        pytest.param("record", id="family-not-object"),
        pytest.param("pin", id="pin-not-string"),
        pytest.param("telemetry", id="telemetry-not-string"),
        pytest.param("probe", id="empty-probe"),
    ),
)
def test_should_reject_family_shape_at_admission_when_nested_metadata_is_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], defect: str
) -> None:
    # Given: one malformed container or scalar at the admitted family-input boundary.
    repository(tmp_path)
    path = tmp_path / "spec/quality-gates.json"
    document = json.loads(path.read_text())
    families = document["frontdoor"]["families"]
    if defect.startswith("families-"):
        document["frontdoor"]["families"] = [] if defect == "families-type" else {}
    elif defect == "record":
        families["rust"] = None
    else:
        families["rust"][defect] = [] if defect == "probe" else None
    path.write_text(json.dumps(document))
    # When: input validation runs before consumer indexing or native dispatch.
    code = cli.main(["list", "--json", "--repository-root", str(tmp_path)])
    message = json.loads(capsys.readouterr().out)["errors"][0]["message"]
    # Then: every new shape guard names the file and keeps malformed input at usage2.
    assert code == _USAGE and str(path) in message
    assert "Invalid frontdoor family" in message
