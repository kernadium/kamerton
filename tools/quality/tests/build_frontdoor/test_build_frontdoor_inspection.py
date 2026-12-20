"""Dependency-free inspection and fail-closed selection; no engine is executed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_build import cli, doctor, generate
from kamerton_build.registry import (
    MANDATORY_SHARED_COMPONENT_IDS,
    SCHEMA,
    BuildError,
    Registry,
    contained,
    read_json,
)
from kamerton_quality.gate_registry import load_engine_ids
from kamerton_quality.package_layouts.python_comparison_anchors import (
    declared_comparison_anchor_ids,
)
from kamerton_quality.shell_tripwire import audit_shell_execution
from kamerton_quality.source_ownership.source_ownership import (
    BUILD_FRONTDOOR_ROOT,
    SourceOwnershipError,
    load_source_ownership,
    owner_for_path,
)

from tools.quality.tests.build_frontdoor.build_frontdoor_support import (
    ROOT,
    change_registry,
    matching_tool_versions,
    populate_fixture_rust_homes,
    repository,
    stub_cpp_doctor_probes,
)

_USAGE = 2
_PREREQUISITE = 3
_STALE = 4


def test_should_select_actual_census_when_registry_is_read() -> None:
    # Given: the actual component registry.
    registry = Registry.load(ROOT)
    expected_engines = set(load_engine_ids(ROOT / "spec/engines.json"))
    # When: all engines and a selected family are inspected.
    engines, rust = registry.select(None, None), registry.select("rust", None)
    anchors = declared_comparison_anchor_ids(
        ROOT, tuple(str(row["component_id"]) for row in engines)
    )
    # Then: helper components are not engines and package ownership stays native.
    assert {row["component_id"] for row in engines} == expected_engines
    assert len(engines) == len(expected_engines)
    assert len(registry.components) == (
        len(expected_engines) + len(MANDATORY_SHARED_COMPONENT_IDS) + len(anchors)
    )
    assert {row["development"]["family"] for row in engines} == {
        "rust",
        "python",
        "cpp",
        "dotnet",
        "julia",
        "mojo",
    }
    assert {row["component_id"] for row in registry.select("julia", None)} == {"julia"}
    assert all(row["development"]["family"] == "rust" for row in rust)


@pytest.mark.parametrize(
    "family,engine",
    [
        pytest.param("unknown", None, id="unknown-family"),
        pytest.param("", None, id="empty-family"),
        pytest.param(None, "", id="empty-engine"),
        pytest.param(None, "unknown", id="unknown-engine"),
        pytest.param("cpp", "rust_educational", id="family-engine-mismatch"),
    ],
)
def test_should_refuse_invalid_selection_when_no_native_row_matches(
    family: str | None, engine: str | None
) -> None:
    # Given: only actual registered engines.
    registry = Registry.load(ROOT)
    # When: an invalid family or engine is requested.
    with pytest.raises(BuildError) as caught:
        registry.select(family, engine)
    # Then: an empty argument cannot accidentally select every engine.
    assert caught.value.code == _USAGE


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("[]", id="wrong-shape"),
        pytest.param('{"broken":', id="malformed-json"),
        pytest.param('{"x":1,"x":2}', id="duplicate-key"),
        pytest.param('{"x":NaN}', id="nonfinite"),
    ],
)
def test_should_refuse_ambiguous_json_when_registry_input_is_invalid(
    tmp_path: Path, text: str
) -> None:
    # Given: invalid shape, duplicate keys or nonfinite values.
    path = tmp_path / "invalid.json"
    path.write_text(text)
    # When: the stdlib-only loader reads the bytes.
    with pytest.raises(BuildError) as caught:
        read_json(path)
    # Then: malformed data is not accepted as defaults.
    assert caught.value.code == _USAGE


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param("/etc/passwd", id="absolute"),
        pytest.param("../outside", id="parent-traversal"),
        pytest.param("", id="empty"),
    ],
)
def test_should_refuse_escaping_path_when_admission_resolves_it(
    tmp_path: Path, relative: str
) -> None:
    # Given: an empty private source root.
    root = tmp_path / "source"
    root.mkdir()
    # When: an unsafe registered path is resolved.
    with pytest.raises(BuildError) as caught:
        contained(root, relative)
    # Then: invalid paths are refused while a contained ordinary path is accepted.
    assert caught.value.code == _USAGE
    assert contained(root, "allowed/input") == root / "allowed/input"


def test_should_refuse_redirected_parent_when_it_escapes_checkout(tmp_path: Path) -> None:
    # Given: a source parent redirected to another private directory.
    source, outside = tmp_path / "source", tmp_path / "outside"
    source.mkdir()
    outside.mkdir()
    (source / "redirect").symlink_to(outside, target_is_directory=True)
    # When: containment resolves the parent.
    with pytest.raises(BuildError, match="escapes") as caught:
        contained(source, "redirect/result")
    # Then: the escape is an input error, without rejecting ordinary contained parents.
    assert caught.value.code == _USAGE
    assert contained(source, "ordinary/result") == source / "ordinary/result"


def test_should_read_native_pin_when_no_new_version_table_exists(tmp_path: Path) -> None:
    # Given: real native pin formats in a small source-only fixture.
    registry = repository(tmp_path)
    # When: native versions are inspected and a fixture-only Python pin changes.
    values = {family: registry.version(family) for family in registry.configuration["families"]}
    (tmp_path / ".python-version").write_text("3.14.99\n")
    # Then: the new value is read from the native file, not a second table.
    assert registry.version("python") == "3.14.99"
    assert values["python"] == (ROOT / ".python-version").read_text().strip()
    assert all(values.values())


def test_should_preserve_closure_when_family_is_not_checked_out(tmp_path: Path) -> None:
    # Given: readable metadata and one absent family.
    registry = repository(tmp_path)
    before = registry.closure("rust")
    (tmp_path / "src/rust").rename(tmp_path / "parked-rust")
    # When: list inspects rows without importing or installing their language.
    inventory = registry.inventory(registry.select("rust", None))
    # Then: absence is explicit and folder generation does not depend on checkout state.
    assert all(row["checkout"] == "not_checked_out" for row in inventory)
    assert registry.closure("rust") == before
    assert not any(path.startswith("docs/evidence") for path in before)


def test_should_print_partial_clone_when_caller_supplies_url(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: source metadata and a caller-provided URL.
    repository(tmp_path)
    # When: public list renders its sparse closure.
    code = cli.main(
        [
            "list",
            "--engine",
            "rust_educational",
            "--json",
            "--repository-root",
            str(tmp_path),
            "--clone-url",
            "https://example.invalid/source",
        ]
    )
    data = json.loads(capsys.readouterr().out)["data"]
    # Then: partial clone and cone settings are explicit, with sparse support honestly pending.
    commands = data["clone_commands"]["rust"]
    assert code == 0 and "--filter=blob:none" in commands[0] and "--sparse" in commands[0]
    assert "--cone" in commands[2]
    assert data["sparse_status"] == "family_test_input_closure_not_independently_verified"
    assert data["not_implemented"] == ["clean execution"]


def test_should_run_without_site_packages_when_isolated_entry_is_invoked(tmp_path: Path) -> None:
    # Given: no fixture venv and site-package loading disabled.
    repository(tmp_path)
    entry = ROOT / "tools/quality/src/kamerton_build/entry.py"
    # When: an actual isolated interpreter uses the inspection implementation.
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(entry),
            "list",
            "--repository-root",
            str(tmp_path),
            "--engine",
            "rust_educational",
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    # Then: no installed project dependency was required.
    envelope = json.loads(result.stdout)
    assert result.returncode == 0, result.stderr
    assert envelope["schema"] == SCHEMA and len(envelope["data"]["engines"]) == 1
    assert not (tmp_path / ".venv").exists()


def test_should_name_python_installation_when_shell_entry_has_no_interpreter(
    tmp_path: Path,
) -> None:
    # Given: an empty tool path, not a mocked process.
    # When: the actual shell entry cannot find its inspection interpreter.
    missing = subprocess.run(
        ["/bin/sh", str(ROOT / "kamerton"), "doctor", "--json"],
        env={"PATH": str(tmp_path / "absent-tools")},
        capture_output=True,
        text=True,
        check=False,
    )
    # Then: the versioned failure names the installation fix.
    assert missing.returncode == _PREREQUISITE
    assert json.loads(missing.stdout)["schema"] == SCHEMA


@pytest.mark.parametrize(
    "observed,ready",
    [
        pytest.param("cargo 1.100.1", True, id="exact"),
        pytest.param("cargo 1.100.10", False, id="prefix-similar"),
    ],
)
def test_should_compare_exact_pin_when_doctor_probes_native_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observed: str, ready: bool
) -> None:
    # Given: a synthetic tool probe, not compiler evidence.
    registry = repository(tmp_path)
    populate_fixture_rust_homes(registry.root, monkeypatch)
    monkeypatch.delenv("KAMERTON_CHROMIUM_BIN", raising=False)
    tool_versions = matching_tool_versions(registry)

    def probe(argv: list[str], _root: str) -> tuple[bool, str]:
        if "--dump-dom" in argv:
            return True, "<html><head></head><body></body></html>"
        if argv[:2] == ["rustup", "run"]:
            return True, observed
        if argv[0] in tool_versions:
            return True, tool_versions[argv[0]]
        return True, f"Python {registry.version('python')}.10"

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    # When: doctor compares the native Rust pin.
    report = doctor.inspect(registry, registry.select(None, "rust_educational"))
    # Then: prefix-similar versions do not pass.
    rust = next(row for row in report["toolchains"] if row["family"] == "rust")
    assert (rust["status"] == "ready") is ready
    assert report["project_packages_checked"] is False


@pytest.mark.parametrize(
    "observed,ready",
    [
        pytest.param("cmake version 3.27.9", False, id="too-old"),
        pytest.param("cmake version 4.3.0", True, id="newer-supported"),
    ],
)
def test_should_enforce_native_minimum_when_cmake_is_probed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observed: str, ready: bool
) -> None:
    # Given: the native CMake minimum and a synthetic probe, with the SDK analyzer at the standard
    # ROCm location (ROCM_PATH relocation has its own tests).
    registry = repository(tmp_path)
    stub_cpp_doctor_probes(monkeypatch, registry, fallback_output=observed)
    # When: the compiler-independent prerequisite is checked.
    report = doctor.inspect(registry, registry.select(None, "cpp_hip"))
    # Then: simply finding an older executable is not success.
    assert (report["toolchains"][0]["status"] == "ready") is ready


def test_should_preserve_telemetry_when_doctor_reports_preference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a telemetry preference and no real tool invocation.
    registry = repository(tmp_path)
    monkeypatch.setenv("DOTNET_CLI_TELEMETRY_OPTOUT", "0")
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (True, registry.version("dotnet")))
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    before = dict(os.environ)
    # When: .NET doctor reports the preference.
    report = doctor.inspect(registry, registry.select("dotnet", None))
    # Then: the instruction is provided but no caller setting changes.
    assert dict(os.environ) == before
    assert report["toolchains"][0]["telemetry_setting"] == "0"
    assert "DOTNET_CLI_TELEMETRY_OPTOUT=1" in report["toolchains"][0]["telemetry"]
    assert report["telemetry_changed"] is False


@pytest.mark.parametrize(
    "variable",
    [
        pytest.param("DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE", id="workload-update-notice"),
        pytest.param("DOTNET_SDK_VULNERABILITY_CHECK_DISABLE", id="vulnerability-check"),
        pytest.param("ORT_DISABLE_TELEMETRY", id="onnx-runtime"),
    ],
)
def test_should_report_each_dotnet_off_switch_when_doctor_inspects_dotnet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    # Given: one off-switch set to a recognisable value and no real tool invocation.
    registry = repository(tmp_path)
    monkeypatch.setenv(variable, "caller-value")
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (True, registry.version("dotnet")))
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: "/fixture/tool")
    before = dict(os.environ)
    # When: .NET doctor reports its switches.
    report = doctor.inspect(registry, registry.select("dotnet", None))
    # Then: that switch is reported with the caller's value, and the caller's environment is kept.
    assert report["toolchains"][0]["telemetry_details"][variable] == "caller-value"
    assert variable in report["toolchains"][0]["telemetry"]
    assert dict(os.environ) == before


def test_should_preserve_details_when_json_doctor_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: an unavailable native toolchain.
    repository(tmp_path)
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (False, "Missing rustup"))
    monkeypatch.setattr("kamerton_build.doctor.shutil.which", lambda _name: None)
    # When: the public command renders its refusal.
    code = cli.main(
        ["doctor", "--engine", "rust_educational", "--json", "--repository-root", str(tmp_path)]
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: diagnostics retain the fix and never claim setup success.
    assert code == _PREREQUISITE and envelope["status"] == "failed"
    assert envelope["data"]["toolchains"][0]["missing_tools"]
    assert envelope["data"]["downloads"] is False


@pytest.mark.parametrize(
    "verb",
    [
        pytest.param("doctor", id="doctor"),
        pytest.param("setup", id="setup"),
        pytest.param("build", id="build"),
        pytest.param("test", id="test"),
        pytest.param("check", id="check"),
        pytest.param("bench", id="bench"),
        pytest.param("clean", id="clean"),
        pytest.param("list", id="list"),
    ],
)
def test_should_render_versioned_help_when_each_verb_requests_json(
    verb: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: no checkout/tool prerequisite for help.
    # When: each public verb requests structured help.
    code = cli.main([verb, "--json", "--help"])
    envelope = json.loads(capsys.readouterr().out)
    # Then: one valid envelope is emitted, without mixed plain output.
    assert code == 0 and envelope["schema"] == SCHEMA
    assert "--help" in envelope["data"]["help"]
    if verb == "check":
        for flag in (
            "--full",
            "--changed",
            "--development-state",
            "--development-output",
            "--release-output",
        ):
            assert flag in envelope["data"]["help"]


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("schema", "unknown/v99", id="unknown-schema"),
        pytest.param("unexpected", True, id="extra-field"),
    ],
)
def test_should_refuse_schema_drift_when_registry_changes(
    tmp_path: Path, field: str, value: object
) -> None:
    # Given: a mismatched schema or unknown field.
    repository(tmp_path)
    change_registry(tmp_path, field, value)
    # When: inspection validates the registry.
    with pytest.raises(BuildError) as caught:
        Registry.load(tmp_path)
    # Then: no adapter or installer can be selected.
    assert caught.value.code == _USAGE


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param("kamerton", id="launcher"),
        pytest.param("spec/build-jobs.json", id="job-inputs"),
        pytest.param("tools/native-commands.md", id="command-docs"),
    ],
)
def test_should_refuse_stale_generated_file_when_any_product_changes(
    tmp_path: Path, relative: str
) -> None:
    # Given: one stale generated output.
    registry = repository(tmp_path)
    (tmp_path / relative).write_text("stale")
    # When: the read-only generation check runs.
    with pytest.raises(BuildError) as caught:
        generate.verify(registry)
    # Then: the error directs regeneration instead of silently passing.
    assert caught.value.code == _STALE


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("control", id="exact-generated-control"),
        pytest.param("body", id="changed-launcher"),
        pytest.param("extra", id="unregistered-executable"),
        pytest.param("symlink", id="redirected-launcher"),
        pytest.param("registry", id="changed-registry"),
    ],
)
def test_should_admit_only_exact_frontdoor_when_executable_source_is_audited(
    tmp_path: Path, mutation: str
) -> None:
    # Given: the generated launcher, not an arbitrary shell exception.
    repository(tmp_path)
    launcher = tmp_path / "kamerton"
    launcher.chmod(0o755)
    # When: one adversarial source change is planted, or the exact control is retained.
    if mutation == "body":
        launcher.write_text(launcher.read_text() + "echo unauthorized\n")
    elif mutation == "extra":
        other = tmp_path / "unregistered"
        other.write_text("true\n")
        other.chmod(0o755)
    elif mutation == "symlink":
        launcher.rename(tmp_path / "redirect")
        launcher.symlink_to(tmp_path / "redirect")
    elif mutation == "registry":
        change_registry(tmp_path, "schema", "unknown")
    findings = audit_shell_execution(tmp_path, ())
    # Then: only the exact generated control is admitted; all executable mutations fire.
    assert bool(findings) is (mutation != "control")
    assert all(finding.rule_id == "SHELL_EXECUTABLE_SOURCE" for finding in findings)


def test_should_require_owned_tool_source_when_no_stage_marker_exists() -> None:
    # Given: the exact registry and declared shared owner.
    engines = load_engine_ids(ROOT / "spec/engines.json")
    entries = load_source_ownership(ROOT / "spec/source-ownership.json", engines)
    source = BUILD_FRONTDOOR_ROOT + "/cli.py"
    assert owner_for_path(source, entries) == "shared"
    # When: the real tool source has no declared owner.
    unowned = tuple(row for row in entries if row.path != BUILD_FRONTDOOR_ROOT)
    # Then: a missing real owner still refuses without a stage marker.
    with pytest.raises(SourceOwnershipError, match="OWN105"):
        owner_for_path(source, unowned)
