"""Registered native inputs and diagnostic controls, without executing native tools."""

from __future__ import annotations

import importlib
import json
import os
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NoReturn

import pytest
from kamerton_benchmark.cli import _create_parser
from kamerton_build import cli, doctor, execution, generate
from kamerton_build.adapters import load
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import execution_resources
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_quality.gate_registry import QualityComponent

from tools.quality.tests.build_frontdoor.build_frontdoor_support import (
    ROOT,
    matching_tool_versions,
    repository,
)
from tools.quality.tests.shared_tools.shared_tools_support import quality_environment

_USAGE = 2
_PREREQUISITE = 3
_STALE = 4


@pytest.mark.parametrize(
    "engine", [pytest.param("rust_cubecl", id="cubecl"), pytest.param("rust_burn", id="burn")]
)
def test_should_bind_registered_cargo_inputs_when_native_rows_reach_the_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    engine: str,
) -> None:
    # Given: a native row and planted authenticated inputs, not an LLVM/ROCm probe.
    registry = repository(tmp_path)
    bound = {
        "XDG_DATA_HOME": str(tmp_path / "retained data"),
        "KAMERTON_LLVM_BUNDLE_CACHE": str(tmp_path / "llvm-cache"),
        "ROCM_PATH": str(tmp_path / "rocm"),
    }
    requests: list[tuple[str, ...]] = []
    children: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setenv("XDG_DATA_HOME", "/caller/value/for/admission")
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)

    def bind(
        root: Path,
        components: Sequence[QualityComponent],
        caller: Mapping[str, str],
        fixed_image: bool,
        *,
        standalone_cpu_engines: frozenset[str] = frozenset(),
    ) -> dict[str, str]:
        assert root == tmp_path and caller["XDG_DATA_HOME"] == "/caller/value/for/admission"
        assert not fixed_image and standalone_cpu_engines == frozenset()
        requests.append(tuple(component.component_id for component in components))
        return bound

    def child(argv: list[str], **options: object) -> int:
        environment = options["env"]
        assert isinstance(environment, dict)
        children.append((argv, environment))
        return 0

    monkeypatch.setattr(coverage_rust_environment, "registered_gate_inputs", bind)
    monkeypatch.setattr(execution_resources, "run_forwarded", child)
    # When: the native executor dispatches the selected build rows through the source builder.
    result = execution.native(registry, registry.select(None, engine), "build", None)
    # Then: the shared binder feeds actual and replayable printed Cargo environments.
    assert requests == [(engine,)] and children and result["scope"] == [engine]
    printed = [line[2:] for line in capsys.readouterr().err.splitlines() if line.startswith("$ ")]
    assert len(printed) == len(children)
    for (argv, environment), line in zip(children, printed, strict=True):
        assert argv[-4] == "kamerton_build.adapters.rust_source_build"
        assert argv[-3:-1] == [engine, "build"]
        assert argv[-1].isdigit()
        assert all(environment[name] == value for name, value in bound.items())
        assert all(f"{name}={value}" in shlex.split(line) for name, value in bound.items())
        assert environment["CARGO_NET_OFFLINE"] == "true"


def test_should_refuse_cargo_launch_when_registered_native_inputs_reject_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a CubeCL row and a planted conflict at the shared input-admission boundary.
    registry = repository(tmp_path)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)

    def rejected(*_args: object, **_kwargs: object) -> NoReturn:
        raise coverage_rust_environment.RustSemanticOverrideError("caller ROCM_PATH differs")

    monkeypatch.setattr(coverage_rust_environment, "registered_gate_inputs", rejected)
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: pytest.fail("native launch"))
    # When: the selected native command attempts to bind its environment.
    with pytest.raises(coverage_rust_environment.RustSemanticOverrideError) as caught:
        execution.native(registry, registry.select(None, "rust_cubecl"), "build", None)
    # Then: the caller conflict is preserved before any printed/executed Cargo command.
    assert "ROCM_PATH differs" in str(caught.value)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("HTTPS_PROXY", id="https-proxy"),
        pytest.param("HTTP_PROXY", id="http-proxy"),
        pytest.param("NO_PROXY", id="proxy-exceptions"),
        pytest.param("SSL_CERT_FILE", id="private-ca"),
        pytest.param("SSL_CERT_DIR", id="private-ca-directory"),
        pytest.param("https_proxy", id="lowercase-https-proxy"),
        pytest.param("http_proxy", id="lowercase-http-proxy"),
        pytest.param("no_proxy", id="lowercase-proxy-exceptions"),
    ],
)
def test_should_forward_network_configuration_only_when_setup_launches_its_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Given: a caller's proxy/CA setting and an installer replaced by a HOST capture.
    value = str(tmp_path / "network setting")
    monkeypatch.setenv(name, value)
    children: list[dict[str, str]] = []

    def child(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        environment = options["env"]
        assert isinstance(environment, dict)
        children.append(environment)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", child)
    # When: setup and an offline command form their actual child environments.
    execution.run_command(tmp_path, ["captured-installer"], setup=True)
    execution.run_command(tmp_path, ["captured-native-check"])
    # Then: network configuration reaches setup only, never a closed check environment.
    assert children[0][name] == value and name not in children[1]
    assert "PIP_NO_INDEX" not in children[0] and children[1]["PIP_NO_INDEX"] == "1"


def test_should_name_registered_dotnet_repair_when_no_restore_is_missing() -> None:
    # Given: an invalid command and a valid locked no-restore control.
    adapter = load("dotnet")
    command = ["dotnet", "build", "native.csproj"]
    # When: native command admission sees implicit restore.
    with pytest.raises(ValueError) as caught:
        adapter.validate(command, "unused")
    adapter.validate([*command, "--no-restore"], "unused")
    # Then: the exact diagnostic requests argv repair, never setup as a remedy.
    assert str(caught.value) == (".NET checks require --no-restore; repair the registered command.")
    assert "setup" not in str(caught.value)


def test_should_print_copyable_regeneration_when_a_generated_file_is_stale(tmp_path: Path) -> None:
    # Given: valid generated products, then one stale generated document.
    registry = repository(tmp_path)
    generate.verify(registry)
    (tmp_path / "tools/native-commands.md").write_text("stale")
    # When: generated-product admission reads that exact file.
    with pytest.raises(BuildError) as caught:
        generate.verify(registry)
    # Then: both the stale path and complete executable regeneration command are retained.
    assert caught.value.code == _STALE
    assert "tools/native-commands.md" in str(caught.value)
    assert "PYTHONPATH=tools/quality/src python3 -m kamerton_build.generate --write." in str(
        caught.value
    )


@pytest.mark.parametrize(
    "relative",
    (
        "src/mojo/kamerton_mojo/optimizer/q8/q8_signed_codebook.mojo",
        "src/mojo/kamerton_mojo/optimizer/q8/q8_unsigned_codebook.mojo",
        "src/julia/Kamerton/src/fixtures/strict-math-kats.json",
    ),
    ids=("signed-q8", "unsigned-q8", "julia-independent-kats"),
)
def test_should_refuse_changed_answer_copy_when_ordinary_generated_guard_runs(
    tmp_path: Path, relative: str
) -> None:
    # Given: the ordinary generated guard and a changed copy, with original inputs untouched
    registry = repository(tmp_path)
    generate.verify(registry)
    target = tmp_path / relative
    target.write_text(target.read_text() + "changed-copy\n")
    # When: the same guard used by ordinary checks regenerates answers in memory
    with pytest.raises(BuildError, match=relative) as refusal:
        generate.verify(registry)
    # Then: numerical copies cannot evade the routine check by omitting --generated
    assert refusal.value.code == _STALE


@pytest.mark.parametrize(
    "comparison_ref",
    (None, "", "--all", "HEAD\n"),
    ids=("missing", "empty", "option-shaped", "newline"),
)
def test_should_refuse_invalid_change_base_when_native_check_scope_is_selected(
    tmp_path: Path, comparison_ref: str | None
) -> None:
    # Given: a native check with an absent or unsafe base, before any native tool launches
    registry = repository(tmp_path)
    rows = registry.select(None, "rust_educational")
    # When: the front door applies the shared comparison-ref validator
    with pytest.raises(BuildError) as refusal:
        execution.native(registry, rows, "check", None, execution.NativeOptions(comparison_ref))
    # Then: every invalid base fails early with the same actionable scope requirement
    assert refusal.value.code == _USAGE
    assert all(word in str(refusal.value) for word in ("Why:", "Fix:", "non-waivable"))


def test_should_require_actual_base_when_generated_duplication_argv_is_replayed(
    tmp_path: Path,
) -> None:
    # Given: the actual generated native table and a shell-only argv probe, never a scanner.
    registry = repository(tmp_path)
    document = generate.products(registry)["tools/native-commands.md"]
    command = next(
        line for line in document.splitlines() if "-m kamerton_quality.duplication" in line
    )
    probe = "set -- " + command + '; printf "%s\\n" "$@"'
    # When: /bin/sh expands the exact documented command without or with the caller's base.
    missing = subprocess.run(
        ["/bin/sh", "-c", probe], env={}, capture_output=True, text=True, check=False, timeout=10
    )
    base = "refs/remotes/origin/review-base"
    supplied = subprocess.run(
        ["/bin/sh", "-c", probe],
        env={"COMPARISON_REF": base},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    # Then: absent input refuses, while explicit input survives as one exact argv value.
    assert missing.returncode != 0 and "Set COMPARISON_REF" in missing.stderr
    assert supplied.returncode == 0
    assert supplied.stdout.splitlines()[-2:] == ["--comparison-ref", base]
    assert "HEAD^" not in command


def test_should_show_plain_toolchain_details_when_doctor_finds_missing_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a checked-out Rust engine and missing tool probes, without executing a tool.
    repository(tmp_path)
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (False, "Missing pinned native tool"))
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    # When: plain doctor reports the native prerequisites.
    code = cli.main(["doctor", "--engine", "rust_educational", "--repository-root", str(tmp_path)])
    message = capsys.readouterr().err
    # Then: observed status, missing executable and concrete toolchain remedy are visible.
    assert code == _PREREQUISITE
    assert "rust: missing_or_mismatched" in message and "Missing: git" in message
    assert "Observed: Missing pinned native tool" in message
    assert "Install the required native toolchain, then run setup" in message


def test_should_derive_python_probe_when_the_native_pin_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a planted native Python minor-version pin, not a duplicate expected-version table.
    registry = repository(tmp_path)
    (tmp_path / ".python-version").write_text("3.15\n")
    commands: list[list[str]] = []
    tool_versions = matching_tool_versions(registry)

    def probe(command: list[str], _root: str) -> tuple[bool, str]:
        commands.append(command)
        if command[0] in tool_versions:
            return True, tool_versions[command[0]]
        return True, "Python 3.15.4"

    monkeypatch.setattr(doctor, "_probe", probe)
    monkeypatch.setattr(shutil, "which", lambda name: "/captured/" + name)
    # When: doctor projects its probe through the native major/minor template.
    report = doctor.inspect(registry, registry.select(None, "python_iree"))
    # Then: the minor version selects the executable and any patch of it is admitted.
    assert commands[0] == ["python3.15", "--version"]
    assert report["toolchains"][0]["required"] == "3.15"
    assert report["toolchains"][0]["requirement"] == "==3.15.*"
    assert report["toolchains"][0]["status"] == "ready"


@pytest.mark.parametrize(
    "observed",
    [
        pytest.param("Python 3.16.0", id="another-minor"),
        pytest.param("Python 3.15", id="no-patch-reported"),
    ],
)
def test_should_refuse_python_when_the_probe_reports_another_minor_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observed: str
) -> None:
    # Given: a native Python minor-version pin and a probe that does not report a patch of it.
    registry = repository(tmp_path)
    (tmp_path / ".python-version").write_text("3.15\n")
    monkeypatch.setattr(doctor, "_probe", lambda *_args: (True, observed))
    monkeypatch.setattr(shutil, "which", lambda name: "/captured/" + name)
    # When: doctor inspects the Python family.
    report = doctor.inspect(registry, registry.select(None, "python_iree"))
    # Then: the family is not ready, so every verb that needs tools refuses.
    assert report["toolchains"][0]["status"] == "missing_or_mismatched"


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["watch"], id="implicit-jsonl"),
        pytest.param(["watch", "--jsonl"], id="explicit-jsonl"),
    ],
)
def test_should_map_structured_watch_when_benchmark_argv_reaches_the_real_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    # Given: the native benchmark parser and a captured process replacement.
    repository(tmp_path)
    quality_environment(monkeypatch, tmp_path)
    parsed: list[bool] = []

    class DelegatedError(Exception):
        pass

    def replace(_host: str, argv: list[str], _environment: dict[str, str]) -> NoReturn:
        options = _create_parser().parse_args(argv[3:])
        parsed.append(options.command_name == "watch" and options.jsonl)
        assert argv.count("--jsonl") == 1 and "--json" not in argv
        raise DelegatedError

    monkeypatch.setattr(os, "execve", replace)
    monkeypatch.setattr(os, "chdir", lambda _path: None)
    # When: structured front-door output is mapped to native watch's JSONL option.
    with pytest.raises(DelegatedError):
        cli.main(["bench", "--json", "--repository-root", str(tmp_path), *arguments])
    # Then: the actual parser admits the final command without an unsupported --json.
    assert parsed == [True]


@pytest.mark.parametrize(
    "relative,document",
    [
        pytest.param("spec/quality-gates.json", {"frontdoor": None}, id="quality-registry"),
        pytest.param("spec/engines.json", {"engines": [{}]}, id="engine-census"),
        pytest.param("spec/source-ownership.json", {"entries": [{}]}, id="source-ownership"),
    ],
)
def test_should_name_actual_registry_file_when_its_data_shape_is_invalid(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    relative: str,
    document: dict[str, object],
) -> None:
    # Given: one malformed real input file, with the other input files unchanged.
    repository(tmp_path)
    (tmp_path / relative).write_text(json.dumps(document))
    # When: public list loads the registry/census and sparse source ownership.
    code = cli.main(["list", "--family", "rust", "--json", "--repository-root", str(tmp_path)])
    envelope = json.loads(capsys.readouterr().out)
    message = envelope["errors"][0]["message"]
    # Then: invalid input names its actual file rather than blaming the quality registry.
    assert code == _USAGE and str(tmp_path / relative) in message
    if relative != "spec/quality-gates.json":
        assert "quality-gates.json" not in message


def test_should_report_setup_prerequisite_when_plain_benchmark_help_cannot_import_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: no quality environment and an inspection interpreter missing parser dependencies.
    repository(tmp_path)
    original = importlib.import_module

    def unavailable(name: str) -> object:
        if name == "kamerton_benchmark.cli":
            raise ImportError("parser dependency absent")
        return original(name)

    monkeypatch.setattr(importlib, "import_module", unavailable)
    # When: plain help needs the selected parser host rather than a copied parser.
    code = cli.main(["bench", "--help", "--repository-root", str(tmp_path)])
    # Then: the missing prerequisite is actionable and no setup process was launched.
    assert code == _PREREQUISITE
    assert "Missing quality environment; run setup" in capsys.readouterr().err
    assert not (tmp_path / ".venv").exists()


def test_should_include_shipping_julia_projects_when_sparse_folders_are_projected() -> None:
    # Given: the real Julia composition and its three locally pinned projects.
    registry = Registry.load(ROOT)
    # When: the native family sparse closure is projected.
    closure = tuple(Path(path) for path in registry.closure("julia"))
    # Then: every project and the shared bridge toolchain are visible without vendor directories.
    for relative in (
        "src/julia/Kamerton/Project.toml",
        "src/julia/Kamerton/environments/quality/Project.toml",
        "src/julia/Kamerton/environments/reactant/Project.toml",
        "src/cpp/configuration/cmake/rocm_toolchain.cmake",
        "src/cpp/.clang-tidy",
    ):
        path = Path(relative)
        assert (ROOT / path).is_file()
        # Cone checkout also includes files immediately under every ancestor of a cone root.
        assert any(
            path.is_relative_to(parent) or parent.is_relative_to(path.parent) for parent in closure
        ), relative
    assert not any(path.is_relative_to("vendor") for path in closure)
