"""Pure controls for fresh, bound instrumented Cargo preparation; no compiler is launched."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from kamerton_build.adapters import rust_source_build
from kamerton_quality import coverage_rust_build as build
from kamerton_quality.coverage_execution import coverage_execution_commands as commands
from kamerton_quality.coverage_rust import coverage_rust_environment as rust_environment
from kamerton_quality.coverage_rust.coverage_rust_environment import (
    RustCoverageEnvironment,
    reject_caller_overrides,
)
from kamerton_quality.coverage_rust_build import outputs
from kamerton_smoke.source_inputs import SourceInputError

_ROOT = Path(__file__).resolve().parents[4]


def _argv() -> list[str]:
    decision = json.loads((_ROOT / "spec/decisions/COV-001.json").read_bytes())
    row = next(
        row
        for row in decision["execution"]["admitted_language_commands"]
        if row["id"] == "rust_llvm_cov_json"
    )
    return [*row["argv"], *([] if "--no-clean" in row["argv"] else ["--no-clean"])]


def _exports(root: Path, cargo: Path) -> dict[str, str]:
    target = root / "build/coverage/rust/target/llvm-cov-target"
    wrapper = cargo / "bin/cargo-llvm-cov"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_bytes(b"fixture executable")
    wrapper.chmod(0o755)
    prefix = build._WRAPPER
    return {
        "LLVM_PROFILE_FILE": str(target / "rust-%p-%32m.profraw"),
        "RUSTC_WRAPPER": str(wrapper),
        "CARGO_LLVM_COV": "1",
        "CARGO_LLVM_COV_SHOW_ENV": "1",
        "CARGO_LLVM_COV_TARGET_DIR": str(target),
        "CARGO_LLVM_COV_BUILD_DIR": str(target),
        prefix: "1",
        prefix + "_RUSTFLAGS": "\x1f".join(
            [
                "-C",
                "instrument-coverage",
                "-Z",
                "coverage-options=branch",
                "--cfg=coverage",
                "--cfg=coverage_nightly",
                "--remap-path-prefix",
                f"{root}/src/rust/=",
            ]
        ),
        prefix + "_CRATE_NAMES": "kamerton_educational,kamerton_educational_tests",
    }


def _payload(values: dict[str, str]) -> bytes:
    return "".join(f"{name}={shlex.quote(value)}\n" for name, value in values.items()).encode()


def test_should_keep_every_cargo_selection_when_report_arguments_are_separated() -> None:
    # Given: the complete current registered collection, with only the approved no-clean addition.
    argv = _argv()
    # When: preparation selects the compiler recipe, without a shipping recipe substitution.
    recipe = build.collector_recipe(argv)
    # Then: package order, features, default-feature policy, all targets and offline locks survive.
    assert list(recipe.packages) == [
        argv[index + 1] for index, word in enumerate(argv) if word == "-p"
    ]
    assert recipe.build[recipe.build.index("--features") + 1] == argv[argv.index("--features") + 1]
    assert {"--no-default-features", "--all-targets", "--locked", "--offline"}.issubset(
        recipe.build
    )
    assert set(recipe.instrumentation) == {"--branch", "--remap-path-prefix"}
    assert "--no-clean" not in recipe.build and "--summary-only" not in recipe.build


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("missing-no-clean", id="missing-no-clean"),
        pytest.param("duplicate-no-clean", id="duplicate-no-clean"),
        pytest.param("unknown", id="unknown"),
        pytest.param("missing-value", id="missing-value"),
        pytest.param("wrong-toolchain", id="wrong-toolchain"),
    ],
)
def test_should_refuse_collector_when_shape_is_unreviewed(fault: str) -> None:
    # Given: a changed or malformed compilation/collection envelope.
    argv = _argv()
    # When: one recipe selection or option is changed before preparation.
    if fault == "missing-no-clean":
        argv.remove("--no-clean")
    elif fault == "duplicate-no-clean":
        argv.append("--no-clean")
    elif fault == "unknown":
        argv.append("--release")
    elif fault == "missing-value":
        argv.append("--features")
    else:
        argv[1] = "+stable"
    # Then: no speculative option dropping or different compiler route is admitted.
    with pytest.raises(build.RustSourceBindingError):
        build.collector_recipe(argv)


def test_should_project_only_export_marker_and_profile_pool_when_tool_exports_are_read(
    tmp_path: Path,
) -> None:
    # Given: the pinned tool's data exports and the existing closed environment.
    root, cargo = tmp_path / "repo", tmp_path / "cargo"
    values = _exports(root, cargo)
    child = {
        "CARGO_HOME": str(cargo),
        "RUSTFLAGS": "-Z unstable-options -C linker-features=+lld",
        "PATH": "/closed",
    }
    # When: preparation projects the tool's own instrumentation without evaluating shell code.
    projected = build.collection_environment(root, child, _payload(values))
    # Then: every other export and the original Rust flags prefix are byte-identical.
    assert "CARGO_LLVM_COV_SHOW_ENV" not in projected
    assert projected["LLVM_PROFILE_FILE"].endswith("/rust-%p-%m.profraw")
    assert projected["RUSTFLAGS"] == child["RUSTFLAGS"] and projected["PATH"] == "/closed"
    assert projected["KAMERTON_RUST_SOURCE_PHASE"] == "verified-builder"
    for name, value in values.items():
        if name not in {"CARGO_LLVM_COV_SHOW_ENV", "LLVM_PROFILE_FILE"}:
            assert projected[name] == value
    with pytest.raises(ValueError, match="KAMERTON_RUST_SOURCE_PHASE"):
        reject_caller_overrides({"KAMERTON_RUST_SOURCE_PHASE": "verified-builder"})


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("unknown", id="unknown"),
        pytest.param("missing", id="missing"),
        pytest.param("duplicate", id="duplicate"),
        pytest.param("shell-command", id="shell-command"),
        pytest.param("flags", id="flags"),
        pytest.param("profile", id="profile"),
        pytest.param("target", id="target"),
        pytest.param("marker", id="marker"),
        pytest.param("empty", id="empty"),
    ],
)
def test_should_refuse_export_when_instrumentation_is_changed(
    tmp_path: Path,
    fault: str,
) -> None:
    # Given: one unrecognized field, value shape, or shell-like extra token.
    root, cargo = tmp_path / "repo", tmp_path / "cargo"
    values = _exports(root, cargo)
    if fault == "unknown":
        values["RUSTC_BOOTSTRAP"] = "1"
    elif fault == "missing":
        del values["RUSTC_WRAPPER"]
    elif fault == "flags":
        values[build._WRAPPER + "_RUSTFLAGS"] += "\x1f-Copt-level=3"
    elif fault == "profile":
        values["LLVM_PROFILE_FILE"] = "/outside/rust-%p-%32m.profraw"
    elif fault == "target":
        values["CARGO_LLVM_COV_TARGET_DIR"] = "/outside"
    elif fault == "marker":
        values["CARGO_LLVM_COV_SHOW_ENV"] = "0"
    elif fault == "empty":
        values[build._WRAPPER + "_CRATE_NAMES"] = ""
    # When: modified export bytes reach the strict data parser.
    payload = _payload(values)
    if fault == "duplicate":
        payload += b"CARGO_LLVM_COV=1\n"
    elif fault == "shell-command":
        payload += b"touch /never-executed\n"
    # Then: exports are strict data, never instructions or a fallback compiler setting.
    with pytest.raises(build.RustSourceBindingError):
        build.collection_environment(root, {"CARGO_HOME": str(cargo)}, payload)


@pytest.mark.parametrize(
    "stale",
    [
        pytest.param("raw", id="raw"),
        pytest.param("data", id="data"),
        pytest.param("output", id="output"),
        pytest.param("symlink", id="symlink"),
    ],
)
def test_should_refuse_stale_evidence_when_same_round_cleanup_is_incomplete(
    tmp_path: Path,
    stale: str,
) -> None:
    # Given: a planted old profile or selected instrumented output after purported cleanup.
    target = tmp_path / "instrumented"
    target.mkdir()
    path = (
        target
        / {
            "raw": "stale.profraw",
            "data": "stale.profdata",
            "output": "engine",
            "symlink": "engine",
        }[stale]
    )
    if stale == "symlink":
        path.symlink_to(target / "absent")
    else:
        path.write_bytes(b"stale")
    # When: the selected output vector names any concrete stale compiler artifact.
    previous = (path,) if stale in {"output", "symlink"} else ()
    # Then: no stale data is silently collected or deleted to turn this check into a pass.
    with pytest.raises(SourceInputError, match="stale"):
        outputs.require_cleanup(target, previous)
    assert path.exists() or path.is_symlink()


def test_should_accept_empty_target_when_no_stale_evidence_remains(tmp_path: Path) -> None:
    # Given: no old instrumented output survives the same-round cleanup.
    target = tmp_path / "empty"
    target.mkdir()
    # When: an old selected compiler output is absent from the current target.
    previous = (target / "removed",)
    # Then: freshness is absence, not an invented empty report or source receipt.
    outputs.require_cleanup(target, previous)


def test_should_find_binding_when_bytes_cross_a_stream_chunk(tmp_path: Path) -> None:
    # Given: a bounded binary stand-in whose verified JSON crosses the streaming boundary.
    path = tmp_path / "engine"
    expected = b'{"source_tree":"current"}'
    path.write_bytes(b"x" * ((1 << 20) - 5) + expected + b"y")
    # When: streaming searches inspect actual output bytes and the binary then changes.
    present = outputs.contains_binding(path, expected)
    foreign = outputs.contains_binding(path, b'{"source_tree":"foreign"}')
    before = outputs.output_identity(path)
    path.write_bytes(path.read_bytes().replace(expected, b"null"))
    # Then: only the original embedded bytes match, and the changed identity is detected.
    assert present and not foreign
    assert outputs.output_identity(path) != before


def test_should_dispatch_bound_preparation_when_rust_collection_is_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an activated closed Rust child and a distinct standard process dispatcher.
    activated = cast(RustCoverageEnvironment, object())
    state = commands._RunState(
        tmp_path, commands.default_coverage_paths(tmp_path), {}, False, rust_environment=activated
    )
    seen: list[object] = []

    def collect(root: Path, argv: tuple[str, ...], child: object, **_: object) -> int:
        seen.append((root, argv, child))
        return 7

    monkeypatch.setattr(build, "run_collector", collect)
    argv = tuple(_argv())
    # When: exactly the registered Rust command reaches the ordinary runner seam.
    observed = commands.launch_standard_command(state, {"id": "rust_llvm_cov_json"}, argv)
    # Then: preparation owns collection; no generic subprocess fallback can bypass it.
    assert observed == (argv, 7) and seen == [(tmp_path, argv, activated)]


def _tool_version() -> str:
    decision = json.loads((_ROOT / "spec/decisions/COV-001.json").read_bytes())
    return str(decision["execution"]["rust_compiler_input_preparation"]["tool_version"])


def _declare_no_auxiliary_crates(root: Path, tool_version: str | None = None) -> None:
    """The fixture repository declares no standalone crate, so only the native workspace runs."""
    (root / "spec/decisions").mkdir(parents=True)
    (root / "spec/rust-package-layout.json").write_text('{"auxiliary_crates": []}\n')
    preparation: dict[str, Any] = {"auxiliary_collections": []}
    if tool_version is not None:
        preparation["tool_version"] = tool_version
    (root / "spec/decisions/COV-001.json").write_text(
        json.dumps({"execution": {"rust_compiler_input_preparation": preparation}}) + "\n"
    )


class _CollectorControl:
    def __init__(self, tmp_path: Path, fault: str) -> None:
        self.root, cargo = tmp_path / "repo", tmp_path / "cargo"
        self.fault = fault
        self.tool_version = _tool_version()
        self.exported = _exports(self.root, cargo)
        _declare_no_auxiliary_crates(
            self.root,
            None if fault == "missing-tool-pin" else self.tool_version,
        )
        self.target = self.root / "build/coverage/rust/target/llvm-cov-target"
        self.target.mkdir(parents=True)
        self.argv = tuple(_argv())
        recipe = build.collector_recipe(self.argv)
        self.metadata = {
            "packages": [
                {"id": name, "name": name, "targets": [{"name": name, "kind": ["lib"]}]}
                for name in recipe.packages
            ],
            "workspace_members": list(recipe.packages),
            "target_directory": str(self.target),
            "workspace_root": str(self.root / "src/rust"),
        }
        self.exported[build._WRAPPER + "_CRATE_NAMES"] = ",".join(
            name
            for package in recipe.packages
            for name in (
                package.replace("-", "_"),
                package.replace("-", "_") + "_tests",
                package.replace("-", "_"),
            )
        )
        self.child = {
            "CARGO_HOME": str(cargo),
            "CARGO_TARGET_DIR": str(self.target.parent),
            "KAMERTON_SOURCE_COMMIT": "a" * 40,
            "PATH": "/closed",
        }
        self.activated = cast(
            RustCoverageEnvironment, SimpleNamespace(child=self.child, host=object())
        )
        self.embedded = self.target / "binding/source-binding.json"
        self.encoded = b'{"source_tree":"verified"}'
        self.binding = cast(
            rust_source_build.CompilerBinding,
            SimpleNamespace(
                embedded=self.embedded, encoded=self.encoded, package="kamerton-educational"
            ),
        )
        self.binary = self.target / "debug/kamerton-engine-rust_educational"
        self.alias = self.target / "debug/deps/kamerton_engine_rust_educational-123"
        self.message: dict[str, Any] = {
            "reason": "compiler-artifact",
            "package_id": "kamerton-educational",
            "filenames": [str(self.binary)],
            "target": {"kind": ["bin"], "name": "kamerton-engine-rust_educational"},
            "profile": {"test": False},
            "executable": str(self.binary),
            "fresh": True,
        }
        self.messages = [self.message, {"reason": "build-finished", "success": True}]
        self.events: list[str] = []

    def capture(
        self,
        _root: Path,
        _host: object,
        command: list[str],
        environment: dict[str, str],
        output: Path,
    ) -> bytes:
        self.events.append(output.name)
        output.with_suffix(output.suffix + ".stderr").write_bytes(b"")
        if output.name == "version.txt":
            return (
                b"cargo-llvm-cov 0.8.0\n"
                if self.fault == "version"
                else f"{self.tool_version}\n".encode()
            )
        if output.name == "metadata.json":
            assert "--features" in command and "--no-default-features" in command
            return json.dumps(self.metadata).encode()
        if output.name == "clean.log":
            if self.fault == "cleanup":
                (self.target / "stale.profraw").write_bytes(b"old")
            return b""
        if output.name == "show-env.txt":
            return _payload(self.exported)
        # Discovery, compile and final share one test --no-run graph; only discovery is unverified.
        phase = None if output.name == "discovery.jsonl" else "verified-builder"
        assert environment.get("KAMERTON_RUST_SOURCE_PHASE") == phase
        assert environment["PATH"] == self.child["PATH"] and {"test", "--no-run"} <= set(command)
        if output.name == "compile.jsonl":
            self.alias.parent.mkdir(parents=True)
            self.binary.write_bytes(b"null" if self.fault == "null-binding" else self.encoded)
            self.alias.hardlink_to(self.binary)
            self.alias.with_name(self.alias.name + ".d").write_text("binary: source.rs\n")
            (self.alias.parent / "unprepared-metadata").write_bytes(b"existing debug file")
        if output.name == "final.jsonl" and self.fault == "not-fresh":
            self.message["fresh"] = False
        return b"\n".join(json.dumps(row).encode() for row in self.messages)

    def bind(self, *_args: object) -> tuple[rust_source_build.CompilerBinding, ...]:
        self.events.append("bind")
        if self.fault == "missing-binding":
            raise StopIteration("missing compiled engine")
        self.embedded.parent.mkdir()
        self.embedded.write_bytes(self.encoded)
        return (self.binding,)

    def collect(self, process: tuple[str, ...], **arguments: object) -> int:
        self.events.append("collect")
        assert process == self.argv and arguments["env"] == {
            **self.child,
            "KAMERTON_RUST_SOURCE_PHASE": "verified-builder",
        }
        if self.fault == "rebuild":
            self.binary.write_bytes(self.binary.read_bytes())
        elif self.fault == "new-executable":
            executable = self.alias.parent / "different-unit-hash"
            executable.write_bytes(b"different test executable")
            executable.chmod(0o755)
        elif self.fault == "removed-debug-file":
            (self.alias.parent / "unprepared-metadata").unlink()
        return 7 if self.fault == "test-failure" else 0


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("none", id="none"),
        pytest.param("missing-tool-pin", id="missing-tool-pin"),
        pytest.param("version", id="version"),
        pytest.param("undeclared-member", id="undeclared-workspace-member"),
        pytest.param("cleanup", id="cleanup"),
        pytest.param("missing-binding", id="missing-binding"),
        pytest.param("null-binding", id="null-binding"),
        pytest.param("rebuild", id="rebuild"),
        pytest.param("new-executable", id="new-executable"),
        pytest.param("removed-debug-file", id="removed-debug-file"),
        pytest.param("not-fresh", id="not-fresh"),
        pytest.param("test-failure", id="test-failure"),
    ],
)
def test_should_keep_preparation_and_collection_order_when_real_processes_are_substituted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    # Given: actual small output files, with only process execution and Git discovery substituted.
    control = _CollectorControl(tmp_path, fault)
    if fault == "undeclared-member":
        cast(list[dict[str, Any]], control.metadata["packages"]).append(
            {"id": "rogue", "name": "rogue", "targets": [{"name": "rogue", "kind": ["lib"]}]}
        )
        cast(list[str], control.metadata["workspace_members"]).append("rogue")
    events = control.events
    monkeypatch.setattr(build, "_capture", control.capture)
    monkeypatch.setattr(build, "_bindings", control.bind)
    monkeypatch.setattr(rust_source_build, "verify_final_inputs", lambda *_args: None)
    monkeypatch.setattr(
        rust_environment,
        "require_cargo_process_argv",
        lambda command, _host: command,
    )
    monkeypatch.setattr("kamerton_quality.execution_resources.run_forwarded", control.collect)
    # When: the complete production orchestration handles success or one concrete failure.
    if fault in {"none", "test-failure"}:
        assert build.run_collector(control.root, control.argv, control.activated) == (
            7 if fault == "test-failure" else 0
        )
        assert events == [
            "version.txt",
            "metadata.json",
            "clean.log",
            "show-env.txt",
            "discovery.jsonl",
            "bind",
            "compile.jsonl",
            "collect",
            "final.jsonl",
        ]
    else:
        expected = "cleanup scope differs" if fault == "undeclared-member" else None
        with pytest.raises(build.RustSourceBindingError, match=expected):
            build.run_collector(control.root, control.argv, control.activated)
        if fault in {"missing-tool-pin", "version", "cleanup", "missing-binding", "null-binding"}:
            assert "collect" not in events
        if fault in {"rebuild", "new-executable", "removed-debug-file"}:
            assert "final.jsonl" not in events
    # Then: cleanup precedes instrumentation and an actual test failure is never relabelled PASS.
    if fault == "missing-tool-pin":
        assert events == []
    else:
        assert events[0] == "version.txt"
