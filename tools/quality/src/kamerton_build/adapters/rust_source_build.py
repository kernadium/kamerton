"""Bind existing Cargo build/test recipes to their actual compiler inputs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kamerton_smoke.rust_source_inputs import RECEIPT_SCHEMA, receipt_paths
from kamerton_smoke.source_inputs import (
    SourceInputError,
    SourceInputTree,
    project_consumed_versions,
    verified_input_tree,
)

from .. import command_runner
from . import rust_native_inputs
from .rust_source_inputs import (
    cargo_messages,
    compiler_input_evidence,
    compiler_input_paths,
    compiler_read_paths,
)

_SOURCE_PHASE = "KAMERTON_RUST_SOURCE_PHASE"
_FILTERED_ARG_COUNT = 5
_VALUE_OPTIONS = frozenset(
    {
        "--manifest-path",
        "-p",
        "--package",
        "--features",
        "--target",
        "--target-dir",
        "--profile",
        "--config",
        "--jobs",
        "-j",
        "--exclude",
        "--test",
        "--bin",
        "--example",
        "--bench",
    }
)


@dataclass(frozen=True)
class _Recipe:
    command: list[str]
    declaration: dict[str, Any]
    anchor: tuple[str, ...]
    crate: dict[str, Any]
    gate: str


@dataclass(frozen=True)
class CompilerDiscovery:
    metadata: dict[str, Any]
    messages: list[dict[str, Any]]
    attempt: Path
    commit: str
    configuration_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompilerBinding:
    root: Path
    engine: str
    metadata: dict[str, Any]
    paths: tuple[str, ...]
    source: SourceInputTree
    attempt: Path
    package: str
    embedded: Path
    encoded: bytes
    configuration_paths: tuple[str, ...] = ()
    siblings: tuple[CompilerBinding, ...] = ()


def _registered_gate_commands(row: dict[str, Any], gate: str) -> list[list[str]]:
    commands = list(row["gates"][gate])
    pre_push = row.get("pre_push_gates")
    if isinstance(pre_push, dict):
        commands.extend(pre_push.get(gate, ()))
    return commands


def bound_build_argv(
    root: Path, engine: str, command: list[str], *, gate: str = "build"
) -> list[str]:
    """Wrap exact engine recipes; doc/vendor-only tests do not produce engine records."""
    if not engine.startswith("rust_") or "cargo" not in command or gate not in {"build", "test"}:
        return command
    if "--doc" in command or ("--lib" in command and "--all-targets" not in command):
        return command
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    rows = [row for row in registry["components"] if row["component_id"] == engine]
    commands = _registered_gate_commands(rows[0], gate) if len(rows) == 1 else []
    if len(rows) != 1 or command not in commands:
        raise SourceInputError("Rust source binding requires an exact registered Cargo recipe")
    layout = json.loads((root / "spec/rust-package-layout.json").read_bytes())
    crate = next(row for row in layout["crates"] if row["owner"] == "engine:" + engine)
    packages = [command[index + 1] for index, word in enumerate(command) if word == "-p"]
    if crate["crate_name"] not in packages:
        return command
    index = commands.index(command)
    return [
        "/usr/bin/env",
        "PYTHONPATH=canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src",
        "PYTHONDONTWRITEBYTECODE=1",
        sys.executable,
        "-m",
        "kamerton_build.adapters.rust_source_build",
        engine,
        gate,
        str(index),
    ]


def _cargo_option(command: list[str], key: str) -> str:
    if command.count(key) != 1 or command.index(key) + 1 == len(command):
        raise SourceInputError("registered Cargo option is absent or ambiguous")
    return command[command.index(key) + 1]


def metadata_command(command: list[str], manifest: str) -> list[str]:
    """Retain the selected Cargo compiler flags, platform and feature resolution."""
    cargo = command.index("cargo")
    prefix = command[: cargo + 2]
    if "--target-dir" in command:
        directory = _cargo_option(command, "--target-dir")
        environment = [word for word in command[:cargo] if not word.startswith("CARGO_TARGET_DIR=")]
        if not environment:
            environment = ["env"]
        prefix = [*environment, "CARGO_TARGET_DIR=" + directory, *command[cargo : cargo + 2]]
    result = [
        *prefix,
        "metadata",
        "--manifest-path",
        manifest,
        "--format-version",
        "1",
        "--locked",
        "--offline",
        "--filter-platform",
        _cargo_option(command, "--target"),
    ]
    result.extend(
        option for option in ("--no-default-features", "--all-features") if option in command
    )
    if "--features" in command:
        result.extend(("--features", _cargo_option(command, "--features")))
    return result


def _compiler_command(command: list[str], gate: str) -> list[str]:
    """Remove only test runtime filtering/harness arguments, never compilation selections."""
    start = command.index("cargo") + 3
    result = list(command[:start])
    expect_value = False
    for word in command[start:]:
        if word == "--":
            break
        if expect_value:
            result.append(word)
            expect_value = False
        elif word in _VALUE_OPTIONS:
            result.append(word)
            expect_value = True
        elif word.startswith("-"):
            result.append(word)
        elif gate != "test":
            raise SourceInputError("unsupported positional Cargo compilation argument")
        elif re.fullmatch(r"[A-Za-z0-9_:]+", word) is None:
            raise SourceInputError("unsupported test runtime filter")
    if expect_value:
        raise SourceInputError("Cargo compilation option has no value")
    return result


def _execute(root: Path, command: list[str], path: Path, engine: str) -> tuple[int, bytes]:
    native = rust_native_inputs.registered_native_inputs(
        root, os.environ, selected_engines=frozenset({engine})
    )
    with path.open("xb") as output:
        code = command_runner.run_command(
            root, command, output=output, inputs={**native, _SOURCE_PHASE: "verified-builder"}
        )
    return int(code), path.read_bytes()


def _captured(root: Path, command: list[str], path: Path, engine: str) -> bytes:
    code, payload = _execute(root, command, path, engine)
    if code:
        raise SourceInputError(f"configured Cargo command failed ({code}); retained {path}")
    return payload


def _build_output(messages: list[dict[str, Any]], package: str) -> Path:
    matches = [
        Path(row["out_dir"]) / "source-binding.json"
        for row in messages
        if row["reason"] == "build-script-executed" and row["package_id"] == package
    ]
    if len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file():
        raise SourceInputError("engine has no unique regular current source-binding build output")
    return matches[0]


def _recipe(root: Path, engine: str, gate: str, index: int) -> _Recipe:
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    row = next(row for row in registry["components"] if row["component_id"] == engine)
    commands = _registered_gate_commands(row, gate) if gate in {"build", "test"} else []
    if gate not in {"build", "test"} or index < 0 or index >= len(commands):
        raise SourceInputError("unsupported registered Cargo recipe selection")
    command = commands[index]
    if "--locked" not in command or "--offline" not in command or gate not in command:
        raise SourceInputError("registered Cargo recipe changed its closed offline shape")
    layout = json.loads((root / "spec/rust-package-layout.json").read_bytes())
    declaration = layout["consumed_inputs"][engine]
    if gate == "build":
        configured = layout["configured_inputs"][engine][index]
        if configured["argv"] != command:
            raise SourceInputError("configured Cargo declaration differs from registered argv")
    crate = next(crate for crate in layout["crates"] if crate["owner"] == "engine:" + engine)
    # These actual recipe reads establish the producing commit, not the compiler closure.
    anchor = tuple(
        sorted(
            {
                crate["manifest_path"],
                "spec/quality-gates.json",
                "spec/rust-package-layout.json",
                declaration["versions_path"],
            },
            key=lambda value: value.encode("utf-8"),
        )
    )
    return _Recipe(command, declaration, anchor, crate, gate)


def _metadata_manifest(command: list[str], crate_manifest: str) -> str:
    if "--features" in command and "/" in _cargo_option(command, "--features"):
        return _cargo_option(command, "--manifest-path")
    return crate_manifest


def _shared_sibling_bindings(
    root: Path,
    engine: str,
    recipe: _Recipe,
    discovery: CompilerDiscovery,
) -> tuple[CompilerBinding, ...]:
    if recipe.gate != "build":
        return ()
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    layout = json.loads((root / "spec/rust-package-layout.json").read_bytes())
    packages = {
        recipe.command[index + 1]
        for index, word in enumerate(recipe.command)
        if word == "-p" and index + 1 < len(recipe.command)
    }
    siblings: list[CompilerBinding] = []
    for crate in layout["crates"]:
        owner = crate.get("owner", "")
        if not owner.startswith("engine:"):
            continue
        sibling = owner.removeprefix("engine:")
        if sibling == engine or crate["crate_name"] not in packages:
            continue
        rows = [row for row in registry["components"] if row["component_id"] == sibling]
        configured = layout.get("configured_inputs", {}).get(sibling, ())
        if (
            len(rows) != 1
            or not configured
            or rows[0]["gates"]["build"][0] != recipe.command
            or configured[0]["argv"] != recipe.command
        ):
            continue
        sibling_attempt = discovery.attempt / sibling
        sibling_attempt.mkdir()
        siblings.append(
            bind_discovered_inputs(
                root,
                sibling,
                layout["consumed_inputs"][sibling],
                crate,
                CompilerDiscovery(
                    discovery.metadata,
                    discovery.messages,
                    sibling_attempt,
                    discovery.commit,
                    discovery.configuration_paths,
                ),
            )
        )
    return tuple(siblings)


def _discover(root: Path, engine: str, recipe: _Recipe, attempt: Path) -> CompilerBinding:
    # This initial tree is an anchor only. Test inputs are not claimed before compiler discovery.
    anchor = verified_input_tree(root, recipe.anchor)
    metadata = json.loads(
        _captured(
            root,
            metadata_command(
                recipe.command, _metadata_manifest(recipe.command, recipe.crate["manifest_path"])
            ),
            attempt / "metadata.json",
            engine,
        )
    )
    check = _compiler_command(recipe.command, recipe.gate)
    check[check.index(recipe.gate)] = "check"
    check.append("--message-format=json")
    messages = cargo_messages(_captured(root, check, attempt / "check.jsonl", engine))
    discovery = CompilerDiscovery(metadata, messages, attempt, anchor.commit)
    primary = bind_discovered_inputs(root, engine, recipe.declaration, recipe.crate, discovery)
    siblings = _shared_sibling_bindings(root, engine, recipe, discovery)
    if not siblings:
        return primary
    return CompilerBinding(
        primary.root,
        primary.engine,
        primary.metadata,
        primary.paths,
        primary.source,
        primary.attempt,
        primary.package,
        primary.embedded,
        primary.encoded,
        primary.configuration_paths,
        siblings,
    )


def bind_discovered_inputs(
    root: Path,
    engine: str,
    declaration: dict[str, Any],
    crate: dict[str, Any],
    discovery: CompilerDiscovery,
) -> CompilerBinding:
    """Embed a verified compiler discovery, including an instrumented coverage recipe."""
    metadata, messages, attempt = discovery.metadata, discovery.messages, discovery.attempt
    paths = compiler_input_paths(
        root, metadata, messages, configuration_paths=discovery.configuration_paths
    )
    (attempt / "actual-input-paths.json").write_text(json.dumps(list(paths)), encoding="utf-8")
    source = verified_input_tree(root, paths, revision=discovery.commit)
    versions = project_consumed_versions(
        root,
        paths,
        declaration,
        source_tree=source.tree,
    )
    projection = {
        "source_commit": None,
        "source_tree": source.tree,
        "source_object_format": source.object_format,
        "source_input_paths": list(paths),
        **versions,
    }
    encoded = json.dumps(projection, separators=(",", ":"), sort_keys=True).encode("utf-8")
    package = next(row["id"] for row in metadata["packages"] if row["name"] == crate["crate_name"])
    embedded = _build_output(messages, package)
    if not embedded.is_file() or embedded.read_bytes() != encoded:
        embedded.write_bytes(encoded)
    return CompilerBinding(
        root,
        engine,
        metadata,
        paths,
        source,
        attempt,
        package,
        embedded,
        encoded,
        discovery.configuration_paths,
    )


def verify_final_inputs(binding: CompilerBinding, messages: list[dict[str, Any]]) -> None:
    if (
        _build_output(messages, binding.package) != binding.embedded
        or binding.embedded.read_bytes() != binding.encoded
    ):
        raise SourceInputError(
            "ordinary Cargo compile did not consume its verified embedded output"
        )
    if (
        compiler_input_paths(
            binding.root,
            binding.metadata,
            messages,
            configuration_paths=binding.configuration_paths,
        )
        != binding.paths
    ):
        raise SourceInputError("ordinary compile inputs differ from metadata-only discovery")
    if not set(compiler_read_paths(binding.root, binding.metadata, messages)).issubset(
        binding.paths
    ):
        raise SourceInputError("final own compiler dep-info is outside the verified projection")
    if (
        verified_input_tree(binding.root, binding.paths, revision=binding.source.commit).tree
        != binding.source.tree
    ):
        raise SourceInputError("source changed during final Cargo compilation")
    for sibling in binding.siblings:
        verify_final_inputs(sibling, messages)


def _compile_prefix(payload: bytes) -> bytes:
    """Stop Cargo's machine stream before test-harness stdout, which is not compiler proof."""
    lines = []
    for line in payload.splitlines():
        value = json.loads(line)
        lines.append(line)
        if value == {"reason": "build-finished", "success": True}:
            return b"\n".join(lines)
    raise SourceInputError("test invocation omitted its successful Cargo compile prefix")


def _retain_build_inputs(
    binding: CompilerBinding, recipe: _Recipe, index: int, messages: list[dict[str, Any]]
) -> None:
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "engine_id": binding.engine,
        "build_index": index,
        "argv": recipe.command,
        "source_tree": binding.source.tree,
        **compiler_input_evidence(
            binding.root,
            binding.metadata,
            messages,
            configuration_paths=binding.configuration_paths,
        ),
        "files": {
            path: {
                "byte_count": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            for path in binding.paths
            for payload in ((binding.root / path).read_bytes(),)
        },
    }
    if receipt_paths(receipt, root=binding.root) != binding.paths:
        raise SourceInputError("retained compiler evidence differs from embedded source inputs")
    payload = json.dumps(receipt, separators=(",", ":"), sort_keys=True).encode("utf-8")
    (binding.attempt / "compiler-inputs.json").write_bytes(payload)
    # Each registered shipping target retains its own identity; WASM is never relabelled native.
    target = binding.attempt.parent / f"build-{index}-compiler-inputs.json"
    if target.is_symlink():
        raise SourceInputError("Rust compiler receipt destination is a symlink")
    target.write_bytes(payload)


def build(
    root: Path,
    engine: str,
    index: int,
    *,
    gate: str = "build",
    test_filter: str | None = None,
) -> int:
    """Check configured inputs, compile once, then run the requested existing test route."""
    recipe = _recipe(root, engine, gate, index)
    directory = root / "build/rust-source" / engine
    directory.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=f"{gate}-{index}-", dir=directory))
    binding = _discover(root, engine, recipe, attempt)
    final = _compiler_command(recipe.command, gate)
    if gate == "test":
        final.append("--no-run")
    final.append("--message-format=json")
    messages = cargo_messages(_captured(root, final, attempt / "compile.jsonl", engine))
    verify_final_inputs(binding, messages)
    (attempt / "source-binding.json").write_bytes(binding.encoded)
    print(f"Rust configured source tree {binding.source.tree}; retained {attempt}", file=sys.stderr)
    if gate == "build":
        _retain_build_inputs(binding, recipe, index, messages)
        return 0
    command = list(recipe.command)
    if test_filter is not None:
        if re.fullmatch(r"[A-Za-z0-9_:]+", test_filter) is None or "--" in command:
            raise SourceInputError("unsupported focused test selection")
        command.append(test_filter)
    marker = command.index("--") if "--" in command else len(command)
    command.insert(marker, "--message-format=json")
    code, payload = _execute(root, command, attempt / "tests.log", engine)
    prefix = _compile_prefix(payload)
    verify_final_inputs(binding, cargo_messages(prefix))
    _report_test_output(payload[len(prefix) :])
    return code


def _report_test_output(output: bytes) -> None:
    """The test binaries' own lines, after Cargo's compile stream, go to this command's stdout.

    The whole stream stays in the attempt's tests.log; the command log then carries every test name
    and result too, a failing test's included.
    """
    sys.stdout.flush()
    sys.stdout.buffer.write(output.lstrip(b"\n"))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    try:
        result = build(
            Path.cwd().resolve(strict=True),
            sys.argv[1],
            int(sys.argv[3]),
            gate=sys.argv[2],
            test_filter=sys.argv[4] if len(sys.argv) == _FILTERED_ARG_COUNT else None,
        )
    except (SourceInputError, OSError, ValueError, KeyError, IndexError, StopIteration) as error:
        print(f"Rust configured source refused: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    raise SystemExit(result)
