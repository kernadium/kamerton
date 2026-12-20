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
from .rust_source_recipes import (
    STANDALONE_CPU_FLAG,
    CargoRecipe,
    bound_build_argv,
    compiler_command,
    load_recipe,
    metadata_command,
    metadata_manifest,
)

_SOURCE_PHASE = "KAMERTON_RUST_SOURCE_PHASE"
_BASE_ARG_COUNT = 3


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


def _execute(
    root: Path, command: list[str], path: Path, engine: str, *, standalone_cpu: bool = False
) -> tuple[int, bytes]:
    native = rust_native_inputs.registered_native_inputs(
        root,
        os.environ,
        selected_engines=frozenset({engine}),
        standalone_cpu_engines=frozenset({engine}) if standalone_cpu else frozenset(),
    )
    with path.open("xb") as output:
        code = command_runner.run_command(
            root, command, output=output, inputs={**native, _SOURCE_PHASE: "verified-builder"}
        )
    return int(code), path.read_bytes()


def _captured(
    root: Path, command: list[str], path: Path, engine: str, *, standalone_cpu: bool = False
) -> bytes:
    code, payload = _execute(root, command, path, engine, standalone_cpu=standalone_cpu)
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


def _shared_sibling_bindings(
    root: Path,
    engine: str,
    recipe: CargoRecipe,
    discovery: CompilerDiscovery,
) -> tuple[CompilerBinding, ...]:
    if recipe.gate != "build" or recipe.standalone_cpu:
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


def _discover(root: Path, engine: str, recipe: CargoRecipe, attempt: Path) -> CompilerBinding:
    # This initial tree is an anchor only. Test inputs are not claimed before compiler discovery.
    anchor = verified_input_tree(root, recipe.anchor)
    metadata = json.loads(
        _captured(
            root,
            metadata_command(
                recipe.command, metadata_manifest(recipe.command, recipe.crate["manifest_path"])
            ),
            attempt / "metadata.json",
            engine,
            standalone_cpu=recipe.standalone_cpu,
        )
    )
    check = compiler_command(recipe.command, recipe.gate)
    check[check.index(recipe.gate)] = "check"
    check.append("--message-format=json")
    messages = cargo_messages(
        _captured(
            root, check, attempt / "check.jsonl", engine, standalone_cpu=recipe.standalone_cpu
        )
    )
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
    binding: CompilerBinding, recipe: CargoRecipe, index: int, messages: list[dict[str, Any]]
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
    # Each registered shipping target retains its own identity; standalone CPU stays separate.
    receipt_prefix = "standalone-cpu-build" if recipe.standalone_cpu else "build"
    target = binding.attempt.parent / f"{receipt_prefix}-{index}-compiler-inputs.json"
    if target.is_symlink():
        raise SourceInputError("Rust compiler receipt destination is a symlink")
    target.write_bytes(payload)


@dataclass(frozen=True)
class _BuildOptions:
    gate: str = "build"
    test_filter: str | None = None
    standalone_cpu: bool = False


def _run_build(
    root: Path,
    engine: str,
    index: int,
    recipe: CargoRecipe,
    options: _BuildOptions,
) -> int:
    directory = root / "build/rust-source" / engine
    directory.mkdir(parents=True, exist_ok=True)
    prefix = (
        f"standalone-cpu-{options.gate}-{index}-"
        if options.standalone_cpu
        else f"{options.gate}-{index}-"
    )
    attempt = Path(tempfile.mkdtemp(prefix=prefix, dir=directory))
    binding = _discover(root, engine, recipe, attempt)
    final = compiler_command(recipe.command, options.gate)
    if options.gate == "test":
        final.append("--no-run")
    final.append("--message-format=json")
    compile_payload = _captured(
        root, final, attempt / "compile.jsonl", engine, standalone_cpu=options.standalone_cpu
    )
    messages = cargo_messages(compile_payload)
    verify_final_inputs(binding, messages)
    (attempt / "source-binding.json").write_bytes(binding.encoded)
    print(f"Rust configured source tree {binding.source.tree}; retained {attempt}", file=sys.stderr)
    if options.gate == "build":
        _retain_build_inputs(binding, recipe, index, messages)
        return 0
    command = list(recipe.command)
    if options.test_filter is not None:
        if re.fullmatch(r"[A-Za-z0-9_:]+", options.test_filter) is None or "--" in command:
            raise SourceInputError("unsupported focused test selection")
        command.append(options.test_filter)
    marker = command.index("--") if "--" in command else len(command)
    command.insert(marker, "--message-format=json")
    code, payload = _execute(
        root, command, attempt / "tests.log", engine, standalone_cpu=options.standalone_cpu
    )
    prefix_bytes = _compile_prefix(payload)
    verify_final_inputs(binding, cargo_messages(prefix_bytes))
    _report_test_output(payload[len(prefix_bytes) :])
    return code


def build(
    root: Path,
    engine: str,
    index: int,
    *,
    gate: str = "build",
    test_filter: str | None = None,
) -> int:
    """Check configured inputs, compile once, then run the requested existing test route."""
    recipe = load_recipe(root, engine, gate, index)
    return _run_build(root, engine, index, recipe, _BuildOptions(gate, test_filter))


def build_standalone_cpu(
    root: Path,
    engine: str,
    index: int,
    *,
    gate: str = "build",
    test_filter: str | None = None,
) -> int:
    """Check authenticated standalone CPU inputs, compile once, and retain a separate receipt."""
    recipe = load_recipe(root, engine, gate, index, standalone_cpu=True)
    return _run_build(
        root, engine, index, recipe, _BuildOptions(gate, test_filter, standalone_cpu=True)
    )


def _parse_cli_arguments(argv: list[str]) -> tuple[str, str, int, str | None, bool]:
    if len(argv) < _BASE_ARG_COUNT:
        raise SourceInputError("missing engine, gate, or index argument")
    engine, gate, index = argv[0], argv[1], int(argv[2])
    rest = argv[_BASE_ARG_COUNT:]
    standalone_cpu = STANDALONE_CPU_FLAG in rest
    extras = [item for item in rest if item != STANDALONE_CPU_FLAG]
    if len(extras) > 1 or any(item.startswith("-") for item in extras):
        raise SourceInputError("unsupported rust_source_build CLI options")
    return engine, gate, index, (extras[0] if extras else None), standalone_cpu


def _report_test_output(output: bytes) -> None:
    """The test binaries' own lines, after Cargo's compile stream, go to this command's stdout.

    The whole stream stays in the attempt's tests.log; the command log then carries every test name
    and result too, a failing test's included.
    """
    sys.stdout.flush()
    sys.stdout.buffer.write(output.lstrip(b"\n"))
    sys.stdout.buffer.flush()


__all__ = [
    "CompilerBinding",
    "CompilerDiscovery",
    "bind_discovered_inputs",
    "bound_build_argv",
    "build",
    "build_standalone_cpu",
    "metadata_command",
    "verify_final_inputs",
]


if __name__ == "__main__":
    try:
        cli_engine, cli_gate, cli_index, cli_filter, cli_standalone = _parse_cli_arguments(
            sys.argv[1:]
        )
        runner = build_standalone_cpu if cli_standalone else build
        result = runner(
            Path.cwd().resolve(strict=True),
            cli_engine,
            cli_index,
            gate=cli_gate,
            test_filter=cli_filter,
        )
    except (SourceInputError, OSError, ValueError, KeyError, IndexError, StopIteration) as error:
        print(f"Rust configured source refused: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    raise SystemExit(result)
