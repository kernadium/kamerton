"""Fail-closed isolation guard for registered Rust release build and test recipes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

_VALUE_OPTIONS = frozenset(
    {
        "--manifest-path",
        "-p",
        "--package",
        "--features",
        "--target",
        "--target-dir",
        "--jobs",
        "-j",
        "--exclude",
        "--test",
        "--bin",
        "--example",
        "--bench",
    }
)
_BINARY_TARGET_FLAGS = frozenset(
    {
        "--all-targets",
        "--bins",
        "--bin",
        "--tests",
        "--test",
        "--examples",
        "--example",
        "--benches",
        "--bench",
    }
)
_FORBIDDEN_ENV_KEYS = frozenset({"CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_TARGET"})
_FORBIDDEN_PROFILE_FLAGS = frozenset({"-r", "--profile"})
_FORBIDDEN_OVERRIDE_FLAGS = frozenset({"--config", "-C"})
_TRACKED_SUBCOMMANDS = frozenset({"build", "test"})
_NON_BINARY_CARGO_SUBCOMMANDS = frozenset({"fmt", "clippy", "check", "doc"})
_SEPARATE_WASM_MANIFEST = "src/rust/wasm/Cargo.toml"


@dataclass(frozen=True, slots=True)
class _ParsedCargoCommand:
    label: str
    subcommand: str
    release: bool
    target_dir: str
    manifest_path: str
    target_triple: str | None
    builds_binaries: bool

    @property
    def release_output_dir(self) -> str:
        if self.target_triple:
            return PurePosixPath(self.target_dir, self.target_triple, "release").as_posix()
        return PurePosixPath(self.target_dir, "release").as_posix()


@dataclass(slots=True)
class _CargoOptionState:
    cli_dirs: list[str] = field(default_factory=list)
    manifests: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    release: bool = False
    has_lib: bool = False
    has_doc: bool = False
    has_binary_flag: bool = False

    def builds_binaries(self) -> bool:
        lib_only = self.has_lib and not self.has_doc and not self.has_binary_flag
        doc_only = self.has_doc and not self.has_lib and not self.has_binary_flag
        return not (lib_only or doc_only)


def _normalize_relative_path(raw: str, label: str, field_name: str) -> str:
    if not raw or any(character in raw for character in ("\0", "\n", "\r", "\\")):
        raise ValueError(f"{label}: invalid {field_name} path {raw!r}")
    parsed = PurePosixPath(raw)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise ValueError(f"{label}: {field_name} must be a relative path without '..': {raw!r}")
    normalized = parsed.as_posix()
    if normalized in {"", "."}:
        raise ValueError(f"{label}: {field_name} must name a concrete relative path: {raw!r}")
    return normalized


def _parse_env_target_dir(prefix: Sequence[str], label: str) -> str | None:
    if not prefix:
        return None
    if prefix[0] != "env":
        raise ValueError(f"{label}: unsupported wrapper before cargo: {prefix[0]!r}")
    env_dirs: list[str] = []
    for token in prefix[1:]:
        if "=" not in token:
            raise ValueError(f"{label}: unsupported env option before cargo: {token!r}")
        name, value = token.split("=", 1)
        upper = name.upper()
        if upper in _FORBIDDEN_ENV_KEYS:
            raise ValueError(f"{label}: forbidden Rust target override environment variable {name}")
        if upper == "CARGO_TARGET_DIR":
            if name != "CARGO_TARGET_DIR":
                raise ValueError(f"{label}: CARGO_TARGET_DIR must use exact uppercase spelling")
            env_dirs.append(_normalize_relative_path(value, label, "CARGO_TARGET_DIR"))
    if len(env_dirs) > 1:
        raise ValueError(f"{label}: ambiguous duplicate CARGO_TARGET_DIR assignments")
    return env_dirs[0] if env_dirs else None


def _record_value_option(state: _CargoOptionState, token: str, value: str, label: str) -> None:
    if token == "--target-dir":
        state.cli_dirs.append(_normalize_relative_path(value, label, "--target-dir"))
    elif token == "--manifest-path":
        state.manifests.append(_normalize_relative_path(value, label, "--manifest-path"))
    elif token == "--target":
        if (
            not value
            or "/" in value
            or "\\" in value
            or value in {".", "..", "host-tuple"}
            or value.endswith(".json")
        ):
            raise ValueError(f"{label}: invalid Cargo --target value {value!r}")
        state.targets.append(value)
    if token in _BINARY_TARGET_FLAGS:
        state.has_binary_flag = True


def _record_flag(state: _CargoOptionState, token: str) -> None:
    if token == "--release":
        state.release = True
    elif token == "--lib":
        state.has_lib = True
    elif token == "--doc":
        state.has_doc = True
    elif token in _BINARY_TARGET_FLAGS:
        state.has_binary_flag = True


def _parse_cargo_arguments(args: Sequence[str], label: str) -> _CargoOptionState:
    state = _CargoOptionState()
    index = 0
    while index < len(args):
        token = args[index]
        if token in _FORBIDDEN_PROFILE_FLAGS or (
            token.startswith("-")
            and not token.startswith("--")
            and token not in _VALUE_OPTIONS
            and "r" in token[1:]
        ):
            raise ValueError(f"{label}: forbidden Cargo profile flag {token}; use --release")
        if token in _FORBIDDEN_OVERRIDE_FLAGS:
            raise ValueError(f"{label}: forbidden Cargo override option {token}")
        if token.startswith("--") and "=" in token:
            raise ValueError(
                f"{label}: unsupported '--option=value' Cargo argument {token!r}; use separate args"
            )
        if token in _VALUE_OPTIONS:
            if index + 1 >= len(args):
                raise ValueError(f"{label}: missing value for Cargo option {token}")
            _record_value_option(state, token, args[index + 1], label)
            index += 2
            continue
        _record_flag(state, token)
        index += 1
    return state


def _find_cargo_index(command: Sequence[str]) -> int | None:
    for index, token in enumerate(command):
        if token == "cargo" or ("/" in token and PurePosixPath(token).name == "cargo"):
            return index
    return None


def _cargo_subcommand_and_args(
    command: Sequence[str],
    cargo_index: int,
    label: str,
) -> tuple[str, list[str]] | None:
    remainder = list(command[cargo_index + 1 :])
    if remainder and remainder[0].startswith("+"):
        remainder = remainder[1:]
    if not remainder:
        raise ValueError(f"{label}: registered Cargo command lacks a subcommand")
    if remainder[0].startswith("-"):
        raise ValueError(f"{label}: unsupported Cargo options before subcommand: {remainder[0]!r}")
    subcommand = remainder[0]
    if subcommand in _NON_BINARY_CARGO_SUBCOMMANDS:
        return None
    if subcommand not in _TRACKED_SUBCOMMANDS:
        raise ValueError(
            f"{label}: unsupported Cargo subcommand {subcommand!r}; "
            "allowed subcommands are build, test, fmt, clippy, check, doc"
        )
    cargo_args = remainder[1:]
    if "--" in cargo_args:
        cargo_args = cargo_args[: cargo_args.index("--")]
    return subcommand, cargo_args


def _parse_cargo_command(command: Sequence[str], label: str) -> _ParsedCargoCommand | None:
    cargo_index = _find_cargo_index(command)
    if cargo_index is None:
        return None
    env_dir = _parse_env_target_dir(command[:cargo_index], label)
    subcommand_and_args = _cargo_subcommand_and_args(command, cargo_index, label)
    if subcommand_and_args is None:
        return None
    subcommand, cargo_args = subcommand_and_args
    state = _parse_cargo_arguments(cargo_args, label)
    if len(state.cli_dirs) > 1 or (env_dir is not None and state.cli_dirs):
        raise ValueError(f"{label}: conflicting or duplicate Cargo target directory overrides")
    target_dir = state.cli_dirs[0] if state.cli_dirs else env_dir
    if target_dir is None:
        raise ValueError(f"{label}: registered Cargo {subcommand} command lacks a target directory")
    if len(state.manifests) > 1:
        raise ValueError(f"{label}: duplicate --manifest-path option")
    if len(state.targets) > 1:
        raise ValueError(f"{label}: duplicate --target option")
    return _ParsedCargoCommand(
        label=label,
        subcommand=subcommand,
        release=state.release,
        target_dir=target_dir,
        manifest_path=state.manifests[0] if state.manifests else "Cargo.toml",
        target_triple=state.targets[0] if state.targets else None,
        builds_binaries=state.builds_binaries(),
    )


def _component_gate_scopes(
    component: Mapping[str, Any],
) -> tuple[tuple[str, Mapping[str, Any]], ...]:
    scopes: list[tuple[str, Mapping[str, Any]]] = []
    for name in ("gates", "pre_push_gates"):
        section = component.get(name)
        if isinstance(section, Mapping):
            scopes.append((name, section))
    development = component.get("development")
    standalone = (
        development.get("standalone_cpu_gates") if isinstance(development, Mapping) else None
    )
    if isinstance(standalone, Mapping):
        scopes.append(("standalone_cpu_gates", standalone))
    return tuple(scopes)


def _iter_registered_commands(
    components: Sequence[Mapping[str, Any]],
) -> Iterator[tuple[str, str, Sequence[str]]]:
    for component in components:
        component_id = str(component.get("component_id", "<unknown>"))
        for scope_name, scope in _component_gate_scopes(component):
            for gate_name, commands in scope.items():
                if not isinstance(commands, Sequence) or isinstance(commands, (str, bytes)):
                    continue
                for index, command in enumerate(commands):
                    if isinstance(command, Sequence) and not isinstance(command, (str, bytes)):
                        label = f"{component_id}.{scope_name}.{gate_name}[{index}]"
                        yield label, gate_name, command


def _collect_release_commands(
    components: Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, list[_ParsedCargoCommand]], list[_ParsedCargoCommand]]:
    errors: list[str] = []
    release_builds: dict[str, list[_ParsedCargoCommand]] = {}
    release_tests: list[_ParsedCargoCommand] = []
    for label, gate_name, command in _iter_registered_commands(components):
        try:
            parsed = _parse_cargo_command(command, label)
        except ValueError as error:
            errors.append(str(error))
            continue
        if parsed is None:
            continue
        if parsed.subcommand == "build" and gate_name != "build":
            errors.append(f"{parsed.label}: Cargo build command is not allowed in {gate_name} gate")
        elif parsed.subcommand == "test" and gate_name == "build":
            errors.append(f"{parsed.label}: Cargo test command is not allowed in build gate")
        elif parsed.release and parsed.subcommand == "build":
            release_builds.setdefault(parsed.release_output_dir, []).append(parsed)
        elif parsed.release and parsed.builds_binaries:
            release_tests.append(parsed)
    return errors, release_builds, release_tests


def rust_release_test_isolation_errors(components: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return every syntax or shipping-target isolation violation across registered Rust recipes."""
    errors, release_builds, release_tests = _collect_release_commands(components)
    for test_command in release_tests:
        colliding = release_builds.get(test_command.release_output_dir)
        if not colliding:
            continue
        # src/rust/wasm/Cargo.toml is a standalone non-workspace crate (not a member of
        # src/rust/Cargo.toml); its host release tests compile only kamerton-wasm and
        # kamerton-memory and cannot overwrite shipping engine binaries from src/rust/Cargo.toml.
        if test_command.manifest_path == _SEPARATE_WASM_MANIFEST and all(
            build.manifest_path != _SEPARATE_WASM_MANIFEST for build in colliding
        ):
            continue
        owners = ", ".join(build.label for build in colliding)
        errors.append(
            f"{test_command.label}: release binary-building test collides with shipping "
            f"build(s) [{owners}] on release_output_dir={test_command.release_output_dir!r} "
            f"(target_dir={test_command.target_dir!r}, manifest={test_command.manifest_path!r}, "
            f"target={test_command.target_triple!r})"
        )
    return errors


def validate_rust_release_test_isolation(
    components: Sequence[Mapping[str, Any]],
    *,
    error_type: Callable[[str], Exception] = ValueError,
) -> None:
    """Fail closed if any registered Rust release test shares a shipping build target directory."""
    errors = rust_release_test_isolation_errors(components)
    if errors:
        raise error_type("; ".join(errors))
