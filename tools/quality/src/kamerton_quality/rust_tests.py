"""Find Rust test files reached by registered Cargo test commands.

Known gaps not used in the tree today: ``#[ignore]`` tests, Cargo targets declaring
``required-features`` or ``harness = false``, and an inactive ``#[cfg(...)]`` test kept in
the same file as another active test executed by an unfiltered ``cargo test`` row.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from kamerton_build import shared_tools

from .coverage_execution.coverage_environment_hosts import selected_rust_tools
from .gate_registry import RegistryError
from .rust_source_scan import (
    RustTestFunction,
    TargetEnvironment,
    environment_for_target,
    eval_cfg,
    extract_test_functions,
    is_rust_test,
    walk_target_modules,
)

_CARGO_NO_ARG_FLAGS = frozenset({"--locked", "--offline", "--release", "--frozen"})
_CARGO_BOOL_FLAGS = {
    "--workspace": "workspace",
    "--all": "workspace",
    "--no-default-features": "no_default_features",
    "--all-targets": "all_targets",
    "--lib": "lib_only",
    "--tests": "tests_only",
    "--doc": "doc_only",
}
_CARGO_VALUE_FLAGS = frozenset(
    {"--manifest-path", "-p", "--package", "-F", "--features", "--bin", "--test", "--target"}
)
_HARNESS_SAFE_FLAGS = frozenset({"--exact", "--nocapture", "--show-output"})
_LIB_KINDS = frozenset({"lib", "rlib", "cdylib", "staticlib"})
_ALL_TARGET_KINDS = _LIB_KINDS | frozenset({"bin", "test", "example", "bench"})
_DEFAULT_TARGET_KINDS = _LIB_KINDS | frozenset({"bin", "test"})

_Execution = tuple[str, TargetEnvironment, tuple[str, ...], bool]


@dataclass(frozen=True, slots=True)
class _CargoTestRow:
    cargo_argv: tuple[str, ...]
    manifest: str
    workspace: bool
    packages: tuple[str, ...]
    features: frozenset[str]
    no_default_features: bool
    all_targets: bool
    lib_only: bool
    tests_only: bool
    doc_only: bool
    bins: tuple[str, ...]
    tests: tuple[str, ...]
    target_triple: str
    filters: tuple[str, ...]
    exact: bool


def _find_cargo_start(command: Sequence[str]) -> tuple[tuple[str, ...], list[str]] | None:
    for index, token in enumerate(command):
        if Path(token).name != "cargo":
            continue
        rest = list(command[index + 1 :])
        cargo_argv = [token]
        if rest and rest[0].startswith("+"):
            cargo_argv.append(rest.pop(0))
        if rest and rest[0] == "test":
            return tuple(cargo_argv), rest[1:]
    return None


def _parse_harness_args(harness_args: Sequence[str], command: Sequence[str]) -> bool:
    exact = False
    cursor = 0
    while cursor < len(harness_args):
        token = harness_args[cursor]
        if token == "--exact":
            exact = True
            cursor += 1
        elif token in _HARNESS_SAFE_FLAGS or token.startswith("--test-threads="):
            cursor += 1
        elif token == "--test-threads" and cursor + 1 < len(harness_args):
            cursor += 2
        else:
            raise RegistryError(
                f"Cannot trace Cargo test harness option {token!r}: {list(command)}"
            )
    return exact


def _store_cargo_option(token: str, value: str, state: dict[str, Any]) -> None:
    if token == "--manifest-path":
        state["manifest"] = value
    elif token in ("-p", "--package"):
        cast(list[str], state["packages"]).append(value)
    elif token in ("-F", "--features"):
        cast(set[str], state["features"]).update(
            part for part in re.split(r"[,\s]+", value) if part
        )
    elif token == "--bin":
        cast(list[str], state["bins"]).append(value)
    elif token == "--test":
        cast(list[str], state["tests"]).append(value)
    elif token == "--target":
        state["target_triple"] = value


def _consume_cargo_token(
    args: Sequence[str], cursor: int, state: dict[str, Any], command: Sequence[str]
) -> int:
    token = args[cursor]
    if token in _CARGO_NO_ARG_FLAGS:
        return cursor + 1
    if token in _CARGO_BOOL_FLAGS:
        state[_CARGO_BOOL_FLAGS[token]] = True
        return cursor + 1
    if token in _CARGO_VALUE_FLAGS:
        if cursor + 1 >= len(args):
            raise RegistryError(f"Missing argument for {token}: {list(command)}")
        _store_cargo_option(token, args[cursor + 1], state)
        return cursor + 2
    if token.startswith("-"):
        raise RegistryError(f"Cannot trace Cargo test option {token!r}: {list(command)}")
    cast(list[str], state["filters"]).append(token)
    return cursor + 1


def _parse_cargo_test(command: Sequence[str]) -> _CargoTestRow | None:
    found = _find_cargo_start(command)
    if found is None:
        return None
    cargo_argv, args = found
    state: dict[str, Any] = {
        "manifest": "Cargo.toml",
        "workspace": False,
        "packages": [],
        "features": set(),
        "no_default_features": False,
        "all_targets": False,
        "lib_only": False,
        "tests_only": False,
        "doc_only": False,
        "bins": [],
        "tests": [],
        "target_triple": "x86_64-unknown-linux-gnu",
        "filters": [],
        "exact": False,
    }
    cursor = 0
    while cursor < len(args):
        if args[cursor] == "--":
            state["exact"] = _parse_harness_args(args[cursor + 1 :], command)
            break
        cursor = _consume_cargo_token(args, cursor, state, command)
    return _CargoTestRow(
        cargo_argv=cargo_argv,
        manifest=cast(str, state["manifest"]),
        workspace=bool(state["workspace"]),
        packages=tuple(cast(list[str], state["packages"])),
        features=frozenset(cast(set[str], state["features"])),
        no_default_features=bool(state["no_default_features"]),
        all_targets=bool(state["all_targets"]),
        lib_only=bool(state["lib_only"]),
        tests_only=bool(state["tests_only"]),
        doc_only=bool(state["doc_only"]),
        bins=tuple(cast(list[str], state["bins"])),
        tests=tuple(cast(list[str], state["tests"])),
        target_triple=cast(str, state["target_triple"]),
        filters=tuple(cast(list[str], state["filters"])),
        exact=bool(state["exact"]),
    )


def _require_object(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RegistryError(f"Malformed Cargo metadata ({context}): expected JSON object")
    return cast(dict[str, Any], value)


def _require_str(mapping: dict[str, Any], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise RegistryError(f"Malformed Cargo metadata ({context}): missing string {key!r}")
    return value


def _require_str_list(mapping: dict[str, Any], key: str, context: str) -> list[str]:
    value = mapping.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise RegistryError(f"Malformed Cargo metadata ({context}): missing string list {key!r}")
    return cast(list[str], value)


def _require_object_list(mapping: dict[str, Any], key: str, context: str) -> list[dict[str, Any]]:
    value = mapping.get(key)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise RegistryError(f"Malformed Cargo metadata ({context}): missing object list {key!r}")
    return cast(list[dict[str, Any]], value)


def _cargo_command(
    root: Path, cargo_argv: tuple[str, ...]
) -> tuple[list[str], dict[str, str] | None]:
    """Resolve cargo from PATH, or from the staged Rust locator when PATH is closed."""
    if (
        not cargo_argv
        or Path(cargo_argv[0]).is_absolute()
        or shutil.which(cargo_argv[0]) is not None
    ):
        return list(cargo_argv), None
    rust = selected_rust_tools(root, fallback_root=shared_tools.CHECKOUT_ROOT)
    expected_channel = f"+{rust['channel']}"
    if cargo_argv[1:] not in ((), (expected_channel,)):
        requested = " ".join(cargo_argv[1:])
        raise RegistryError(
            f"staged Rust locator channel {rust['channel']!r} does not match "
            f"requested cargo arguments {requested!r}"
        )
    env = {
        **os.environ,
        "CARGO_HOME": rust["cargo_home"],
        "RUSTUP_HOME": rust["rustup_home"],
        "RUSTC": rust["rustc_executable"],
    }
    return [rust["cargo_executable"]], env


def _cargo_metadata(
    root: Path, cargo_argv: tuple[str, ...], manifest: str, *, no_deps: bool = True
) -> dict[str, Any]:
    prefix, env = _cargo_command(root, cargo_argv)
    argv = [*prefix, "metadata", "--manifest-path", manifest, "--format-version", "1"]
    argv.append("--no-deps" if no_deps else "--offline")
    completed = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True, check=True)
    document = _require_object(json.loads(completed.stdout), manifest)
    _require_object_list(document, "packages", manifest)
    return document


def _expand_package_features(package: dict[str, Any], row: _CargoTestRow) -> frozenset[str]:
    raw_features = package.get("features", {})
    if not isinstance(raw_features, dict) or not all(
        isinstance(key, str)
        and isinstance(items, list)
        and all(isinstance(item, str) for item in items)
        for key, items in raw_features.items()
    ):
        raise RegistryError(f"Malformed Cargo metadata ({row.manifest}): invalid 'features' map")
    declared = cast(dict[str, list[str]], raw_features)
    active = set(row.features)
    if not row.no_default_features and "default" in declared:
        active.add("default")
    queue = list(active)
    while queue:
        feature = queue.pop()
        for implied in declared.get(feature, ()):
            if implied in declared and implied not in active:
                active.add(implied)
                queue.append(implied)
    return frozenset(active)


def _selected_targets(package: dict[str, Any], row: _CargoTestRow) -> list[dict[str, Any]]:
    targets = _require_object_list(package, "targets", row.manifest)
    for target in targets:
        _require_str_list(target, "kind", row.manifest)
        _require_str(target, "name", row.manifest)
        _require_str(target, "src_path", row.manifest)
    if row.all_targets:
        return [target for target in targets if set(target["kind"]) & _ALL_TARGET_KINDS]
    if not (row.lib_only or row.tests_only or row.bins or row.tests):
        return [
            target
            for target in targets
            if (set(target["kind"]) & _DEFAULT_TARGET_KINDS) and bool(target.get("test", True))
        ]
    return [target for target in targets if _target_matches_selector(target, row)]


def _target_matches_selector(target: dict[str, Any], row: _CargoTestRow) -> bool:
    kinds = set(target["kind"])
    return bool(
        (row.lib_only and (kinds & _LIB_KINDS))
        or (row.tests_only and (kinds & _DEFAULT_TARGET_KINDS) and bool(target.get("test", True)))
        or ("bin" in kinds and target["name"] in row.bins)
        or ("test" in kinds and target["name"] in row.tests)
    )


def _select_packages(
    root: Path, row: _CargoTestRow, metadata: dict[str, Any], full_cache: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    packages = _require_object_list(metadata, "packages", row.manifest)
    for package in packages:
        _require_str(package, "id", row.manifest)
        _require_str(package, "name", row.manifest)
    if not row.packages:
        if row.workspace:
            return packages
        default_members = metadata.get("workspace_default_members")
        if (
            not isinstance(default_members, list)
            or not default_members
            or not all(isinstance(item, str) for item in default_members)
        ):
            raise RegistryError(
                f"Cargo metadata lacks workspace_default_members for {row.manifest}"
            )
        default_ids = set(default_members)
        return [package for package in packages if package["id"] in default_ids]
    by_name = {package["name"]: package for package in packages}
    selected: list[dict[str, Any]] = []
    for name in row.packages:
        if name in by_name:
            selected.append(by_name[name])
            continue
        _require_vendored_package(root, row, name, full_cache)
    return selected


def _require_vendored_package(
    root: Path, row: _CargoTestRow, name: str, full_cache: dict[str, dict[str, Any]]
) -> None:
    if row.manifest not in full_cache:
        full_cache[row.manifest] = _cargo_metadata(
            root, row.cargo_argv, row.manifest, no_deps=False
        )
    dep_packages = _require_object_list(full_cache[row.manifest], "packages", row.manifest)
    dep = next((pkg for pkg in dep_packages if pkg.get("name") == name), None)
    if dep is None:
        raise RegistryError(f"Unknown Cargo package {name!r} in {row.manifest}")
    manifest_path = _require_str(dep, "manifest_path", row.manifest)
    if not Path(manifest_path).resolve().is_relative_to(root / "vendor"):
        raise RegistryError(f"Non-workspace package {name!r} outside vendor/")


def _record_row_executions(
    root: Path,
    row: _CargoTestRow,
    metadata: dict[str, Any],
    full_cache: dict[str, dict[str, Any]],
    executions: dict[str, list[_Execution]],
) -> None:
    for package in _select_packages(root, row, metadata, full_cache):
        env = environment_for_target(_expand_package_features(package, row), row.target_triple)
        for target in _selected_targets(package, row):
            src_path = Path(target["src_path"]).resolve()
            if not src_path.is_relative_to(root):
                continue
            src_rel = src_path.relative_to(root).as_posix()
            if src_rel.startswith("vendor/"):
                continue
            for file_rel, prefixes in walk_target_modules(root, src_rel, env).items():
                for prefix in prefixes:
                    executions.setdefault(file_rel, []).append(
                        (prefix, env, row.filters, row.exact)
                    )


def _function_is_covered(function: RustTestFunction, executions: Sequence[_Execution]) -> bool:
    for file_prefix, environment, filters, exact in executions:
        if not all(eval_cfg(expr, environment) for expr in function.cfgs):
            continue
        if not filters:
            return True
        full_name = f"{file_prefix}::{function.full_name}" if file_prefix else function.full_name
        if _filter_matches(full_name, filters, exact=exact, is_rstest=function.is_rstest):
            return True
    return False


def _filter_matches(
    full_name: str, filters: Sequence[str], *, exact: bool, is_rstest: bool
) -> bool:
    if exact:
        return not is_rstest and any(full_name == pattern for pattern in filters)
    return any(pattern in full_name for pattern in filters)


def _has_active_unfiltered_test(
    functions: Sequence[RustTestFunction], file_executions: Sequence[_Execution]
) -> bool:
    for _prefix, environment, filters, _exact in file_executions:
        if filters:
            continue
        if any(all(eval_cfg(expr, environment) for expr in fn.cfgs) for fn in functions):
            return True
    return False


def _all_active_filtered_tests_covered(
    functions: Sequence[RustTestFunction], file_executions: Sequence[_Execution]
) -> bool:
    active = [
        fn
        for fn in functions
        if any(all(eval_cfg(expr, env) for expr in fn.cfgs) for _, env, _, _ in file_executions)
    ]
    return bool(active) and all(_function_is_covered(fn, file_executions) for fn in active)


def _file_is_covered(root: Path, name: str, file_executions: Sequence[_Execution]) -> bool:
    if not file_executions:
        return False
    functions = extract_test_functions(root, name)
    if not functions:
        return any(not filters for _, _, filters, _ in file_executions)
    if _has_active_unfiltered_test(functions, file_executions):
        return True
    return _all_active_filtered_tests_covered(functions, file_executions)


def unrun_rust(root: Path, files: Sequence[str], commands: Sequence[Sequence[str]]) -> list[str]:
    """Return tracked Rust test files not fully reached by registered Cargo test rows."""
    resolved_root = root.resolve()
    test_files = [name for name in files if is_rust_test(resolved_root, name)]
    rows = [parsed for command in commands if (parsed := _parse_cargo_test(command)) is not None]
    active_rows = [row for row in rows if not row.doc_only]
    if not test_files and not active_rows:
        return []
    meta_cache: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
    full_cache: dict[str, dict[str, Any]] = {}
    executions: dict[str, list[_Execution]] = {}
    for row in active_rows:
        cache_key = (row.cargo_argv, row.manifest)
        if cache_key not in meta_cache:
            meta_cache[cache_key] = _cargo_metadata(resolved_root, row.cargo_argv, row.manifest)
        _record_row_executions(resolved_root, row, meta_cache[cache_key], full_cache, executions)
    return sorted(
        name
        for name in test_files
        if not _file_is_covered(resolved_root, name, executions.get(name, ()))
    )
