"""Closed .NET child environment and one-host activation for COV-001."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_build.process_environment import DOTNET_PACKAGES, optional_answers_root

from ..coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from . import coverage_environment_hosts as _coverage_environment_hosts

_CACHE_PRIME_ARGV = (
    "dotnet",
    "restore",
    "src/dotnet/Kamerton.slnx",
    "--locked-mode",
    "--no-http-cache",
    "--disable-build-servers",
    "--source",
    "https://api.nuget.org/v3/index.json",
    "--no-logo",
)
_QUERY_ARGV = ("dotnet", "nuget", "locals", "global-packages", "--list")
_QUERY_ID = "dotnet_global_packages_query"
_ROOT_PATHS = {
    "DOTNET_CLI_HOME": "build/coverage/dotnet/home",
    "PATH": "build/coverage/path",
    "TMPDIR": "build/coverage/tmp",
}
PYTHON_TRITON_CHILD_ID = "python_triton_coverage_child"
_TRITON_CACHE_ROOT = "build/coverage/python_triton/triton-cache"
_EXACT_SEEDS = frozenset(
    name.casefold()
    for name in (
        "DirectoryBuildPropsPath",
        "DirectoryBuildTargetsPath",
        "CustomBeforeMicrosoftCommonProps",
        "CustomAfterMicrosoftCommonProps",
        "CustomBeforeMicrosoftCommonTargets",
        "CustomAfterMicrosoftCommonTargets",
        "MSBuildSDKsPath",
        "MSBuildExtensionsPath",
        "MSBuildExtensionsPath32",
        "MSBuildExtensionsPath64",
        "DOTNET_ROOT",
        "DOTNET_ROOT_X64",
        "DOTNET_ROOT_X86",
        "DOTNET_HOST_PATH",
        "DOTNET_ROLL_FORWARD",
        "DOTNET_MULTILEVEL_LOOKUP",
        "TESTCASEFILTER",
    )
)
_PREFIXES = ("msbuild", "vstest_", "coverlet_")
_PROPS_SEEDS = frozenset(
    name.casefold()
    for name in (
        "DirectoryBuildPropsPath",
        "DirectoryBuildTargetsPath",
        "CustomBeforeMicrosoftCommonProps",
        "CustomAfterMicrosoftCommonProps",
        "CustomBeforeMicrosoftCommonTargets",
        "CustomAfterMicrosoftCommonTargets",
    )
)
_SDK_SEEDS = _EXACT_SEEDS - _PROPS_SEEDS - frozenset({"testcasefilter"})


class DotnetEnvironmentError(coverage_dotnet.DotnetCoverageError):
    rule_id = "COV001_DOTNET_ENV_SEMANTIC_OVERRIDE_INJECTION"


class DotnetPathHostSubstitutionError(DotnetEnvironmentError):
    rule_id = "COV001_DOTNET_ENV_PATH_HOST_SUBSTITUTION"


class DotnetPropsInjectionError(DotnetEnvironmentError):
    rule_id = "COV001_DOTNET_ENV_PROPS_INJECTION"


class DotnetSdkRedirectError(DotnetEnvironmentError):
    rule_id = "COV001_DOTNET_ENV_SDK_REDIRECT"


class DotnetTestFilterError(DotnetEnvironmentError):
    rule_id = "COV001_DOTNET_ENV_TEST_FILTER"


@dataclass(frozen=True, slots=True)
class DotnetHost:
    path: Path
    byte_count: int
    sha256: str

    def local_document(self) -> Mapping[str, object]:
        return {
            "path": self.path.as_posix(),
            "byte_count": self.byte_count,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class DotnetEnvironment:
    child: Mapping[str, str]
    discovery: Mapping[str, str]
    global_packages: Path
    host: DotnetHost


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise DotnetEnvironmentError(f"{label} is not an object")
    return cast(Mapping[str, object], value)


def _strings(value: object, label: str) -> Mapping[str, str]:
    mapping = _object(value, label)
    if not all(isinstance(item, str) for item in mapping.values()):
        raise DotnetEnvironmentError(f"{label} values are not strings")
    return cast(Mapping[str, str], mapping)


def resolve_dotnet_host(runner_environment: Mapping[str, str]) -> DotnetHost:
    try:
        path = resolve_executable_host("dotnet", runner_environment)
        byte_count, digest = _digest(path)
    except OSError as error:
        raise coverage_dotnet.DotnetToolVersionError("dotnet host cannot be attested") from error
    if byte_count <= 0:
        raise coverage_dotnet.DotnetToolVersionError("dotnet host is empty")
    return DotnetHost(path, byte_count, digest)


def _matching_rule(name: str) -> str | None:
    folded = name.casefold()
    if folded in _PROPS_SEEDS:
        return DotnetPropsInjectionError.rule_id
    if folded == "testcasefilter" or folded.startswith("vstest_"):
        return DotnetTestFilterError.rule_id
    if folded in _SDK_SEEDS or folded.startswith("msbuild"):
        return DotnetSdkRedirectError.rule_id
    if folded in _EXACT_SEEDS or folded.startswith("coverlet_"):
        return DotnetEnvironmentError.rule_id
    return None


def reject_caller_overrides(runner_environment: Mapping[str, str]) -> None:
    matches = sorted((name, _matching_rule(name)) for name in runner_environment)
    matches = [(name, rule) for name, rule in matches if rule is not None]
    if not matches:
        return
    name, rule_id = matches[0]
    error_types = {
        DotnetPropsInjectionError.rule_id: DotnetPropsInjectionError,
        DotnetSdkRedirectError.rule_id: DotnetSdkRedirectError,
        DotnetTestFilterError.rule_id: DotnetTestFilterError,
    }
    error_type = error_types.get(cast(str, rule_id), DotnetEnvironmentError)
    raise error_type(f"caller environment contains rejected name {name}")


def require_dotnet_process_argv(argv: Sequence[str], host: DotnetHost) -> tuple[str, ...]:
    if not argv or argv[0] != "dotnet":
        raise DotnetPathHostSubstitutionError("protected argv has no logical dotnet host token")
    actual = (host.path.as_posix(), *argv[1:])
    if Path(actual[0]) != host.path:
        raise DotnetPathHostSubstitutionError("process host differs from activated dotnet host")
    return actual


def _root(repository_root: Path, relative: str, *, require_empty: bool = False) -> Path:
    workspace = repository_root.resolve(strict=True)
    path = repository_root / relative
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise DotnetEnvironmentError(f"authenticated root is unsafe: {relative}")
    path.mkdir(parents=True, exist_ok=True)
    resolved = path.resolve(strict=True)
    if workspace not in resolved.parents:
        raise DotnetEnvironmentError(f"authenticated root escapes workspace: {relative}")
    if require_empty and any(resolved.iterdir()):
        raise DotnetEnvironmentError("protected PATH directory is not empty")
    return resolved


def _require_python_triton_child(environment: Mapping[str, object]) -> None:
    child = environment.get(PYTHON_TRITON_CHILD_ID)
    if child is None:
        return
    added = _object(
        _object(child, "python_triton child environment").get("added_authenticated_roots"),
        "python_triton added authenticated roots",
    )
    record = _object(added.get("TRITON_CACHE_DIR"), "authenticated root TRITON_CACHE_DIR")
    if set(added) != {"TRITON_CACHE_DIR"} or (
        record.get("repository_relative_path") != _TRITON_CACHE_ROOT
    ):
        raise DotnetEnvironmentError("python_triton child environment differs")
    local = _object(
        _object(child, "python_triton child").get("authenticated_local_values"),
        "python_triton authenticated local values",
    )
    compiler = _object(local.get("CC"), "authenticated Triton C compiler")
    if (
        set(local) != {"CC"}
        or compiler.get("source") != "toolchain.cpp.clang"
        or compiler.get("driver_name") != "clang"
    ):
        raise DotnetEnvironmentError("python_triton C compiler selection differs")


def _policy(execution: Mapping[str, object]) -> tuple[Mapping[str, str], Mapping[str, object]]:
    environment = _object(execution.get("environment"), "coverage environment")
    allowlist = _object(environment.get("allowlist"), "coverage environment allowlist")
    roots = _object(allowlist.get("authenticated_roots"), "authenticated roots")
    exact = _strings(allowlist.get("exact_values"), "exact environment values")
    if (
        environment.get("schema") != "kamerton.coverage-child-environment/v1"
        or environment.get("base") != "empty"
        or set(roots) != {*_ROOT_PATHS, "NUGET_PACKAGES"}
    ):
        raise DotnetEnvironmentError("closed child environment policy differs")
    for name, relative in _ROOT_PATHS.items():
        record = _object(roots.get(name), f"authenticated root {name}")
        if record.get("repository_relative_path") != relative:
            raise DotnetEnvironmentError(f"authenticated root {name} differs")
    _require_python_triton_child(environment)
    if any(_matching_rule(name) is not None for name in (*exact, *roots)):
        raise DotnetEnvironmentError("allowlist and reject set intersect")
    return exact, environment


def _query_command(execution: Mapping[str, object]) -> Mapping[str, object]:
    raw = execution.get("dotnet_preparation_commands")
    commands = raw if isinstance(raw, list) else []
    matches = [item for item in commands if isinstance(item, dict) and item.get("id") == _QUERY_ID]
    if len(matches) != 1:
        raise DotnetEnvironmentError("global-packages activation query denominator differs")
    command = cast(Mapping[str, object], matches[0])
    if (
        command.get("argv") != list(_QUERY_ARGV)
        or command.get("environment_id") != "dotnet_global_packages_discovery"
        or command.get("phase") != "activation_before_staging"
        or command.get("expected_exit") != 0
    ):
        raise DotnetEnvironmentError("global-packages activation query differs")
    return command


def _discover_global_packages(
    repository_root: Path,
    command: Mapping[str, object],
    environment: Mapping[str, str],
    host: DotnetHost,
) -> Path:
    argv = require_dotnet_process_argv(cast(list[str], command["argv"]), host)
    try:
        result = subprocess.run(
            argv,
            cwd=repository_root,
            env=environment,
            check=False,
            capture_output=True,
            shell=False,
        )
        line = result.stdout.decode("utf-8", errors="strict").strip()
    except (OSError, UnicodeError) as error:
        raise coverage_dotnet.DotnetToolVersionError(
            "NuGet global-packages query cannot execute"
        ) from error
    prefix = "global-packages: "
    if result.returncode != 0 or result.stderr or not line.startswith(prefix) or "\n" in line:
        raise coverage_dotnet.DotnetToolVersionError("NuGet global-packages query differs")
    reported = Path(line.removeprefix(prefix))
    if not reported.is_absolute():
        raise coverage_dotnet.DotnetToolVersionError("NuGet global-packages root is invalid")
    try:
        if reported.is_symlink():
            raise OSError("global-packages query returned a symlink")
        path = reported.resolve(strict=False)
    except OSError as error:
        raise coverage_dotnet_build.DotnetToolCacheMissingError(
            "the discovered NuGet global-packages cache is absent"
        ) from error
    if not path.is_absolute() or not path.is_dir():
        raise coverage_dotnet_build.DotnetToolCacheMissingError(
            "the discovered NuGet global-packages cache is unsafe"
        )
    return path


def _discovery_environment(
    repository_root: Path, execution: Mapping[str, object]
) -> Mapping[str, str]:
    exact, _environment = _policy(execution)
    roots = {
        name: _root(repository_root, relative, require_empty=name == "PATH").as_posix()
        for name, relative in _ROOT_PATHS.items()
    }
    return {**exact, **roots}


def _answers_root(runner_environment: Mapping[str, str] | None) -> dict[str, str]:
    if runner_environment is None:
        return {}
    return optional_answers_root(runner_environment, error_type=DotnetEnvironmentError)


def prime_dotnet_cache(
    repository_root: Path,
    execution: Mapping[str, object],
    runner_environment: Mapping[str, str],
    host: DotnetHost,
) -> DotnetEnvironment:
    """Prime one repository-local NuGet cache before measured coverage runs."""

    reject_caller_overrides(runner_environment)
    answers = _answers_root(runner_environment)
    discovery = _discovery_environment(repository_root, execution)
    packages = Path(discovery["DOTNET_CLI_HOME"]) / ".nuget/packages"
    try:
        if packages.parent.is_symlink() or (
            packages.parent.exists() and not packages.parent.is_dir()
        ):
            raise OSError("the closed NuGet parent is unsafe")
        packages.parent.mkdir(parents=True, exist_ok=True)
        if packages.is_symlink() or (packages.exists() and not packages.is_dir()):
            raise OSError("the closed NuGet cache is unsafe")
        environment = {**discovery, "NUGET_PACKAGES": packages.as_posix(), **answers}
        result = subprocess.run(
            require_dotnet_process_argv(_CACHE_PRIME_ARGV, host),
            cwd=repository_root,
            env=environment,
            check=False,
            shell=False,
        )
        resolved_packages = packages.resolve(strict=True)
    except OSError as error:
        raise coverage_dotnet_build.DotnetToolCacheMissingError(
            "the closed NuGet cache cannot be primed"
        ) from error
    if result.returncode != 0 or resolved_packages != packages or not resolved_packages.is_dir():
        raise coverage_dotnet_build.DotnetToolCacheMissingError(
            "the locked restore did not prime the closed NuGet cache"
        )
    child = build_closed_environment(
        repository_root, execution, resolved_packages, runner_environment=runner_environment
    )
    return DotnetEnvironment(child, discovery, resolved_packages, host)


def build_closed_environment(
    repository_root: Path,
    execution: Mapping[str, object],
    global_packages: Path,
    *,
    runner_environment: Mapping[str, str] | None = None,
) -> Mapping[str, str]:
    try:
        packages = global_packages.resolve(strict=True)
    except OSError as error:
        raise DotnetEnvironmentError("authenticated NUGET_PACKAGES is invalid") from error
    if not packages.is_absolute() or packages.is_symlink() or not packages.is_dir():
        raise DotnetEnvironmentError("authenticated NUGET_PACKAGES is unsafe")
    return {
        **_discovery_environment(repository_root, execution),
        "NUGET_PACKAGES": packages.as_posix(),
        **_answers_root(runner_environment),
    }


def closed_test_environment(
    repository_root: Path,
    execution: Mapping[str, object],
    *,
    prepare: bool = False,
    host: DotnetHost | None = None,
    runner_environment: Mapping[str, str] | None = None,
) -> Mapping[str, str]:
    """Give the seven ordinary duplicate tests the coverage child's actual closed base.

    Normal execution needs no coverage receipt. Its no-restore tests may use an empty cache;
    assets retain their build-owned package locations. Reuse separately authenticates the
    covered build and cache through the existing current-generation verifier.
    """
    exact, _ = _policy(execution)
    answers = _answers_root(runner_environment)
    relatives = {**_ROOT_PATHS, "NUGET_PACKAGES": DOTNET_PACKAGES}
    roots: dict[str, str] = {}
    for name, relative in relatives.items():
        path = repository_root / relative
        if prepare:
            path = _root(repository_root, relative, require_empty=name == "PATH")
        elif path.is_symlink() or not path.resolve().is_relative_to(repository_root.resolve()):
            raise DotnetEnvironmentError("closed test root is unsafe")
        roots[name] = path.resolve().as_posix()
    if host is None:
        return {**exact, **roots, **answers}
    # Reuse the existing authenticated query even under CI's full parent environment;
    # the query itself receives only the protected closed discovery environment.
    activated = activate_dotnet_environment(repository_root, execution, answers, host)
    return {**activated.child, **answers}


def activate_dotnet_environment(
    repository_root: Path,
    execution: Mapping[str, object],
    runner_environment: Mapping[str, str],
    host: DotnetHost,
) -> DotnetEnvironment:
    reject_caller_overrides(runner_environment)
    answers = _answers_root(runner_environment)
    discovery = _discovery_environment(repository_root, execution)
    global_packages = _discover_global_packages(
        repository_root, _query_command(execution), discovery, host
    )
    child = {**discovery, "NUGET_PACKAGES": global_packages.as_posix(), **answers}
    return DotnetEnvironment(child, discovery, global_packages, host)


__all__ = [
    "PYTHON_TRITON_CHILD_ID",
    "DotnetEnvironment",
    "DotnetEnvironmentError",
    "DotnetHost",
    "DotnetPathHostSubstitutionError",
    "DotnetPropsInjectionError",
    "DotnetSdkRedirectError",
    "DotnetTestFilterError",
    "activate_dotnet_environment",
    "build_closed_environment",
    "closed_test_environment",
    "prime_dotnet_cache",
    "python_triton_child",
    "reject_caller_overrides",
    "require_dotnet_process_argv",
    "resolve_dotnet_host",
    "runtime_attestation",
]


_digest = _coverage_environment_hosts._digest
resolve_executable_host = _coverage_environment_hosts.resolve_executable_host
stage_test_git_executable = _coverage_environment_hosts.stage_test_git_executable
_version_output = _coverage_environment_hosts._version_output
runtime_attestation = _coverage_environment_hosts.runtime_attestation
python_triton_child = _coverage_environment_hosts.python_triton_child
julia_native_child = _coverage_environment_hosts.julia_native_child
