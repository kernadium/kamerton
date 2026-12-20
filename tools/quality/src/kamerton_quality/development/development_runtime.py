"""Bounded metadata-only observations for the ordinary development landing note."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from kamerton_build.prerequisites.host_prerequisites import resolve_browser_executable
from kamerton_build.rocm_environment import select_rocm_root

from ..coverage_core.coverage_gate import canonical_json_bytes
from ..coverage_cpp import coverage_cpp_input
from ..coverage_execution import coverage_execution_commands
from ..coverage_rust import coverage_rust_input
from ..duplication_rules import duplication_tools
from ..gate_registry import load_engine_ids
from ..language_verification.tool_versions import (
    command_consumers,
    kokkos_version,
    rocm_versions,
    version_keys,
)
from ..language_verification.tool_versions import gpu_identity as _gpu_identity
from ..language_verification.tool_versions import version_commands as _version_commands
from ..registry_values import RegistryError, load_json_object

if TYPE_CHECKING:
    from ..gate_registry import QualityComponent

_DISTRIBUTION_PAIR_LENGTH = 2


class RequiredRuntimeError(RegistryError):
    """A required execution host is absent; this is not an unknown version."""


@dataclass(frozen=True, slots=True)
class RuntimeIdentity:
    """Observed environment fingerprint, not an immutable container-image digest."""

    environment_fingerprint: str
    tool_versions: Mapping[str, str]
    host_kernel: str
    gpu_driver: str
    unbound_inputs: tuple[str, ...] = ()

    def reusable(self, owners: frozenset[str] | None = None) -> bool:
        """Uses recorded versions, not an immutable image or SDK-byte identity."""
        values = (
            value
            for key, value in self.tool_versions.items()
            if owners is None or "::" not in key or key.split("::", 1)[0] in owners
        )
        return (
            self.observed()
            and bool(self.host_kernel and self.gpu_driver)
            and not self.unbound_inputs
            and all(values)
        )

    def complete(self) -> bool:
        """Strict release version census; unknown is never an admitted version."""
        return (
            self.observed()
            and bool(self.host_kernel and self.gpu_driver)
            and all(self.tool_versions.values())
        )

    def observed(self) -> bool:
        """Structural observation; required execution hosts are admitted separately."""
        return bool(
            re.fullmatch(r"sha256:[0-9a-f]{64}", self.environment_fingerprint)
            and self.tool_versions
            and isinstance(self.host_kernel, str)
            and isinstance(self.gpu_driver, str)
            and all(
                name and isinstance(version, str) for name, version in self.tool_versions.items()
            )
        )


def runtime_identity(value: object) -> RuntimeIdentity:
    if not isinstance(value, dict):
        raise ValueError("runtime identity is unbound")
    fingerprint, kernel, driver, tools = (
        value.get(name)
        for name in ("environment_fingerprint", "host_kernel", "gpu_driver", "tool_versions")
    )
    if not all(isinstance(item, str) for item in (fingerprint, kernel, driver)):
        raise ValueError("runtime identity is incomplete")
    if not isinstance(tools, dict) or not all(
        isinstance(key, str) and isinstance(version, str) for key, version in tools.items()
    ):
        raise ValueError("tool identity is incomplete")
    unknown = value.get("unbound_inputs", ("recorded metadata omits unbound_inputs census",))
    if not isinstance(unknown, (tuple, list)) or any(
        not isinstance(item, str) or not item for item in unknown
    ):
        raise ValueError("runtime unbound-input census is invalid")
    return RuntimeIdentity(
        cast(str, fingerprint), tools, cast(str, kernel), cast(str, driver), tuple(unknown)
    )


def _probe(root: Path, argv: tuple[str, ...]) -> str:
    if len(argv) > 1 and argv[1].startswith("+"):
        # Lookup is read-only: a missing rustup toolchain must not trigger auto-installation.
        _probe(root, ("rustup", "which", "--toolchain", argv[1][1:], Path(argv[0]).name))
    result = subprocess.run(
        argv, cwd=root, check=False, shell=False, capture_output=True, text=True, timeout=30
    )
    output = (result.stdout + result.stderr).strip()
    if result.returncode or not output:
        raise RegistryError(f"runtime observation is unavailable: {argv!r}")
    return output


def _command(root: Path, argv: tuple[str, ...]) -> tuple[Path, tuple[str, ...]]:
    index, cwd = 0, root
    if argv[0] == "env":
        index = 1
        while index < len(argv):
            item = argv[index]
            if item == "-C":
                cwd /= argv[index + 1]
                index += 2
            elif item == "-u":
                index += 2
            elif item == "-i" or "=" in item:
                index += 1
            else:
                break
    return cwd, argv[index:]


def _python_inventory(root: Path, executable: str) -> Mapping[str, object]:
    code = (
        "import importlib.metadata as m,json,platform;"
        "print(json.dumps({'python':platform.python_version(),"
        "'distributions':sorted((d.metadata['Name'],d.version) for d in m.distributions())}))"
    )
    value = json.loads(_probe(root, (executable, "-I", "-c", code)))
    if not isinstance(value, dict) or not isinstance(value.get("python"), str):
        raise RegistryError("registered Python version is unbound")
    rows = value.get("distributions")
    if (
        not isinstance(rows, list)
        or not rows
        or any(
            not isinstance(row, list)
            or len(row) != _DISTRIBUTION_PAIR_LENGTH
            or not all(isinstance(item, str) and item for item in row)
            for row in rows
        )
    ):
        raise RegistryError("registered Python distributions are unbound")
    return value


def _registered_commands(
    root: Path, components: Sequence[QualityComponent]
) -> tuple[tuple[str, ...], ...]:
    commands = {
        command for component in components for rows in component.gates.values() for command in rows
    }
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    execution = cast(Mapping[str, object], decision["execution"])
    identifiers = tuple(row.component_id for row in components)
    active = coverage_execution_commands._active_commands(
        execution,
        load_engine_ids(root / "spec/engines.json", repository_root=root),
        coverage_rust_input.is_active(identifiers),
        coverage_cpp_input.is_active(identifiers),
        diagnostics_active="hardware_limits_native" in identifiers,
    )
    for row in active:
        commands.add(tuple(cast(list[str], row["argv"])))
    return tuple(sorted(commands))


def _python_host(root: Path, cwd: Path, executable: str) -> tuple[str, Path]:
    if "/" not in executable:
        host = shutil.which(executable)
        if host is None:
            raise RequiredRuntimeError("registered Python executable is absent")
        executable = host
    path = Path(executable)
    path = cwd / path if not path.is_absolute() else path
    lexical = Path(os.path.normpath(path))  # a tools locator keeps its label
    # Resolve directories, NOT the Python symlink: invoking the latter target loses venv scope.
    path = path.parent.resolve() / path.name
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RequiredRuntimeError(f"registered Python executable is absent: {path}")
    labelled = lexical if lexical.is_relative_to(root) else path
    label = str(labelled.relative_to(root)) if labelled.is_relative_to(root) else str(path)
    return label, path


def _command_probes(argv: tuple[str, ...]) -> set[tuple[str, ...]]:
    probes = set() if Path(argv[0]).name.startswith("python") else set(_version_commands(argv))
    if Path(argv[0]).name == "cargo" and "llvm-cov" in argv:
        toolchain = argv[1:2] if argv[1].startswith("+") else ()
        probes.add((argv[0], *toolchain, "llvm-cov", "--version"))
    for argument in argv:
        if argument.startswith(("-DCMAKE_CXX_COMPILER=", "-DCMAKE_HIP_COMPILER=", "MOJO=")):
            probes.add((argument.split("=", 1)[1], "--version"))
    if "Ninja" in argv:
        probes.add(("ninja", "--version"))
    if any("check-browser.mjs" in argument for argument in argv):
        probes.add(("chromium-browser", "--version"))
    return probes


def _browser_version_probe(root: Path, argv: list[str]) -> tuple[bool, str]:
    host = argv[0] if os.sep in argv[0] else shutil.which(argv[0])
    if host is None or not Path(host).is_file() or not os.access(host, os.X_OK):
        return False, f"absent: {argv[0]}"
    try:
        output = _probe(root, (host, *argv[1:]))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    return bool(output), output


def _browser_version_requirement(root: Path) -> str:
    registry = root / "spec/quality-gates.json"
    if not registry.is_file():
        raise RequiredRuntimeError(
            "spec/quality-gates.json is required to enforce the browser floor before launch"
        )
    document = json.loads(registry.read_bytes())
    rust_family = document.get("frontdoor", {}).get("families", {}).get("rust", {})
    requirement = rust_family.get("tool_versions", {}).get("chromium-browser")
    if not isinstance(requirement, str) or not requirement.strip():
        raise RequiredRuntimeError(
            "spec/quality-gates.json must declare rust.tool_versions.chromium-browser"
        )
    return requirement


def _observed_version(root: Path, argv: tuple[str, ...]) -> str:
    if argv == ("chromium-browser", "--version"):
        browser, observed = resolve_browser_executable(
            os.environ,
            which=shutil.which,
            probe=lambda command: _browser_version_probe(root, command),
            required=_browser_version_requirement(root),
        )
        if browser is None:
            raise RequiredRuntimeError(observed)
        return observed
    host = shutil.which(argv[0])
    if host is None or not Path(host).is_file() or not os.access(host, os.X_OK):
        raise RequiredRuntimeError(f"registered executable is absent: {argv[0]}")
    try:
        return _probe(root, (host, *argv[1:]))
    except OSError, ValueError, RuntimeError, subprocess.TimeoutExpired:
        return ""


def _command_python(argv: tuple[str, ...]) -> tuple[str, ...]:
    hosts = [argv[0]] if Path(argv[0]).name.startswith("python") else []
    hosts.extend(value.split("=", 1)[1] for value in argv if value.startswith("MAX_PYTHON="))
    return tuple(hosts)


def _python_versions(
    root: Path,
    commands: Mapping[tuple[str, ...], frozenset[str]],
) -> dict[str, str]:
    versions: dict[str, str] = {}
    inventories: dict[str, str] = {}
    for raw, owners in commands.items():
        cwd, argv = _command(root, raw)
        for host in _command_python(argv):
            label, path = _python_host(root, cwd, host)
            if label not in inventories:
                try:
                    inventories[label] = canonical_json_bytes(
                        _python_inventory(root, str(path))
                    ).decode()
                except OSError, ValueError, RuntimeError, subprocess.TimeoutExpired:
                    inventories[label] = ""
            shared = path.parent == (root / ".venv/bin").resolve()
            for key in version_keys(label, frozenset() if shared else owners):
                versions[key] = inventories[label]
    return versions


def _tools_and_python(
    root: Path,
    commands: Sequence[tuple[str, ...]],
    consumers: Mapping[tuple[str, ...], frozenset[str]] | None = None,
) -> dict[str, str]:
    owned = {raw: (consumers or {}).get(raw, frozenset()) for raw in commands}
    versions = _python_versions(root, owned)
    probes: dict[tuple[str, ...], set[str]] = {}
    for raw, owners in owned.items():
        _cwd, argv = _command(root, raw)
        try:
            selected = _command_probes(argv)
        except RegistryError:
            host = shutil.which(argv[0])
            if host is None or not Path(host).is_file() or not os.access(host, os.X_OK):
                raise RequiredRuntimeError(f"registered executable is absent: {argv[0]}") from None
            for key in version_keys(argv[0], owners):
                versions[key] = ""
            continue
        for probe in selected:
            probes.setdefault(probe, set()).update(owners)
    for argv, probe_owners in sorted(probes.items()):
        observed = _observed_version(root, argv)
        for key in version_keys(" ".join(argv), frozenset(probe_owners)):
            versions[key] = observed
    tools = duplication_tools.selected_tools(root)
    versions["pmd"] = duplication_tools.PMD_VERSION
    versions["jscpd"] = duplication_tools.JSCPD_VERSION
    versions["java"] = _probe(root, (tools.cpd[0], "--version"))
    kokkos_commands = tuple(raw for raw, owners in owned.items() if "cpp_kokkos" in owners)
    if kokkos_commands:
        package_owners = frozenset(
            owner
            for raw in kokkos_commands
            for owner in owned[raw]
            if owner in {"cpp_kokkos", "quality_tools", "smoke_harness"}
        )
        observed = kokkos_version(kokkos_commands)
        for key in version_keys("Kokkos", package_owners):
            versions[key] = observed
    return versions


def _system_packages(root: Path) -> str:
    try:
        packages = sorted(_probe(root, ("rpm", "-qa", "--qf", "%{NEVRA}\\n")).splitlines())
        return canonical_json_bytes(packages).decode() if packages else ""
    except OSError, ValueError, RuntimeError, subprocess.TimeoutExpired:
        return ""


# A wheel-installed SDK lives in <environment>/lib/pythonX.Y/site-packages/<package>.
_WHEEL_SDK_ENVIRONMENT_DEPTH = 3


def _rocm_inventory_interpreter(sdk: Path) -> str:
    """The interpreter that installed a wheel-packaged ROCm SDK; empty for other installations."""
    if sdk.parent.name != "site-packages" or len(sdk.parents) <= _WHEEL_SDK_ENVIRONMENT_DEPTH:
        return ""
    return str(sdk.parents[_WHEEL_SDK_ENVIRONMENT_DEPTH] / "bin" / "python")


def _rocm_version(root: Path) -> str:
    """The selected SDK's own version file, and a wheel-installed SDK's package versions too.

    Every ROCm installation carries .info/version, so a standard install is recorded as well and
    an unchanged SDK avoids rerunning the ROCm languages; an SDK without it stays unrecordable.
    """
    try:
        sdk = select_rocm_root(os.environ)
        version = (sdk / ".info" / "version").read_text(encoding="utf-8").strip()
        if not version:
            return ""
        recorded: dict[str, object] = {"sdk_version": version}
        interpreter = _rocm_inventory_interpreter(sdk)
        if interpreter:
            recorded["distributions"] = json.loads(
                rocm_versions(_python_inventory(root, interpreter))
            )
        return canonical_json_bytes(recorded).decode()
    except OSError, ValueError, RuntimeError, subprocess.TimeoutExpired:
        return ""


def observe_runtime(root: Path, components: Sequence[QualityComponent]) -> RuntimeIdentity | None:
    """Observe now; missing hosts/metadata never become reusable runtime evidence."""
    try:
        commands = _registered_commands(root, components)
        versions = _tools_and_python(root, commands, command_consumers(root, components))
        versions["rpm NEVRA"] = _system_packages(root)
        versions["ROCm distributions"] = _rocm_version(root)
        fingerprint = hashlib.sha256(
            canonical_json_bytes(
                {
                    "tools": {key: value for key, value in versions.items() if "::" not in key},
                }
            )
        ).hexdigest()
        try:
            driver = _gpu_identity()
        except OSError, ValueError, RuntimeError:
            driver = ""
        observed = RuntimeIdentity(
            "sha256:" + fingerprint,
            versions,
            platform.release(),
            driver,
        )
        return observed if observed.observed() else None
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        subprocess.TimeoutExpired,
    ):
        return None


def runtime_projection(
    identity: RuntimeIdentity,
    owners: frozenset[str],
    *,
    instrumented: bool = True,
    for_reuse: bool = True,
) -> Mapping[str, object]:
    """The SAME own/shared version scope for selection, capture and retained part replay."""
    values = asdict(identity)
    tools = {
        key: value
        for key, value in identity.tool_versions.items()
        if "::" not in key or key.split("::", 1)[0] in owners
    }
    if (
        not identity.observed()
        or (for_reuse and not (identity.host_kernel and identity.gpu_driver))
        or (for_reuse and instrumented and not identity.reusable(owners))
        or (for_reuse and any(not value for value in tools.values()))
    ):
        raise RegistryError("consumed runtime versions are unavailable")
    if not instrumented:
        values.pop("unbound_inputs")
    values["tool_versions"] = tools
    return values


def shared_runtime(identity: RuntimeIdentity, *, for_reuse: bool = True) -> Mapping[str, object]:
    return runtime_projection(identity, frozenset(), for_reuse=for_reuse)


def changed_version_consumers(
    previous: RuntimeIdentity | None,
    current: RuntimeIdentity | None,
    owners: frozenset[str],
    *,
    instrumented: bool = True,
) -> tuple[frozenset[str], bool]:
    """Missing shared observations select all; missing own observations select their consumers."""
    if previous is None or current is None or not previous.observed() or not current.observed():
        return owners, True
    try:
        if runtime_projection(
            previous, frozenset(), instrumented=instrumented
        ) != runtime_projection(current, frozenset(), instrumented=instrumented):
            return owners, True
    except RegistryError:
        return owners, True
    changed: set[str] = set()
    for identifier in owners:
        selected = frozenset({identifier})
        try:
            if runtime_projection(
                previous, selected, instrumented=instrumented
            ) != runtime_projection(current, selected, instrumented=instrumented):
                changed.add(identifier)
        except RegistryError:
            changed.add(identifier)
    return frozenset(changed), False
