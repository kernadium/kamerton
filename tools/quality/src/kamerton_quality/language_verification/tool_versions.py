"""Version consumers from the existing ordinary and collector command registries."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from kamerton_smoke.input_ownership import input_consumers

from ..coverage_core.coverage_gate import canonical_json_bytes
from ..coverage_execution.coverage_execution_dependencies import registered_part_commands
from ..registry_values import RegistryError
from .model import part_owners

if TYPE_CHECKING:
    from ..gate_registry import QualityComponent


def _fixture_consumers(
    components: Sequence[QualityComponent],
) -> Mapping[str, frozenset[str]]:
    """Nested native-fixture readers are existing source consumers, not unrelated engines."""
    return {
        row.component_id: frozenset({row.component_id})
        | (
            input_consumers(row.path.as_posix().rstrip("/") + "/", components)
            & {"quality_tools", "smoke_harness"}
        )
        for row in components
    }


def command_consumers(
    root: Path, components: Sequence[QualityComponent]
) -> Mapping[tuple[str, ...], frozenset[str]]:
    """Use actual command membership; a multi-language host has every real consumer."""
    owners: dict[tuple[str, ...], set[str]] = {}
    fixture_consumers = _fixture_consumers(components)
    for component in components:
        for rows in component.gates.values():
            for command in rows:
                owners.setdefault(command, set()).update(fixture_consumers[component.component_id])
    for part in ("dotnet", "rust", "cpp", "julia", "python", "tooling"):
        identifiers = part_owners(part, components)
        if not identifiers:
            continue
        for row in registered_part_commands(root, part):
            command = tuple(cast(list[str], row["argv"]))
            selected = set(identifiers)
            # Dedicated Python SDKs belong to their engine, not the entire Python family.
            engine = next((name for name in identifiers if str(row["id"]).startswith(name)), None)
            if engine is not None:
                selected = {engine}
            owners.setdefault(command, set()).update(
                owner for identifier in selected for owner in fixture_consumers[identifier]
            )
    return {command: frozenset(values) for command, values in owners.items()}


def version_keys(name: str, owners: frozenset[str]) -> tuple[str, ...]:
    """Unqualified keys are shared; qualified keys keep the existing flat version record."""
    return tuple(f"{owner}::{name}" for owner in sorted(owners)) if owners else (name,)


def kokkos_version(commands: Sequence[tuple[str, ...]]) -> str:
    """Read the selected CMake package's version, never hash or walk its SDK tree."""
    prefixes = {
        prefix
        for command in commands
        for argument in command
        if argument.startswith("-DCMAKE_PREFIX_PATH=")
        for prefix in argument.split("=", 1)[1].split(";")
    }
    versions: list[str] = []
    for prefix in sorted(prefixes):
        for library in ("lib64", "lib"):
            path = Path(prefix) / library / "cmake/Kokkos/KokkosConfigVersion.cmake"
            if path.is_file():
                try:
                    versions.extend(
                        re.findall(
                            r'^set\(PACKAGE_VERSION "([^"\n]+)"\)$', path.read_text(), re.MULTILINE
                        )
                    )
                except OSError, UnicodeError:
                    return ""
    return versions[0] if versions and len(set(versions)) == 1 else ""


def rocm_versions(inventory: Mapping[str, object]) -> str:
    """The installed pip ROCm stack is shared, independently of unchanged LLVM strings."""
    required = {"rocm", "rocm-sdk-core", "rocm-sdk-devel", "rocm-sdk-libraries"}
    rows = [
        (re.sub(r"[-_.]+", "-", name).lower(), version)
        for name, version in cast(list[list[str]], inventory["distributions"])
        if re.sub(r"[-_.]+", "-", name).lower() == "rocm"
        or re.sub(r"[-_.]+", "-", name).lower().startswith("rocm-")
    ]
    versions = dict(rows)
    if (
        not required <= versions.keys()
        or len(set(rows)) != len(versions)
        or not all(versions.values())
    ):
        raise RegistryError("shared ROCm distribution versions are unavailable")
    return canonical_json_bytes(versions).decode()


def gpu_identity(sysfs: Path = Path("/sys/class/drm")) -> str:
    observations: dict[str, str] = {}
    for card in sorted(sysfs.glob("card[0-9]*")):
        if not re.fullmatch(r"card[0-9]+", card.name):
            continue
        device = card / "device"
        fields = (device / "vbios_version", device / "vbios_build")
        firmware = tuple(sorted((device / "fw_version").iterdir()))
        if not firmware:
            raise RegistryError("GPU firmware observation is absent")
        for field in (*fields, *firmware):
            value = field.read_text(encoding="utf-8").strip()
            if not value:
                raise RegistryError("GPU firmware observation is empty")
            observations[str(field.relative_to(sysfs))] = value
    if not observations:
        raise RegistryError("GPU sysfs observations are unavailable")
    return hashlib.sha256(canonical_json_bytes(observations)).hexdigest()


_RUSTUP_RUN_HOST_INDEX = 3


def version_commands(argv: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    name = Path(argv[0]).name
    if name in {"rm", "mkdir"}:
        return ()
    if (
        name == "rustup"
        and len(argv) > _RUSTUP_RUN_HOST_INDEX
        and argv[1] == "run"
        and argv[_RUSTUP_RUN_HOST_INDEX] == "rustfmt"
    ):
        return ((argv[0], "--version"), ("rustfmt", "+" + argv[2], "--version"))
    if name == "cargo":
        toolchain = argv[1:2] if len(argv) > 1 and argv[1].startswith("+") else ()
        versions = (
            (argv[0], *toolchain, "--version"),
            ("rustc", *toolchain, "-vV"),
        )
        subcommand = argv[1 + len(toolchain)]
        if subcommand in {"fmt", "clippy"}:
            return (*versions, (argv[0], *toolchain, subcommand, "--version"))
        return versions
    if name not in {
        "dotnet",
        "julia",
        "make",
        "node",
        "cmake",
        "ctest",
        "clang-format",
        "clang-tidy",
        "clang",
        "clang++",
        "llvm-cov",
        "llvm-profdata",
    }:
        raise RegistryError(f"unmapped registered runtime: {argv[0]}")
    return ((argv[0], "--version"),)
