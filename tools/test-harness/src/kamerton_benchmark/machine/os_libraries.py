"""Read-only observation of OS-supplied math, C++ runtime, and system OpenBLAS libraries.

Runs without spawning external commands or relying on PATH so closed-PATH coverage runs and
benchmark session-start probes observe host libraries deterministically across architectures.
"""

from __future__ import annotations

import os
import platform
import re
import sysconfig
from collections.abc import Iterator, Sequence
from pathlib import Path

from ..jsonio import JsonObject, JsonValue

# derived: libstdc++ is ~3 MiB and OpenBLAS is ~45 MiB; chunked reads cap I/O on metadata scans.
_SCAN_CHUNK_BYTES = 1024 * 1024
_MAX_SCAN_BYTES = 64 * 1024 * 1024
_MAX_LD_CONF_LINES = 128
_MAX_LD_CONF_DEPTH = 2
_LIBSTDCXX_VERSION = re.compile(r"^libstdc\+\+\.so\.(\d+\.\d+\.\d+)$")
_LIBCXX_VERSION = re.compile(r"^libc\+\+\.so\.(\d+(?:\.\d+)+)$")
_LIBM_VERSION = re.compile(r"^libm-(\d+(?:\.\d+)+)\.so$")
_OPENBLAS_FILE_VERSION = re.compile(r"(?:-r|\.so\.)(\d+\.\d+(?:\.\d+)*)(?:\.so)?$")
_GLIBCXX_TAG = re.compile(rb"GLIBCXX_(\d+\.\d+(?:\.\d+)?)")
_OPENBLAS_BANNER = re.compile(rb"OpenBLAS (\d+\.\d+(?:\.\d+)*)")
_LINKER_SCRIPT_MARKERS = (b"/* GNU ld script", b"GROUP (", b"INPUT (")
_MACHINE_ALIASES = {"amd64": "x86_64", "arm64": "aarch64"}


def _anchor(root: Path, raw_path: str) -> Path:
    relative = raw_path.lstrip("/")
    return root / relative if relative else root


def _read_ld_so_conf(path: Path, root: Path, *, depth: int = 0) -> list[Path]:
    if depth > _MAX_LD_CONF_DEPTH or not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:_MAX_LD_CONF_LINES]
    except OSError:
        return []
    directories: list[Path] = []
    for raw_line in lines:
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("hwcap "):
            continue
        if line.startswith("include "):
            pattern = line[len("include ") :].strip()
            if not pattern:
                continue
            base = root if pattern.startswith("/") else path.parent
            relative_pattern = pattern.lstrip("/")
            try:
                included = sorted(base.glob(relative_pattern))
            except OSError:
                included = []
            for child in included:
                directories.extend(_read_ld_so_conf(child, root, depth=depth + 1))
        elif line.startswith("/"):
            directories.append(_anchor(root, line))
    return directories


def _platform_multiarch_triplets(multiarch: str | None, machine: str | None) -> tuple[str, ...]:
    detected_multiarch = (
        str(sysconfig.get_config_var("MULTIARCH") or "").strip()
        if multiarch is None
        else multiarch.strip()
    )
    detected_machine = platform.machine().strip() if machine is None else machine.strip()
    triplets: list[str] = []
    if detected_multiarch:
        triplets.append(detected_multiarch)
    if detected_machine:
        normalized = _MACHINE_ALIASES.get(detected_machine.lower(), detected_machine)
        for suffix in ("linux-gnu", "linux-musl"):
            candidate = f"{normalized}-{suffix}"
            if candidate not in triplets:
                triplets.append(candidate)
    return tuple(triplets)


def default_library_dirs(
    *,
    root: Path = Path("/"),
    multiarch: str | None = None,
    machine: str | None = None,
) -> tuple[tuple[Path, ...], bool]:
    """Derive host library search directories dynamically for the running architecture.

    Returns (directories, search_complete). When neither platform multiarch metadata nor
    /etc/ld.so.conf can be read, search_complete is False so missing libraries are reported as
    'unavailable' rather than falsely 'absent'.
    """
    triplets = _platform_multiarch_triplets(multiarch, machine)
    ld_conf_dirs = _read_ld_so_conf(root / "etc/ld.so.conf", root)
    ordered: list[Path] = [root / "lib64", root / "usr/lib64"]
    for triplet in triplets:
        ordered.append(root / "lib" / triplet)
        ordered.append(root / "usr/lib" / triplet)
    ordered.extend((root / "lib", root / "usr/lib"))
    ordered.extend(ld_conf_dirs)
    deduplicated = tuple(dict.fromkeys(ordered))
    search_complete = bool(triplets or ld_conf_dirs)
    return deduplicated, search_complete


def _gnu_libc_confstr() -> str:
    try:
        value = os.confstr("CS_GNU_LIBC_VERSION")
    except AttributeError, OSError, ValueError:
        return ""
    return value.strip() if isinstance(value, str) else ""


def _is_linker_script(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            head = handle.read(64)
    except OSError:
        return False
    return any(marker in head for marker in _LINKER_SCRIPT_MARKERS)


def _search_directories(
    library_dirs: Sequence[Path], *, include_openblas_subdirs: bool
) -> list[Path]:
    directories: list[Path] = []
    for root in library_dirs:
        if not root.is_dir():
            continue
        directories.append(root)
        if not include_openblas_subdirs:
            continue
        try:
            subdirs = sorted(
                child
                for child in root.iterdir()
                if child.is_dir() and child.name.startswith("openblas")
            )
        except OSError:
            subdirs = []
        directories.extend(subdirs)
    return directories


def _glob_sorted(directory: Path, pattern: str) -> list[Path]:
    try:
        return sorted(directory.glob(pattern))
    except OSError:
        return []


def _resolve_library_file(entry: Path) -> Path | None:
    try:
        target = entry.resolve(strict=True)
    except OSError:
        return None
    if not target.is_file() or _is_linker_script(target):
        return None
    return target


def _resolved_files(
    library_dirs: Sequence[Path],
    patterns: tuple[str, ...],
    *,
    include_openblas_subdirs: bool = False,
) -> list[Path]:
    seen: set[Path] = set()
    resolved: list[Path] = []
    for directory in _search_directories(
        library_dirs, include_openblas_subdirs=include_openblas_subdirs
    ):
        for pattern in patterns:
            for entry in _glob_sorted(directory, pattern):
                target = _resolve_library_file(entry)
                if target is None or target in seen:
                    continue
                seen.add(target)
                resolved.append(target)
    return resolved


def _scan_windows(path: Path) -> Iterator[bytes]:
    remaining = _MAX_SCAN_BYTES
    tail = b""
    try:
        with path.open("rb") as handle:
            while remaining > 0:
                chunk = handle.read(min(_SCAN_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                window = tail + chunk
                yield window
                tail = window[-64:]
    except OSError:
        return


def _max_glibcxx_tag(path: Path) -> str | None:
    best: tuple[tuple[int, ...], str] | None = None
    for window in _scan_windows(path):
        for match in _GLIBCXX_TAG.finditer(window):
            text = match.group(1).decode("ascii")
            key = tuple(int(part) for part in text.split("."))
            if best is None or key > best[0]:
                best = (key, f"GLIBCXX_{text}")
    return None if best is None else best[1]


def _scan_openblas_banner(path: Path) -> str | None:
    for window in _scan_windows(path):
        match = _OPENBLAS_BANNER.search(window)
        if match is not None:
            return match.group(1).decode("ascii")
    return None


def _observe_c_math(
    library_dirs: Sequence[Path], gnu_libc_version: str, *, missing_status: str
) -> JsonObject:
    libm_files = _resolved_files(library_dirs, ("libm.so.*", "libm-*.so"))
    libm_path = str(libm_files[0]) if libm_files else None
    if gnu_libc_version:
        parts = gnu_libc_version.split(None, 1)
        implementation = parts[0]
        version = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
        return {
            "status": "observed" if version else "unavailable",
            "implementation": implementation,
            "version": version,
            "libm_path": libm_path,
        }
    for candidate in libm_files:
        matched = _LIBM_VERSION.match(candidate.name)
        if matched is not None:
            return {
                "status": "observed",
                "implementation": "libm",
                "version": matched.group(1),
                "libm_path": str(candidate),
            }
    if libm_path is not None:
        return {
            "status": "unavailable",
            "implementation": None,
            "version": None,
            "libm_path": libm_path,
        }
    return {
        "status": missing_status,
        "implementation": None,
        "version": None,
        "libm_path": None,
    }


def _observe_libstdcxx(library_dirs: Sequence[Path], *, missing_status: str) -> JsonObject:
    candidates = _resolved_files(library_dirs, ("libstdc++.so.*",))
    if not candidates:
        return {"status": missing_status, "version": None, "max_abi_tag": None, "path": None}
    chosen = next(
        (path for path in candidates if _LIBSTDCXX_VERSION.match(path.name)),
        candidates[0],
    )
    matched = _LIBSTDCXX_VERSION.match(chosen.name)
    version = matched.group(1) if matched is not None else None
    max_abi_tag = _max_glibcxx_tag(chosen)
    status = "observed" if (version is not None or max_abi_tag is not None) else "unavailable"
    return {
        "status": status,
        "version": version,
        "max_abi_tag": max_abi_tag,
        "path": str(chosen),
    }


def _observe_libcxx(library_dirs: Sequence[Path], *, missing_status: str) -> JsonObject:
    candidates = _resolved_files(library_dirs, ("libc++.so.*",))
    if not candidates:
        return {"status": missing_status, "version": None, "path": None}
    chosen = next(
        (path for path in candidates if _LIBCXX_VERSION.match(path.name)),
        candidates[0],
    )
    matched = _LIBCXX_VERSION.match(chosen.name)
    version = matched.group(1) if matched is not None else None
    return {
        "status": "observed" if version is not None else "unavailable",
        "version": version,
        "path": str(chosen),
    }


def _observe_system_openblas(library_dirs: Sequence[Path], *, missing_status: str) -> JsonObject:
    candidates = _resolved_files(
        library_dirs,
        ("libopenblas*.so*",),
        include_openblas_subdirs=True,
    )
    libraries: list[JsonValue] = []
    for path in sorted(candidates, key=lambda item: (item.name, str(item))):
        matched = _OPENBLAS_FILE_VERSION.search(path.name)
        version = matched.group(1) if matched is not None else _scan_openblas_banner(path)
        libraries.append(
            {
                "name": path.name,
                "version": version,
                "path": str(path),
            }
        )
    return {
        "status": "observed" if libraries else missing_status,
        "libraries": libraries,
    }


def observe_os_libraries(
    *,
    library_dirs: Sequence[Path] | None = None,
    gnu_libc_version: str | None = None,
    root: Path = Path("/"),
    multiarch: str | None = None,
    machine: str | None = None,
) -> JsonObject:
    """Observe OS-supplied C/math (glibc/libm), C++ runtime, and system OpenBLAS versions."""
    if library_dirs is None:
        dirs, search_complete = default_library_dirs(
            root=root, multiarch=multiarch, machine=machine
        )
    else:
        dirs = tuple(library_dirs)
        search_complete = True
    missing_status = "absent" if search_complete else "unavailable"
    libc_text = _gnu_libc_confstr() if gnu_libc_version is None else gnu_libc_version.strip()
    return {
        "c_math": _observe_c_math(dirs, libc_text, missing_status=missing_status),
        "cpp_runtime": {
            "libstdcxx": _observe_libstdcxx(dirs, missing_status=missing_status),
            "libcxx": _observe_libcxx(dirs, missing_status=missing_status),
        },
        "system_openblas": _observe_system_openblas(dirs, missing_status=missing_status),
    }
