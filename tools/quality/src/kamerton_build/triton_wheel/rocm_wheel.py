"""Reproduce AMD's pinned ROCm meta-wheel without installing its build tools in the runtime."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from .. import locks, shared_tools
from .sources import WheelSource, binary_sources, fetch_authenticated

_AMD = "https://stable.repo.amd.com/rocm/core/whl-next/"
_SOURCE = WheelSource(
    "rocm-10.2.0.tar.gz",
    _AMD + "rocm/rocm-10.2.0.tar.gz",
    "1ed367cf6fcaeb183ac2cb930605320c6486888881b7d523c998f521f328f027",
)
_BUILDER = WheelSource(
    "setuptools-81.0.0-py3-none-any.whl",
    _AMD + "setuptools/setuptools-81.0.0-py3-none-any.whl",
    "fdd925d5c5d9f62e4b74b30d6dd7828ce236fd6ed998a08d81de62ce5a6310d6",
)
_WHEEL_NAME = "rocm-10.2.0-py3-none-any.whl"
_EXPECTED_WHEEL_SHA256 = "070f7d03655dcdff9199bc7961a304f55e5fc7b93622b27c27e2040e5a2be30e"
_STORED_WHEEL_SETTING = "--config-settings=--build-option=--compression=stored"
_BUILDER_PYTHON = (3, 14, 10)
_BUILDER_PIP = "26.3"
_BUILD_SECONDS = 600
_BUILD_UMASK = 0o022
_SETUP_PACKAGE_PARENT_DEPTH = 4


def _probe_builder_pip(python: Path) -> tuple[tuple[int, int, int], str] | None:
    if not python.is_file():
        return None
    code = (
        "import importlib.metadata, json, sys;"
        "print(json.dumps([list(sys.version_info[:3]), importlib.metadata.version('pip')]))"
    )
    probe = subprocess.run(
        [str(python), "-I", "-B", "-c", code],
        capture_output=True,
        check=False,
        text=True,
    )
    if probe.returncode != 0:
        return None
    version_parts, pip_version = json.loads(probe.stdout)
    return (int(version_parts[0]), int(version_parts[1]), int(version_parts[2])), str(pip_version)


def _select_builder_python(packages: Path) -> str:
    try:
        pip_version: str | None = importlib.metadata.version("pip")
    except importlib.metadata.PackageNotFoundError:
        pip_version = None
    if sys.version_info[:3] == _BUILDER_PYTHON and pip_version == _BUILDER_PIP:
        return sys.executable
    candidates = [shared_tools.CHECKOUT_ROOT / shared_tools.QUALITY_ENVIRONMENT / "bin/python"]
    if len(packages.parents) >= _SETUP_PACKAGE_PARENT_DEPTH:
        candidates.insert(0, packages.parents[3] / shared_tools.QUALITY_ENVIRONMENT / "bin/python")
    for candidate in candidates:
        if _probe_builder_pip(candidate) == (_BUILDER_PYTHON, _BUILDER_PIP):
            return str(candidate)
    raise RuntimeError(
        f"building the pinned ROCm wheel requires CPython 3.14.10 and pip {_BUILDER_PIP}"
    )


def _build_once(
    work: Path, inputs: Path, source: Path, *, python_executable: str | None = None
) -> Path:
    for child in ("home", "tmp", "out"):
        (work / child).mkdir(parents=True)
    environment = {
        "PATH": os.pathsep.join(
            (str(Path(os.getenv("ROCM_PATH", "/opt/rocm")) / "bin"), "/usr/bin", "/bin")
        ),
        "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"),
        "TZ": "UTC",
        "LC_ALL": "C.UTF-8",
        "SOURCE_DATE_EPOCH": "315532800",
        "PYTHONHASHSEED": "0",
        "ROCM_SDK_TARGET_FAMILY": "gfx1151",
        "HIP_VISIBLE_DEVICES": "-1",
        "ROCR_VISIBLE_DEVICES": "-1",
        "CUDA_VISIBLE_DEVICES": "",
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_NO_INDEX": "1",
        "PIP_NO_INPUT": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        **dict.fromkeys(("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"), "http://127.0.0.1:9"),
    }
    command = [
        sys.executable if python_executable is None else python_executable,
        "-I",
        "-B",
        "-m",
        "pip",
        "wheel",
        "-v",
        "--no-deps",
        "--no-index",
        "--find-links",
        str(inputs),
        "--no-cache-dir",
        "--progress-bar",
        "off",
        _STORED_WHEEL_SETTING,
        "-w",
        str(work / "out"),
        str(source),
    ]
    with (work / "build.log").open("wb") as log:
        subprocess.run(
            command,
            cwd=work,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=_BUILD_SECONDS,
            check=True,
            umask=_BUILD_UMASK,
        )
    wheel = work / "out" / _WHEEL_NAME
    if list(wheel.parent.iterdir()) != [wheel]:
        raise RuntimeError(f"unexpected ROCm wheel output in {wheel.parent}")
    return wheel


def _normalize_work_directory(work: Path) -> None:
    """Clear any inherited POSIX default ACL so umask 022 governs wheel member permissions."""
    removexattr = getattr(os, "removexattr", None)
    if callable(removexattr):
        with contextlib.suppress(OSError):
            removexattr(work, "system.posix_acl_default")
    work.chmod(0o755)


def _require_stored_wheel(wheel: Path) -> None:
    """Fail closed if a rebuilt wheel is empty or contains any compressed member."""
    try:
        with zipfile.ZipFile(wheel) as archive:
            members = archive.infolist()
    except zipfile.BadZipFile as error:
        raise ValueError(f"rebuilt ROCm wheel is not a valid zip archive: {wheel}") from error
    if not members:
        raise ValueError(f"rebuilt ROCm wheel contains no members: {wheel}")
    compressed = sorted(
        member.filename for member in members if member.compress_type != zipfile.ZIP_STORED
    )
    if compressed:
        raise ValueError(
            "rebuilt ROCm wheel must store every member uncompressed (ZIP_STORED); "
            f"compressed members in {wheel}: {compressed}"
        )


def prepare_rocm_wheel(packages: Path, digest: str) -> None:
    """Reuse verified bytes, or build twice and compare both results with the runtime lock."""
    destination = packages / _WHEEL_NAME
    if destination.is_symlink():
        raise ValueError("ROCm wheel must be a regular file")
    if destination.exists():
        with destination.open("rb") as cached_archive:
            if hashlib.file_digest(cached_archive, "sha256").hexdigest() != digest:
                move_command = shlex.join(
                    ["mv", "-n", "--", str(destination), f"{packages.parent}/"]
                )
                raise ValueError(
                    f"cached ROCm wheel differs from the locked digest: {destination}; "
                    f"move it outside {packages} (for example: {move_command}) "
                    "and rerun ./kamerton setup --engine python_triton "
                    "(add --route cpu for CPU-only setup)"
                )
        return
    builder = _select_builder_python(packages)
    # Retain both build logs and input archives for diagnosing a mismatch.
    work = Path(tempfile.mkdtemp(prefix="rocm-wheel-", dir=packages.parent)).resolve()
    _normalize_work_directory(work)
    inputs = work / "builder-inputs"
    inputs.mkdir()
    fetch_authenticated(_SOURCE, work)
    fetch_authenticated(_BUILDER, inputs)
    for attempt in ("first", "second"):
        rebuilt_wheel = _build_once(
            work / attempt, inputs, work / _SOURCE.filename, python_executable=builder
        )
        _require_stored_wheel(rebuilt_wheel)
        with rebuilt_wheel.open("rb") as archive:
            if hashlib.file_digest(archive, "sha256").hexdigest() != digest:
                raise ValueError(
                    f"rebuilt ROCm wheel hash differs; see {rebuilt_wheel.parent.parent}"
                )
    destination.hardlink_to(rebuilt_wheel)


def prepare_packages(root: Path, packages: Path, runtime_lock: Path) -> None:
    """Fill the declared package folder during setup only; installation remains offline."""
    wheels = binary_sources(root)
    version, digest = locks.pinned_archives(runtime_lock)["rocm"]
    if f"rocm-{version}-py3-none-any.whl" != _WHEEL_NAME:
        raise ValueError("the locked ROCm version does not match the build recipe")
    if digest != _EXPECTED_WHEEL_SHA256:
        raise ValueError("the locked ROCm wheel digest does not match the approved archive")
    packages.mkdir(parents=True, exist_ok=True)
    if packages.resolve(strict=True) != packages:
        raise ValueError("package folder must be a canonical directory")
    expected = {wheel.filename for wheel in wheels} | {_WHEEL_NAME}
    unexpected = sorted(entry.name for entry in packages.iterdir() if entry.name not in expected)
    if unexpected:
        raise ValueError(f"unexpected files in Triton package folder: {unexpected}")
    prepare_rocm_wheel(packages, _EXPECTED_WHEEL_SHA256)
    for wheel in wheels:
        fetch_authenticated(wheel, packages)
