"""Offline Python package build, wheel rebuild, offline install, and custody checks."""

from __future__ import annotations

import json
import shutil
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

from .archive import (
    PackageVerifyError,
    audit_tar_archive,
    audit_wheel_archive,
    require_single_fenced_block,
    run_checked,
    run_expect_failure,
    unpack_tar_safely,
)
from .python_custody import CustodyContext, run_negative_custody_suite

_PINNED_RUNTIME_PACKAGES = ("numpy", "numpy.libs", "rfc8785", "mpmath")
_PINNED_DIST_PREFIXES = ("numpy-", "mpmath-", "rfc8785-")
_SDIST_METADATA_NAMES = frozenset({"PKG-INFO", "pyproject.toml", "README.md"})
_IGNORED_SOURCE_COPY_NAMES = frozenset({"__pycache__", ".pytest_cache", "build", "dist"})
_NUMERICS_ENV = {
    "OPENBLAS_CORETYPE": "Haswell",
    "OPENBLAS_L2_SIZE": "2048",
    "OPENBLAS_NUM_THREADS": "1",
    "NPY_DISABLE_CPU_FEATURES": "X86_V4",
}

_POSITIVE_RUNTIME_PROBE = """
import importlib.metadata
import importlib.util
import json
import numpy as np
import kamerton_canonical
from kamerton_canonical.configuration.consumed_versions import current_consumed_versions
from kamerton_canonical.optimizer.muon.codebook import muon_codebook
from kamerton_canonical.optimizer.muon.codec import MuonMomentumEncoding, decode_muon_momentum
from kamerton_canonical.optimizer.ports import optimizer_reset_prng_semantics_id
from kamerton_canonical.random_number_generation import philox4x32_10

expected_version = __EXPECTED_VERSION__
expected_consumed = json.loads(__EXPECTED_CONSUMED_JSON__)
assert kamerton_canonical.__all__ == [], kamerton_canonical.__all__
assert importlib.util.find_spec("kamerton") is None
try:
    import kamerton  # type: ignore[import-not-found]
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("import kamerton unexpectedly succeeded")

dist_meta = importlib.metadata.metadata("kamerton")
assert dist_meta["Version"] == expected_version, dist_meta["Version"]
assert dist_meta["License-Expression"] == "Apache-2.0 AND MIT", dist_meta["License-Expression"]
assert dist_meta.get("Author-email") is None, dist_meta.get("Author-email")

try:
    importlib.metadata.metadata("kamerton-canonical")
except importlib.metadata.PackageNotFoundError:
    pass
else:
    raise AssertionError("kamerton-canonical metadata unexpectedly installed")

words = philox4x32_10(counter=(0, 0, 0, 0), key=(0, 0))
assert words == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8), words
consumed = current_consumed_versions()
assert consumed.document() == expected_consumed, consumed.document()
table = muon_codebook()
assert len(table) == 255, len(table)
semantics_id = optimizer_reset_prng_semantics_id()
assert semantics_id, semantics_id

codes = np.full((2, 2), 127, dtype=np.uint8)
codes[0, 0] = 254
codes[1, 0] = 254
scales = np.ones((2, 1), dtype=np.float32)
encoding = MuonMomentumEncoding(
    parameter_role="block_up_projection_weight",
    moment_code=codes,
    moment_scale=scales,
)
decoded = decode_muon_momentum(encoding)
assert decoded.shape == (2, 2) and decoded.tolist() == [[1.0, 0.0], [1.0, 0.0]], decoded

try:
    import kamerton_canonical.runner.suite.suite_cli  # noqa: F401
except ModuleNotFoundError as exc:
    assert "witnesses" in str(exc), str(exc)
else:
    raise AssertionError("suite_cli unexpectedly imported without witnesses")

consumed_mod = __import__(
    "kamerton_canonical.configuration.consumed_versions", fromlist=["__file__"]
)
codebook_mod = __import__(
    "kamerton_canonical.optimizer.muon.codebook", fromlist=["__file__"]
)
print(
    json.dumps(
        {
            "consumed_versions_path": str(consumed_mod.__file__),
            "codebook_path": str(codebook_mod.__file__),
        }
    )
)
"""


def _clean_python_env(home_dir: Path, *, with_numerics: bool = False) -> dict[str, str]:
    home_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "HOME": str(home_dir),
        "LC_ALL": "C.UTF-8",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
        "SOURCE_DATE_EPOCH": "0",
        "TZ": "UTC",
    }
    if with_numerics:
        env.update(_NUMERICS_ENV)
    return env


_BUILD_SDIST_SNIPPET = (
    "import sys; from setuptools import build_meta; print(build_meta.build_sdist(sys.argv[1]))"
)
_BUILD_WHEEL_SNIPPET = (
    "import sys; from setuptools import build_meta; print(build_meta.build_wheel(sys.argv[1]))"
)
_CODEBOOK_SDIST_REL = "src/kamerton_canonical/optimizer/muon/muon-linear-momentum-f32-le-u32.hex"
_CODEBOOK_WHEEL_REL = "kamerton_canonical/optimizer/muon/muon-linear-momentum-f32-le-u32.hex"


@dataclass(frozen=True, slots=True)
class _PackagePayloadBytes:
    license_bytes: bytes
    notice_bytes: bytes
    consumed_bytes: bytes
    codebook_bytes: bytes


@dataclass(frozen=True, slots=True)
class _BuiltPythonArchives:
    dist_dir: Path
    summary: dict[str, object]


def _stage_clean_python_source(source_dir: Path, staged_dir: Path, *, label: str) -> Path:
    """Copy package source into stage so setuptools never writes .egg-info into the checkout."""

    def ignore_byproducts(_directory: str, entries: list[str]) -> set[str]:
        return {
            name
            for name in entries
            if name in _IGNORED_SOURCE_COPY_NAMES or name.endswith((".egg-info", ".pyc", ".pyo"))
        }

    shutil.copytree(source_dir, staged_dir, ignore=ignore_byproducts, symlinks=True)
    for entry in staged_dir.rglob("*"):
        if entry.is_symlink():
            raise PackageVerifyError(f"{label}: package source tree contains symlink: {entry.name}")
    return staged_dir


def _build_sdist(
    source_dir: Path,
    staged_dir: Path,
    out_dir: Path,
    home_dir: Path,
    *,
    label: str,
) -> Path:
    clean_source = _stage_clean_python_source(source_dir, staged_dir, label=label)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_checked(
        [sys.executable, "-B", "-c", _BUILD_SDIST_SNIPPET, str(out_dir)],
        cwd=clean_source,
        env=_clean_python_env(home_dir),
        label=label,
    )
    filename = result.stdout.strip().splitlines()[-1]
    return out_dir / filename


def _build_wheel_from_sdist(
    sdist_path: Path,
    unpack_dir: Path,
    out_dir: Path,
    home_dir: Path,
    *,
    label: str,
) -> Path:
    unpacked = unpack_tar_safely(sdist_path, unpack_dir, label=label)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_checked(
        [sys.executable, "-B", "-c", _BUILD_WHEEL_SNIPPET, str(out_dir)],
        cwd=unpacked,
        env=_clean_python_env(home_dir),
        label=label,
    )
    filename = result.stdout.strip().splitlines()[-1]
    return out_dir / filename


def _create_venv(venv_dir: Path, home_dir: Path, *, seed_runtime_deps: bool) -> Path:
    env = _clean_python_env(home_dir)
    run_checked(
        [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
        cwd=venv_dir.parent,
        env=env,
        label=f"create venv {venv_dir.name}",
    )
    venv_python = venv_dir / "bin/python"
    if seed_runtime_deps:
        source_purelib = Path(sysconfig.get_path("purelib"))
        target_purelib = Path(
            run_checked(
                [str(venv_python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                cwd=venv_dir.parent,
                env=env,
                label=f"query purelib {venv_dir.name}",
            ).stdout.strip()
        )
        _symlink_pinned_runtime_deps(source_purelib, target_purelib)
    return venv_python


def _symlink_pinned_runtime_deps(source_purelib: Path, target_purelib: Path) -> None:
    for entry_name in _PINNED_RUNTIME_PACKAGES:
        source_entry = source_purelib / entry_name
        if not source_entry.exists():
            raise PackageVerifyError(
                f"Pinned runtime package missing from active venv: {entry_name}"
            )
        (target_purelib / entry_name).symlink_to(source_entry)
    for prefix in _PINNED_DIST_PREFIXES:
        matches = sorted(source_purelib.glob(f"{prefix}*.dist-info"))
        if len(matches) != 1:
            raise PackageVerifyError(
                f"Expected 1 dist-info matching {prefix}* in {source_purelib}; found {len(matches)}"
            )
        (target_purelib / matches[0].name).symlink_to(matches[0])


def _install_offline_and_check_negative(
    stage: Path,
    dist_dir: Path,
    version: str,
) -> Path:
    home_dir = stage / "py-home"
    venv_python = _create_venv(stage / "venv", home_dir, seed_runtime_deps=True)
    venv_unseeded = _create_venv(stage / "venv-unseeded", home_dir, seed_runtime_deps=False)
    env = _clean_python_env(home_dir)
    run_checked(
        [
            sys.executable,
            "-B",
            "-m",
            "pip",
            "--python",
            str(venv_python),
            "install",
            "--no-index",
            "--find-links",
            str(dist_dir),
            "--no-cache-dir",
            f"kamerton=={version}",
        ],
        cwd=stage,
        env=env,
        label="offline pip install kamerton",
    )
    run_expect_failure(
        [
            sys.executable,
            "-B",
            "-m",
            "pip",
            "--python",
            str(venv_unseeded),
            "install",
            "--no-index",
            "--find-links",
            str(dist_dir),
            "--no-cache-dir",
            f"kamerton=={version}",
        ],
        cwd=stage,
        env=env,
        label="offline pip negative control without pinned runtime dependencies",
        expected_text="No matching distribution found",
    )
    run_expect_failure(
        [
            sys.executable,
            "-B",
            "-m",
            "pip",
            "--python",
            str(venv_unseeded),
            "install",
            "--no-index",
            "--find-links",
            str(dist_dir),
            "--no-cache-dir",
            f"kamerton-canonical=={version}",
        ],
        cwd=stage,
        env=env,
        label="offline pip negative control for unexpected kamerton-canonical distribution",
        expected_text=f"No matching distribution found for kamerton-canonical=={version}",
    )
    return venv_python


def _run_readme_example(
    root: Path,
    venv_python: Path,
    run_dir: Path,
    home_dir: Path,
) -> None:
    env = _clean_python_env(home_dir, with_numerics=True)
    readme_example = require_single_fenced_block(root / "canonical-reference/README.md", "python")
    readme_out = run_checked(
        [str(venv_python), "-B", "-c", readme_example],
        cwd=run_dir,
        env=env,
        label="canonical-reference README python example",
    ).stdout.splitlines()
    expected_lines = [
        "['6627e8d5', 'e169c58d', 'bc57ac4c', '9b00dbd8']",
        "0.3990464210510254",
        "0x3dcd 0.10009765625",
    ]
    if readme_out != expected_lines:
        raise PackageVerifyError(
            "canonical-reference README example output differed: "
            f"{readme_out!r} != {expected_lines!r}"
        )


def _build_and_audit_sdist(
    root: Path,
    stage: Path,
    version: str,
    payloads: _PackagePayloadBytes,
) -> tuple[Path, tuple[str, ...]]:
    home_dir = stage / "py-home"
    sdist_dir = stage / "py-sdist"
    sdist_path = _build_sdist(
        root / "canonical-reference",
        stage / "py-src-kamerton",
        sdist_dir,
        home_dir,
        label="build kamerton sdist",
    )
    sdist_members = audit_tar_archive(
        sdist_path,
        f"kamerton-{version}/",
        {
            "LICENSE": payloads.license_bytes,
            "NOTICE": payloads.notice_bytes,
            "src/kamerton_canonical/configuration/consumed-versions.json": payloads.consumed_bytes,
            _CODEBOOK_SDIST_REL: payloads.codebook_bytes,
        },
        label="kamerton sdist",
        metadata_names=_SDIST_METADATA_NAMES,
    )
    return sdist_path, sdist_members


def _build_and_audit_wheel(
    stage: Path,
    sdist_path: Path,
    payloads: _PackagePayloadBytes,
) -> tuple[Path, tuple[str, ...]]:
    home_dir = stage / "py-home"
    dist_dir = stage / "py-dist"
    wheel_path = _build_wheel_from_sdist(
        sdist_path,
        stage / "py-unpack-kamerton",
        dist_dir,
        home_dir,
        label="build kamerton wheel from sdist",
    )
    wheel_members = audit_wheel_archive(
        wheel_path,
        {
            "*.dist-info/licenses/LICENSE": payloads.license_bytes,
            "*.dist-info/licenses/NOTICE": payloads.notice_bytes,
            "kamerton_canonical/configuration/consumed-versions.json": payloads.consumed_bytes,
            _CODEBOOK_WHEEL_REL: payloads.codebook_bytes,
        },
        label="kamerton wheel",
    )
    return dist_dir, wheel_members


def _build_and_audit_python_archives(
    root: Path,
    stage: Path,
    version: str,
    payloads: _PackagePayloadBytes,
) -> _BuiltPythonArchives:
    sdist_path, sdist_members = _build_and_audit_sdist(root, stage, version, payloads)
    dist_dir, wheel_members = _build_and_audit_wheel(stage, sdist_path, payloads)
    return _BuiltPythonArchives(
        dist_dir=dist_dir,
        summary={
            "kamerton_sdist_files": list(sdist_members),
            "kamerton_wheel_files": list(wheel_members),
        },
    )


def verify_python_packages(root: Path, stage: Path, version: str) -> dict[str, object]:
    """Build, audit, install offline, and verify the single Python kamerton package."""
    payloads = _PackagePayloadBytes(
        license_bytes=(root / "LICENSE").read_bytes(),
        notice_bytes=(root / "NOTICE").read_bytes(),
        consumed_bytes=(root / "spec/assets/consumed-versions.json").read_bytes(),
        codebook_bytes=(
            root / "spec/optimizer-codebooks/muon-linear-momentum-f32-le-u32.hex"
        ).read_bytes(),
    )
    archives = _build_and_audit_python_archives(root, stage, version, payloads)
    home_dir = stage / "py-home"
    venv_python = _install_offline_and_check_negative(stage, archives.dist_dir, version)
    run_dir = stage / "py-run"
    run_dir.mkdir(parents=True, exist_ok=True)
    _run_readme_example(root, venv_python, run_dir, home_dir)

    probe_source = _POSITIVE_RUNTIME_PROBE.replace("__EXPECTED_VERSION__", repr(version)).replace(
        "__EXPECTED_CONSUMED_JSON__", repr(payloads.consumed_bytes.decode("utf-8"))
    )
    runtime_env = _clean_python_env(home_dir, with_numerics=True)
    probe_out = json.loads(
        run_checked(
            [str(venv_python), "-B", "-c", probe_source],
            cwd=run_dir,
            env=runtime_env,
            label="python installed runtime positive checks",
        ).stdout
    )
    run_negative_custody_suite(
        CustodyContext(stage=stage, venv_python=venv_python, run_dir=run_dir, env=runtime_env),
        Path(probe_out["consumed_versions_path"]),
        Path(probe_out["codebook_path"]),
    )
    return archives.summary
