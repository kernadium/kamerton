"""Fail-closed container/release quality verifier for NUMERICS-001 pinned_generation_profile.

Every data entry in ``spec/decisions/NUMERICS-001.json`` ->
``normative_value.pinned_generation_profile`` is compared against the actual installed Python/NumPy
environment, lockfiles, OpenBLAS shared library, canonical suite authority, and gate environment.
This is a container/release quality check (invoked by ``verify-languages --release`` and
``kamerton_quality check-numerics-profile``), not a generator preflight inside
``canonical-reference/src``. Any unknown or unchecked key inside ``pinned_generation_profile``
fails closed.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .decision_contract_errors import DecisionContractError
from .decision_contracts import load_canonical_object

NUMERICS_DECISION_PATH = Path("spec/decisions/NUMERICS-001.json")
SUITE_AUTHORITY_PATH = Path(
    "canonical-reference/src/kamerton_canonical/runner/suite/suite_authority.py"
)
PYLOCK_PATH = Path("pylock.toml")
QUALITY_LOCK_PATH = Path("requirements/quality.lock.txt")
QUALITY_GATES_PATH = Path("spec/quality-gates.json")

_PROFILE_KEYS = frozenset(
    {
        "blas_build",
        "blas_library",
        "blas_runtime",
        "controls",
        "cpython",
        "dispatch",
        "glibc",
        "numpy",
        "profile_id",
        "requirements",
        "scope",
    }
)
_BLAS_LIBRARY_KEYS = frozenset({"byte_count", "path", "sha256"})
_CONTROL_KEYS = frozenset(
    {
        "ATEN_CPU_CAPABILITY",
        "DNNL_MAX_CPU_ISA",
        "GLIBC_TUNABLES",
        "NPY_DISABLE_CPU_FEATURES",
        "OPENBLAS_CORETYPE",
        "OPENBLAS_L2_SIZE",
        "OPENBLAS_NUM_THREADS",
    }
)
_DISPATCH_KEYS = frozenset({"add_float64", "exp_float64", "log_float64"})
_CONFLICTING_THREAD_VARS = (
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_QUALITY_LOCK_NUMPY_RE = re.compile(r"^numpy==([A-Za-z0-9_.+-]+)\b", flags=re.MULTILINE)
_PROBE_TIMEOUT_SECONDS = 30

_ISOLATED_PROBE_SCRIPT = """
import ctypes, hashlib, importlib.metadata, json, os, sys
from pathlib import Path
import numpy as np

if "torch" in sys.modules:
    raise RuntimeError("torch must not be loaded in canonical probe")
cfg = np.__config__.CONFIG["Build Dependencies"]["blas"]
provider = str(cfg["name"])
version = str(cfg["version"])
blas_build = str(cfg["openblas configuration"])
lib_dir = Path(np.__file__).resolve().parent.parent / "numpy.libs"
libs = sorted(p for p in lib_dir.glob("*openblas*.so*") if p.is_file() and not p.is_symlink())
if len(libs) != 1:
    raise RuntimeError(f"expected 1 bundled OpenBLAS library, found {len(libs)}")
lib_path = libs[0]
lib_bytes = lib_path.read_bytes()
cdll = ctypes.CDLL(str(lib_path))
get_core = cdll["scipy_openblas_get_corename64_"]
get_core.restype = ctypes.c_char_p
core = get_core().decode("ascii")
get_threads = cdll["scipy_openblas_get_num_threads64_"]
get_threads.restype = ctypes.c_int
threads = int(get_threads())
libc = ctypes.CDLL(None)
get_libc = libc["gnu_get_libc_version"]
get_libc.restype = ctypes.c_char_p
glibc = get_libc().decode("ascii")
info = np.lib.introspect.opt_func_info(func_name="^(add|exp|log)$", signature="float64")
dispatch = {
    "add_float64": str(info["add"]["ddd"]["current"]),
    "exp_float64": str(info["exp"]["dd"]["current"]),
    "log_float64": str(info["log"]["dd"]["current"]),
}
bits = np.asarray([1], dtype=np.uint64)
product = np.multiply(bits.view(np.float64), np.asarray([2.0], dtype=np.float64))
if int(product.view(np.uint64).item()) != 2:
    raise RuntimeError("MXCSR subnormal negative control failed")
l2_size = os.environ.get("OPENBLAS_L2_SIZE", "")
thread_label = "one thread" if threads == 1 else f"{threads} threads"
print(json.dumps({
    "implementation": sys.implementation.name,
    "cpython": f"{sys.version_info.major}.{sys.version_info.minor}",
    "numpy": importlib.metadata.version("numpy"),
    "glibc": glibc,
    "blas_build": blas_build,
    "blas_library_path": f"numpy.libs/{lib_path.name}",
    "blas_library_byte_count": len(lib_bytes),
    "blas_library_sha256": hashlib.sha256(lib_bytes).hexdigest(),
    "blas_runtime": f"{provider} {version}; {core}; assumed L2 size {l2_size} KB; {thread_label}",
    "dispatch": dispatch,
}))
"""


@dataclass(frozen=True, slots=True)
class InstalledNumericsProfile:
    """Observed installed files and runtime properties matching pinned_generation_profile."""

    implementation: str
    profile_id: str
    cpython: str
    numpy: str
    pylock_numpy: str
    quality_lock_numpy: str
    glibc: str
    blas_build: str
    blas_library_path: str
    blas_library_byte_count: int
    blas_library_sha256: str
    blas_runtime: str
    controls: Mapping[str, str | None]
    dispatch: Mapping[str, str]


def _require_str(mapping: Mapping[str, object], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise DecisionContractError("NUMERICS_PROFILE_SCHEMA", f"{context}.{key} must be nonempty")
    return value


def _extract_profile(document: Mapping[str, object]) -> Mapping[str, object]:
    if document.get("decision_id") != "NUMERICS-001":
        raise DecisionContractError("NUMERICS_PROFILE_SCHEMA", "document is not NUMERICS-001")
    normative = document.get("normative_value")
    if not isinstance(normative, dict):
        raise DecisionContractError("NUMERICS_PROFILE_SCHEMA", "normative_value must be an object")
    profile = normative.get("pinned_generation_profile")
    if not isinstance(profile, dict):
        raise DecisionContractError(
            "NUMERICS_PROFILE_SCHEMA", "pinned_generation_profile must be an object"
        )
    keys = frozenset(profile)
    extra = sorted(keys - _PROFILE_KEYS)
    missing = sorted(_PROFILE_KEYS - keys)
    if extra:
        raise DecisionContractError(
            "NUMERICS_PROFILE_UNCHECKED_KEY",
            f"pinned_generation_profile carries unchecked keys: {extra}",
        )
    if missing:
        raise DecisionContractError(
            "NUMERICS_PROFILE_SCHEMA", f"pinned_generation_profile missing required keys: {missing}"
        )
    return cast(Mapping[str, object], profile)


def _extract_controls(profile: Mapping[str, object]) -> dict[str, str | None]:
    raw_controls = profile.get("controls")
    if not isinstance(raw_controls, dict) or frozenset(raw_controls) != _CONTROL_KEYS:
        raise DecisionContractError("NUMERICS_PROFILE_SCHEMA", "controls keys differ from contract")
    controls: dict[str, str | None] = {}
    for name, value in cast(Mapping[str, object], raw_controls).items():
        if value is not None and (not isinstance(value, str) or not value):
            raise DecisionContractError(
                "NUMERICS_PROFILE_SCHEMA", f"controls.{name} must be nonempty string or null"
            )
        controls[name] = value
    return controls


def _read_suite_profile_id(repository_root: Path) -> str:
    path = repository_root / SUITE_AUTHORITY_PATH
    if path.is_symlink() or not path.is_file():
        raise DecisionContractError("NUMERICS_PROFILE_FILE", f"missing {SUITE_AUTHORITY_PATH}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "CANONICAL_NUMERICS_ID"
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and node.value.value
        ):
            return node.value.value
    raise DecisionContractError(
        "NUMERICS_PROFILE_FILE", "CANONICAL_NUMERICS_ID not found in suite_authority.py"
    )


def _read_pylock_numpy_version(repository_root: Path) -> str:
    path = repository_root / PYLOCK_PATH
    if path.is_symlink() or not path.is_file():
        raise DecisionContractError("NUMERICS_PROFILE_FILE", f"missing {PYLOCK_PATH}")
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    packages = document.get("packages")
    if not isinstance(packages, list):
        raise DecisionContractError("NUMERICS_PROFILE_FILE", "pylock.toml has no [[packages]] list")
    versions = [
        cast(str, entry["version"])
        for entry in packages
        if isinstance(entry, dict)
        and entry.get("name") == "numpy"
        and isinstance(entry.get("version"), str)
    ]
    if len(versions) != 1:
        raise DecisionContractError(
            "NUMERICS_PROFILE_FILE", f"pylock.toml has {len(versions)} numpy entries, expected 1"
        )
    return versions[0]


def _read_quality_lock_numpy_version(repository_root: Path) -> str:
    path = repository_root / QUALITY_LOCK_PATH
    if path.is_symlink() or not path.is_file():
        raise DecisionContractError("NUMERICS_PROFILE_FILE", f"missing {QUALITY_LOCK_PATH}")
    matches = _QUALITY_LOCK_NUMPY_RE.findall(path.read_text(encoding="utf-8"))
    if len(matches) != 1:
        raise DecisionContractError(
            "NUMERICS_PROFILE_FILE",
            f"{QUALITY_LOCK_PATH} has {len(matches)} numpy pins, expected 1",
        )
    return cast(str, matches[0])


def _read_gate_controls(repository_root: Path) -> dict[str, str | None]:
    path = repository_root / QUALITY_GATES_PATH
    if path.is_symlink() or not path.is_file():
        raise DecisionContractError("NUMERICS_PROFILE_FILE", f"missing {QUALITY_GATES_PATH}")
    document = cast(Mapping[str, object], json.loads(path.read_text(encoding="utf-8")))
    components = cast(list[Mapping[str, object]], document.get("components", []))
    canonical = next(
        (row for row in components if row.get("component_id") == "canonical_reference"), None
    )
    if canonical is None:
        raise DecisionContractError("NUMERICS_PROFILE_FILE", "canonical_reference gate missing")
    gates = cast(Mapping[str, object], canonical["gates"])
    test_commands = cast(list[list[str]], gates["test"])
    argv = test_commands[0]
    if not argv or argv[0] != "env":
        raise DecisionContractError(
            "NUMERICS_PROFILE_FILE", "canonical test gate lacks env wrapper"
        )
    observed: dict[str, str | None] = {}
    index = 1
    while index < len(argv):
        token = argv[index]
        if token == "-u" and index + 1 < len(argv):
            name = argv[index + 1]
            if name in _CONTROL_KEYS:
                observed[name] = None
            index += 2
            continue
        if "=" in token:
            name, value = token.split("=", 1)
            if name in _CONTROL_KEYS:
                observed[name] = value
            index += 1
            continue
        break
    return observed


def _isolated_env(controls: Mapping[str, str | None]) -> dict[str, str]:
    env = dict(os.environ)
    for key in tuple(env):
        if (
            key.startswith(("OPENBLAS_", "PYTHON"))
            or key in _CONFLICTING_THREAD_VARS
            or key in _CONTROL_KEYS
        ):
            env.pop(key)
    env.update({name: value for name, value in controls.items() if value is not None})
    env["LC_ALL"] = "C.UTF-8"
    env["TZ"] = "UTC"
    return env


def _run_isolated_runtime_probe(
    python_executable: Path, controls: Mapping[str, str | None]
) -> Mapping[str, object]:
    completed = subprocess.run(
        [str(python_executable), "-I", "-B", "-c", _ISOLATED_PROBE_SCRIPT],
        cwd=tempfile.gettempdir(),
        env=_isolated_env(controls),
        capture_output=True,
        text=True,
        check=False,
        timeout=_PROBE_TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown probe error"
        raise DecisionContractError("NUMERICS_PROFILE_PROBE", detail)
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise DecisionContractError(
            "NUMERICS_PROFILE_PROBE", f"invalid probe JSON: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise DecisionContractError("NUMERICS_PROFILE_PROBE", "probe payload must be a JSON object")
    return cast(Mapping[str, object], payload)


def probe_installed_numerics_profile(
    repository_root: Path,
    controls: Mapping[str, str | None],
    *,
    python_executable: Path | None = None,
) -> InstalledNumericsProfile:
    """Inspect repository lockfiles, gate env, and fresh isolated NumPy/OpenBLAS runtime."""

    root = repository_root.resolve(strict=True)
    executable = python_executable if python_executable is not None else Path(sys.executable)
    probe = _run_isolated_runtime_probe(executable, controls)
    raw_dispatch = probe.get("dispatch")
    if not isinstance(raw_dispatch, dict):
        raise DecisionContractError("NUMERICS_PROFILE_PROBE", "probe dispatch must be an object")
    return InstalledNumericsProfile(
        implementation=str(probe["implementation"]),
        profile_id=_read_suite_profile_id(root),
        cpython=str(probe["cpython"]),
        numpy=str(probe["numpy"]),
        pylock_numpy=_read_pylock_numpy_version(root),
        quality_lock_numpy=_read_quality_lock_numpy_version(root),
        glibc=str(probe["glibc"]),
        blas_build=str(probe["blas_build"]),
        blas_library_path=str(probe["blas_library_path"]),
        blas_library_byte_count=int(cast(int, probe["blas_library_byte_count"])),
        blas_library_sha256=str(probe["blas_library_sha256"]),
        blas_runtime=str(probe["blas_runtime"]),
        controls=_read_gate_controls(root),
        dispatch={
            str(key): str(val) for key, val in cast(Mapping[str, object], raw_dispatch).items()
        },
    )


def _compare_scalar(field: str, expected: object, observed: object) -> None:
    if observed != expected:
        raise DecisionContractError(
            "NUMERICS_PROFILE_DRIFT",
            f"pinned_generation_profile.{field} declares {expected!r}, observed {observed!r}",
        )


def _validate_blas_library(
    profile: Mapping[str, object], observed: InstalledNumericsProfile
) -> None:
    raw_lib = profile.get("blas_library")
    if not isinstance(raw_lib, dict) or frozenset(raw_lib) != _BLAS_LIBRARY_KEYS:
        raise DecisionContractError("NUMERICS_PROFILE_SCHEMA", "blas_library keys differ")
    library = cast(Mapping[str, object], raw_lib)
    expected_path = _require_str(library, "path", "blas_library")
    expected_bytes = library.get("byte_count")
    if type(expected_bytes) is not int or expected_bytes <= 0:
        raise DecisionContractError(
            "NUMERICS_PROFILE_SCHEMA", "blas_library.byte_count must be positive int"
        )
    expected_sha = _require_str(library, "sha256", "blas_library")
    if _SHA256_RE.fullmatch(expected_sha) is None:
        raise DecisionContractError("NUMERICS_PROFILE_SCHEMA", "blas_library.sha256 is invalid")
    _compare_scalar("blas_library.path", expected_path, observed.blas_library_path)
    _compare_scalar("blas_library.byte_count", expected_bytes, observed.blas_library_byte_count)
    _compare_scalar("blas_library.sha256", expected_sha, observed.blas_library_sha256)


def _validate_dispatch(profile: Mapping[str, object], observed: InstalledNumericsProfile) -> None:
    raw_dispatch = profile.get("dispatch")
    if not isinstance(raw_dispatch, dict) or frozenset(raw_dispatch) != _DISPATCH_KEYS:
        raise DecisionContractError("NUMERICS_PROFILE_SCHEMA", "dispatch keys differ")
    for name in sorted(_DISPATCH_KEYS):
        expected = _require_str(cast(Mapping[str, object], raw_dispatch), name, "dispatch")
        _compare_scalar(f"dispatch.{name}", expected, observed.dispatch.get(name))


def _validate_prose_fields(profile: Mapping[str, object]) -> None:
    requirements = profile.get("requirements")
    if (
        not isinstance(requirements, list)
        or not requirements
        or not all(isinstance(item, str) and bool(item) for item in requirements)
    ):
        raise DecisionContractError(
            "NUMERICS_PROFILE_SCHEMA", "requirements must be a nonempty string list"
        )
    _require_str(profile, "scope", "pinned_generation_profile")


def validate_numerics_profile_against_observation(
    document: Mapping[str, object], observed: InstalledNumericsProfile
) -> None:
    """Compare every field of NUMERICS-001 pinned_generation_profile against observed files."""

    profile = _extract_profile(document)
    _validate_prose_fields(profile)
    controls = _extract_controls(profile)
    if observed.implementation != "cpython":
        raise DecisionContractError(
            "NUMERICS_PROFILE_DRIFT",
            f"pinned generation requires CPython, observed {observed.implementation!r}",
        )
    expected_numpy = _require_str(profile, "numpy", "pinned_generation_profile")
    _compare_scalar(
        "profile_id", _require_str(profile, "profile_id", "profile"), observed.profile_id
    )
    _compare_scalar("cpython", _require_str(profile, "cpython", "profile"), observed.cpython)
    _compare_scalar("numpy (installed)", expected_numpy, observed.numpy)
    _compare_scalar("numpy (pylock.toml)", expected_numpy, observed.pylock_numpy)
    _compare_scalar("numpy (quality.lock.txt)", expected_numpy, observed.quality_lock_numpy)
    _compare_scalar("glibc", _require_str(profile, "glibc", "profile"), observed.glibc)
    _compare_scalar(
        "blas_build", _require_str(profile, "blas_build", "profile"), observed.blas_build
    )
    _compare_scalar(
        "blas_runtime", _require_str(profile, "blas_runtime", "profile"), observed.blas_runtime
    )
    _compare_scalar("controls (quality-gates.json)", controls, dict(observed.controls))
    _validate_blas_library(profile, observed)
    _validate_dispatch(profile, observed)


def validate_numerics_generation_profile(
    repository_root: Path,
    *,
    decision_path: Path | None = None,
    python_executable: Path | None = None,
) -> InstalledNumericsProfile:
    """Load NUMERICS-001.json and fail closed if any profile field differs from installed files."""

    root = repository_root.resolve(strict=True)
    target = decision_path if decision_path is not None else root / NUMERICS_DECISION_PATH
    document, _identity = load_canonical_object(target)
    profile = _extract_profile(document)
    controls = _extract_controls(profile)
    observed = probe_installed_numerics_profile(root, controls, python_executable=python_executable)
    validate_numerics_profile_against_observation(document, observed)
    return observed


def _run_cli(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    decision = cast(Path | None, arguments.decision)
    observed = validate_numerics_generation_profile(root, decision_path=decision)
    print(
        f"numerics profile passed: profile_id={observed.profile_id} "
        f"cpython={observed.cpython} numpy={observed.numpy} glibc={observed.glibc}"
    )
    return 0


def register_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = commands.add_parser("check-numerics-profile")
    parser.add_argument("--repository-root", type=Path, default=Path())
    parser.add_argument("--decision", type=Path, default=None)
    parser.set_defaults(handler=_run_cli)


__all__ = [
    "NUMERICS_DECISION_PATH",
    "InstalledNumericsProfile",
    "probe_installed_numerics_profile",
    "register_commands",
    "validate_numerics_generation_profile",
    "validate_numerics_profile_against_observation",
]
