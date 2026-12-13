"""Identity-scoped AMD choice caching; HOST import never imports or initializes JAX."""

import atexit
import ctypes
import importlib.metadata
import os
import platform
import re
import sys
import time
from collections.abc import Callable, Collection
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Protocol, cast

from . import autotune_policy as policy

_HIP_DEVICE_ORDINAL = 9  # hipPointer_attribute, pinned installed hip/driver_types.h.
_PACKAGES = ("jax", "jaxlib", "jax-rocm10-plugin", "jax-rocm10-pjrt")
_GPU_LIBRARY = re.compile(
    r"(?:lib(?:amdhip64|hipblaslt|MIOpen|rocblas|amd_comgr|hsa-runtime64)\.so|xla_rocm_plugin\.so)"
)
_PCI = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\Z")
_MAP_FIELDS = 6
_LOCK = RLock()
# The project's tuning store, which the harness sets identically for checked and timed runs.
TUNING_STORE_SETTING = "KAMERTON_TUNING_STORE"


class Configuration(Protocol):
    def update(self, name: str, value: object) -> None: ...


class _Array(Protocol):
    def devices(self) -> Collection[object]: ...
    def unsafe_buffer_pointer(self) -> int: ...
    def __dlpack_device__(self) -> tuple[object, int]: ...


@dataclass(frozen=True, slots=True)
class CacheObservation:
    """An attempted policy configuration, never a runtime repeatability verdict."""

    assessment: str
    namespace: Path | None
    reason: str | None


@dataclass(slots=True)
class _State:
    device: object | None = None
    observation: CacheObservation = CacheObservation("not_assessed", None, "no GPU anchor admitted")


_STATE = _State()


def observation() -> CacheObservation:
    """Expose the concrete absence reason independently of public report schemas."""
    return _STATE.observation


def _loaded_libraries() -> tuple[Path, ...]:
    paths: set[Path] = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == _MAP_FIELDS and fields[5].startswith("/"):
            path = Path(fields[5])
            if _GPU_LIBRARY.match(path.name):
                if path.stat().st_ino != int(fields[4]):
                    raise OSError("loaded GPU library inode differs from its pathname")
                paths.add(path)
    return tuple(sorted(paths))


def _one_library(paths: tuple[Path, ...], prefix: str) -> Path:
    matches = [path for path in paths if path.name.startswith(prefix)]
    if len(matches) != 1 or not matches[0].is_file():
        raise OSError(f"expected one actually loaded {prefix} library")
    return matches[0]


def _hip_function(
    library: ctypes.CDLL, name: str, arguments: tuple[type[object], ...]
) -> Callable[..., int]:
    function = getattr(library, name)
    function.argtypes, function.restype = arguments, ctypes.c_int
    return cast(Callable[..., int], function)


def _hip_identity(library_path: Path, pointer: int) -> dict[str, object]:
    # RTLD_NOLOAD refuses provider substitution or initialization by dlopen.
    library = ctypes.CDLL(str(library_path), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    ordinal = ctypes.c_int(-1)
    query = _hip_function(
        library, "hipPointerGetAttribute", (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)
    )
    if query(ctypes.byref(ordinal), _HIP_DEVICE_ORDINAL, ctypes.c_void_p(pointer)) != 0:
        raise OSError("selected JAX allocation did not expose its HIP device ordinal")
    uuid, pci = ctypes.create_string_buffer(16), ctypes.create_string_buffer(32)
    for name, target in (("hipDeviceGetUuid", uuid), ("hipDeviceGetPCIBusId", pci)):
        arguments: tuple[type[object], ...] = (ctypes.c_void_p, ctypes.c_int)
        values: tuple[object, ...] = (target, ordinal.value)
        if name == "hipDeviceGetPCIBusId":
            arguments = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
            values = (target, len(target), ordinal.value)
        if _hip_function(library, name, arguments)(*values) != 0:
            raise OSError(f"selected HIP device identity query failed: {name}")
    bus = pci.value.decode("ascii").lower()
    if not any(uuid.raw) or _PCI.fullmatch(bus) is None or ordinal.value < 0:
        raise OSError("selected HIP device lacks a trustworthy UUID/PCI identity")
    versions: dict[str, int] = {}
    for name in ("hipDriverGetVersion", "hipRuntimeGetVersion"):
        version = ctypes.c_int()
        if _hip_function(library, name, (ctypes.c_void_p,))(ctypes.byref(version)) != 0:
            raise OSError(f"loaded HIP version query failed: {name}")
        if version.value <= 0:
            raise OSError("loaded HIP returned an invalid version")
        versions[name] = version.value
    return {"uuid": uuid.raw.hex(), "pci": bus, "hip_versions": versions}


def _driver_identity(bus: str) -> dict[str, str]:
    pci = Path("/sys/bus/pci/devices") / bus
    if (pci / "driver").resolve(strict=True).name != "amdgpu":
        raise OSError("selected HIP PCI device is not bound to the loaded amdgpu driver")
    note = Path("/sys/module/amdgpu/notes/.note.gnu.build-id")
    if not note.read_bytes():
        raise OSError("loaded amdgpu driver build identity is unavailable")
    return {"kernel": platform.release(), "amdgpu_build_note_sha256": policy.file_digest(note)}


def _context(array: _Array, device: object) -> dict[str, object]:
    paths = _loaded_libraries()
    hip = _one_library(paths, "libamdhip64.so")
    _one_library(paths, "xla_rocm_plugin.so")
    _one_library(paths, "libhipblaslt.so")
    _one_library(paths, "libMIOpen.so")
    identity = _hip_identity(hip, array.unsafe_buffer_pointer())
    packages = {name: importlib.metadata.version(name) for name in _PACKAGES}
    target = {name: getattr(device, name, None) for name in ("device_kind", "compute_capability")}
    if any(type(value) is not str or not value for value in target.values()):
        raise OSError("selected JAX device did not expose its actual target identity")
    root = Path(__file__).resolve().parents[6]
    libraries = {str(path): policy.file_digest(path) for path in paths}
    if paths != _loaded_libraries():
        raise OSError("loaded GPU library identities changed during cache admission")
    return {
        "device": identity,
        "target": target,
        "driver": _driver_identity(str(identity["pci"])),
        "loaded_gpu_libraries": libraries,
        "packages": packages,
        "python": (platform.python_implementation(), platform.python_version()),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "locks": {
            name: policy.file_digest(root / "requirements" / name)
            for name in ("python_jax-rocm-runtime.lock.txt", "quality.lock.txt")
        },
    }


def _cache_root() -> Path:
    """The project tuning store's JAX directory; the store defaults to the user cache."""
    declared = os.environ.get(TUNING_STORE_SETTING)
    store = (
        Path(declared)
        if declared
        else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kamerton"
    )
    policy.trusted_directory(store)
    return store / "jax-autotune"


def retain_observation() -> None:
    """Retain actual entry identities at exit; file existence is not reuse proof."""
    namespace = _STATE.observation.namespace
    if namespace is None:
        return
    try:
        directory = namespace / "observations"
        policy.trusted_directory(directory)
        payload = policy.context_bytes(
            {
                "assessment": "not_assessed",
                "reason": "two-process tuning-choice reload and output comparison not observed",
                "choice_entries": policy.choice_inventory(namespace),
            }
        )
        policy.write_once(directory / f"{time.time_ns()}-{os.getpid()}.json", payload)
    except OSError as error:
        print(f"JAX tuning cache observation could not be retained: {error}", file=sys.stderr)


def prepare_gpu_array(value: object, configuration: Configuration) -> None:
    """Configure caching at native admission, before ordinary project compilations."""
    array = cast(_Array, value)
    device_type, _ordinal = array.__dlpack_device__()
    if getattr(device_type, "name", None) != "kDLROCM":
        return
    devices = tuple(array.devices())
    if len(devices) != 1:
        raise ValueError("JAX tuning requires one authenticated selected ROCm device")
    policy.require_tuning_on(os.environ)
    with _LOCK:
        if _STATE.device is not None:
            if _STATE.device != devices[0]:
                raise ValueError("JAX tuning cache admits one selected GPU context per process")
            return
        _STATE.device = devices[0]
        try:
            namespace = policy.select_namespace(_cache_root(), _context(array, devices[0]))
            configuration.update("jax_enable_compilation_cache", True)
            configuration.update("jax_compilation_cache_dir", str(namespace))
            configuration.update("jax_persistent_cache_enable_xla_caches", policy.CHOICE_CACHE)
        except (
            OSError,
            AttributeError,
            ValueError,
            RuntimeError,
            importlib.metadata.PackageNotFoundError,
        ) as error:
            # Replay is admission, not a cache preference: no unverified retuning fallback.
            if os.environ.get("KAMERTON_TUNING_PHASE") == "replay":
                raise RuntimeError("JAX saved-choice replay could not be admitted") from error
            for name, setting in (
                ("jax_enable_compilation_cache", False),
                ("jax_persistent_cache_enable_xla_caches", None),
            ):
                # Unsupported cache API never authorizes disabling autotuning.
                with suppress(AttributeError):
                    configuration.update(name, setting)
            _STATE.observation = CacheObservation("not_assessed", None, str(error))
            print(
                f"JAX autotuning stays ON; persistent reuse not_assessed: {error}", file=sys.stderr
            )
        else:
            _STATE.observation = CacheObservation("not_assessed", namespace, None)
            atexit.register(retain_observation)
