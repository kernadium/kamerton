"""Repository CLI command for the known-allocation per-process DRM fdinfo GPU memory probe."""

from __future__ import annotations

import argparse
import ctypes
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject, require_integer
from ..storage.store import FileStore
from .steady_step_memory import (
    ProcessDrmSample,
    read_process_drm_memory,
    read_process_high_water,
    reset_process_high_water,
)

_DEFAULT_ALLOCATION_MIB = 3072
_MINIMUM_ALLOCATION_MIB = 1
_MAXIMUM_ALLOCATION_MIB = 16_384
_DEFAULT_MIN_RATIO = 0.85
_DEFAULT_MAX_RATIO = 1.25
_MAXIMUM_RISE_RATIO_CEILING = 10.0
_MAXIMUM_COUNTER = 1 << 62
_DEFAULT_PROC_ROOT = Path("/proc")
_WARMUP_BYTES = 4096

type _Finish = Callable[..., None]


def _drm_component_delta(
    before: ProcessDrmSample, after: ProcessDrmSample, field: str
) -> int | None:
    after_val = getattr(after, field)
    if after_val is None:
        return None
    before_val = getattr(before, field)
    if before_val is not None:
        return int(after_val) - int(before_val)
    if before.reason == "drm_fdinfo_reported_zero_bytes":
        return int(after_val)
    return None


def run_gpu_memory_probe(
    pids: set[int],
    expected_allocation_bytes: int,
    allocate_and_hold: Callable[[], None],
    *,
    proc_root: Path = Path("/proc"),
    rise_ratio_bounds: tuple[float, float] = (_DEFAULT_MIN_RATIO, _DEFAULT_MAX_RATIO),
) -> JsonObject:
    """Verify two-sided per-process DRM fdinfo counter rise on a known allocation and main VmHWM."""
    minimum_rise_ratio, maximum_rise_ratio = rise_ratio_bounds
    require_integer(expected_allocation_bytes, 1, _MAXIMUM_COUNTER, "expected allocation bytes")
    if not 0.0 < minimum_rise_ratio <= 1.0:
        raise BenchmarkError("BENCH_MEMORY_PROBE", "minimum_rise_ratio must be in (0, 1]")
    if not 1.0 <= maximum_rise_ratio <= _MAXIMUM_RISE_RATIO_CEILING:
        raise BenchmarkError("BENCH_MEMORY_PROBE", "maximum_rise_ratio must be in [1, 10]")
    clear_refs_applied, clear_refs_reason = reset_process_high_water(pids, proc_root=proc_root)
    before_gpu = read_process_drm_memory(pids, proc_root=proc_root)
    before_main, before_main_reason = (
        read_process_high_water(pids, proc_root=proc_root)
        if clear_refs_applied
        else (None, clear_refs_reason)
    )
    allocate_and_hold()
    after_gpu = read_process_drm_memory(pids, proc_root=proc_root)
    after_main, after_main_reason = (
        read_process_high_water(pids, proc_root=proc_root)
        if clear_refs_applied
        else (None, clear_refs_reason)
    )
    gpu_delta = _drm_component_delta(before_gpu, after_gpu, "total_bytes")
    vram_delta = _drm_component_delta(before_gpu, after_gpu, "vram_bytes")
    gtt_delta = _drm_component_delta(before_gpu, after_gpu, "gtt_bytes")
    main_delta = (
        after_main - before_main if before_main is not None and after_main is not None else None
    )
    main_reason = (
        None
        if main_delta is not None
        else clear_refs_reason or before_main_reason or after_main_reason
    )
    lower_bound = int(expected_allocation_bytes * minimum_rise_ratio)
    upper_bound = int(expected_allocation_bytes * maximum_rise_ratio)
    if gpu_delta is None:
        verified, gpu_reason = False, after_gpu.reason or "drm_fdinfo_unavailable"
    elif gpu_delta < lower_bound:
        verified, gpu_reason = False, "gpu_delta_below_expected"
    elif gpu_delta > upper_bound:
        verified, gpu_reason = False, "gpu_delta_above_expected"
    else:
        verified, gpu_reason = True, None
    return {
        "expected_allocation_bytes": expected_allocation_bytes,
        "minimum_rise_ratio": f"{minimum_rise_ratio:.4f}",
        "maximum_rise_ratio": f"{maximum_rise_ratio:.4f}",
        "lower_bound_bytes": lower_bound,
        "upper_bound_bytes": upper_bound,
        "gpu_before_bytes": before_gpu.total_bytes,
        "gpu_after_bytes": after_gpu.total_bytes,
        "gpu_delta_bytes": gpu_delta,
        "gpu_vram_delta_bytes": vram_delta,
        "gpu_gtt_delta_bytes": gtt_delta,
        "gpu_counter_verified": verified,
        "gpu_reason": gpu_reason,
        "clear_refs_reset_applied": clear_refs_applied,
        "clear_refs_reason": clear_refs_reason,
        "main_before_bytes": before_main,
        "main_after_bytes": after_main,
        "main_delta_bytes": main_delta,
        "main_memory_moved": main_delta is not None and main_delta > 0,
        "main_reason": main_reason,
    }


def _hip_library_path() -> str:
    supplied = [(key, value) for key, value in os.environ.items() if key.casefold() == "rocm_path"]
    if not supplied:
        raise BenchmarkError(
            "BENCH_MEMORY_PROBE",
            "ROCM_PATH is not set; point ROCM_PATH to the ROCm SDK directory",
        )
    if (
        len(supplied) != 1
        or supplied[0][0] != "ROCM_PATH"
        or not supplied[0][1]
        or not Path(supplied[0][1]).is_absolute()
        or any(character in supplied[0][1] for character in ("\0", "\n", "\r", ";"))
    ):
        raise BenchmarkError(
            "BENCH_MEMORY_PROBE",
            "ROCM_PATH must be one absolute SDK directory; no fallback is used",
        )
    try:
        rocm_root = Path(supplied[0][1]).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise BenchmarkError(
            "BENCH_MEMORY_PROBE",
            "ROCM_PATH is absent; point ROCM_PATH to the ROCm SDK directory",
        ) from error
    if not rocm_root.is_dir():
        raise BenchmarkError(
            "BENCH_MEMORY_PROBE",
            "ROCM_PATH is not a directory; no fallback is used",
        )
    return str(rocm_root / "lib" / "libamdhip64.so")


def _load_hip_library() -> ctypes.CDLL:
    candidate = _hip_library_path()
    try:
        library = ctypes.CDLL(candidate)
    except OSError as error:
        raise BenchmarkError(
            "BENCH_MEMORY_PROBE", f"HIP runtime library {candidate} is unavailable"
        ) from error
    library.hipSetDevice.argtypes = [ctypes.c_int]
    library.hipSetDevice.restype = ctypes.c_int
    library.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    library.hipMalloc.restype = ctypes.c_int
    library.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    library.hipMemset.restype = ctypes.c_int
    library.hipDeviceSynchronize.argtypes = []
    library.hipDeviceSynchronize.restype = ctypes.c_int
    library.hipFree.argtypes = [ctypes.c_void_p]
    library.hipFree.restype = ctypes.c_int
    return library


def _check_hip(status: int, operation: str) -> None:
    if status != 0:
        raise BenchmarkError("BENCH_MEMORY_PROBE", f"{operation} failed with HIP status {status}")


@contextmanager
def _hip_device_allocation(allocation_bytes: int) -> Iterator[Callable[[], None]]:
    """Warm HIP runtime context, then expose an allocate-and-hold callback with guaranteed free."""
    hip = _load_hip_library()
    _check_hip(hip.hipSetDevice(0), "hipSetDevice(0)")
    warmup_ptr = ctypes.c_void_p()
    _check_hip(hip.hipMalloc(ctypes.byref(warmup_ptr), _WARMUP_BYTES), "hipMalloc(warmup)")
    try:
        _check_hip(hip.hipMemset(warmup_ptr, 0, _WARMUP_BYTES), "hipMemset(warmup)")
        _check_hip(hip.hipDeviceSynchronize(), "hipDeviceSynchronize(warmup)")
    finally:
        hip.hipFree(warmup_ptr)
    held_ptr = ctypes.c_void_p()

    def allocate_and_hold() -> None:
        _check_hip(hip.hipMalloc(ctypes.byref(held_ptr), allocation_bytes), "hipMalloc(probe)")
        _check_hip(hip.hipMemset(held_ptr, 0x5A, allocation_bytes), "hipMemset(probe)")
        _check_hip(hip.hipDeviceSynchronize(), "hipDeviceSynchronize(probe)")

    try:
        yield allocate_and_hold
    finally:
        if held_ptr.value:
            hip.hipFree(held_ptr)


def execute_gpu_memory_probe(
    *,
    allocation_bytes: int = _DEFAULT_ALLOCATION_MIB << 20,
    minimum_rise_ratio: float = _DEFAULT_MIN_RATIO,
    maximum_rise_ratio: float = _DEFAULT_MAX_RATIO,
) -> JsonObject:
    """Run the known-allocation DRM fdinfo counter probe in this process and verify both bounds."""
    require_integer(
        allocation_bytes,
        _MINIMUM_ALLOCATION_MIB << 20,
        _MAXIMUM_ALLOCATION_MIB << 20,
        "GPU memory probe allocation bytes",
    )
    pid = os.getpid()
    with _hip_device_allocation(allocation_bytes) as allocate_and_hold:
        result = run_gpu_memory_probe(
            {pid},
            allocation_bytes,
            allocate_and_hold,
            proc_root=_DEFAULT_PROC_ROOT,
            rise_ratio_bounds=(minimum_rise_ratio, maximum_rise_ratio),
        )
    return {
        "kind": "gpu_memory_probe",
        "pid": pid,
        **result,
    }


def register_gpu_memory_probe_command[Parser: argparse.ArgumentParser](
    commands: argparse._SubParsersAction[Parser], finish: _Finish
) -> None:
    """Register probe-gpu-memory on kamerton-benchmark."""
    parser = commands.add_parser(
        "probe-gpu-memory",
        help=(
            "allocate a known GPU buffer and verify two-sided per-process DRM fdinfo rise. "
            "Standalone output is diagnostic, not a benchmark result."
        ),
    )
    parser.add_argument(
        "--allocation-mib",
        type=int,
        default=_DEFAULT_ALLOCATION_MIB,
        help=f"known GPU allocation size in MiB (default: {_DEFAULT_ALLOCATION_MIB})",
    )
    parser.add_argument(
        "--minimum-rise-ratio",
        type=float,
        default=_DEFAULT_MIN_RATIO,
        help="minimum accepted observed/expected GPU counter rise ratio (default: 0.85)",
    )
    parser.add_argument(
        "--maximum-rise-ratio",
        type=float,
        default=_DEFAULT_MAX_RATIO,
        help="maximum accepted observed/expected GPU counter rise ratio (default: 1.25)",
    )
    finish(parser, "probe-gpu-memory", _probe_command)


def _probe_command(arguments: argparse.Namespace, _root: Path, _store: FileStore) -> JsonObject:
    mib = require_integer(
        arguments.allocation_mib,
        _MINIMUM_ALLOCATION_MIB,
        _MAXIMUM_ALLOCATION_MIB,
        "allocation MiB",
    )
    result = execute_gpu_memory_probe(
        allocation_bytes=mib << 20,
        minimum_rise_ratio=float(arguments.minimum_rise_ratio),
        maximum_rise_ratio=float(arguments.maximum_rise_ratio),
    )
    if result["gpu_counter_verified"] is not True:
        raise BenchmarkError(
            "BENCH_MEMORY_PROBE",
            "GPU memory probe failed "
            f"({result['gpu_reason']}): expected rise in "
            f"[{result['lower_bound_bytes']}, {result['upper_bound_bytes']}] bytes "
            f"for {result['expected_allocation_bytes']} bytes allocation, "
            f"observed gpu_delta_bytes={result['gpu_delta_bytes']}, "
            f"main_delta_bytes={result['main_delta_bytes']}, "
            f"main_memory_moved={result['main_memory_moved']}",
        )
    return result


__all__ = [
    "execute_gpu_memory_probe",
    "register_gpu_memory_probe_command",
    "run_gpu_memory_probe",
]
