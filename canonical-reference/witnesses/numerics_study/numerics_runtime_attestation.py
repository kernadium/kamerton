"""Runtime-control attestation for the same-source canonical numerics study."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast

import numpy as np

from witnesses.numerics_study.numerics_study_contract import (
    CONTROL_VARIABLES,
    NumericsRuntimeError,
    RuntimeRequest,
)

__all__ = ["CONTROL_VARIABLES", "NumericsRuntimeError", "RuntimeRequest"]

PINNED_OPENBLAS_CONFIGURATION: Final = (
    "OpenBLAS 0.3.34.237.2  USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64"
)
# Contract: OpenBLAS has no query for its assumed cache size, so the request is what is recorded.
_L2_SIZE_RESOLUTION: Final = "requested_no_runtime_query"
_CONFLICTING_THREAD_VARIABLES: Final = (
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_TOKEN = re.compile(r"[A-Za-z0-9_.-]+\Z", flags=re.ASCII)
_VISIBLE_ASCII = re.compile(r"[!-~]{1,512}\Z", flags=re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_RUNTIME_ARGUMENT_COUNT = 10
_EXPECTED_SUBNORMAL_BITS = 2
_OPENBLAS_FIELDS = {
    "build_configuration",
    "core",
    "library",
    "provider",
    "runtime_configuration",
    "thread_count",
    "version",
}


type OpenBlasRestype = type[ctypes.c_char_p] | type[ctypes.c_int]


def _mapping(value: object, role: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise NumericsRuntimeError(f"{role} must be an object with string keys")
    return cast(Mapping[str, object], value)


def _string(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise NumericsRuntimeError(f"runtime field {key} must be a string")
    return value


def _integer(mapping: Mapping[str, object], key: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise NumericsRuntimeError(f"runtime field {key} must be an integer")
    return value


def validate_request(request: RuntimeRequest) -> None:
    if not request.provider or not request.version or not request.build_configuration:
        raise NumericsRuntimeError("OpenBLAS provider, version, and configuration are required")
    if isinstance(request.openblas_num_threads, bool) or request.openblas_num_threads < 1:
        raise NumericsRuntimeError("OPENBLAS_NUM_THREADS must be a positive integer")
    if _TOKEN.fullmatch(request.openblas_coretype) is None:
        raise NumericsRuntimeError("OPENBLAS_CORETYPE must be one nonempty runtime token")
    optional = request[5:]
    if any(value is not None and _VISIBLE_ASCII.fullmatch(value) is None for value in optional):
        raise NumericsRuntimeError("optional runtime controls must be visible ASCII without spaces")
    l2_size = request.openblas_l2_size
    if l2_size is not None and not (l2_size.isascii() and l2_size.isdecimal()):
        raise NumericsRuntimeError("OPENBLAS_L2_SIZE must be a whole number of kilobytes")


def requested_environment(request: RuntimeRequest) -> dict[str, str | None]:
    return dict(
        zip(
            CONTROL_VARIABLES,
            (
                str(request.openblas_num_threads),
                request.openblas_coretype,
                request.numpy_disable_cpu_features,
                request.glibc_tunables,
                request.aten_cpu_capability,
                request.dnnl_max_cpu_isa,
                request.openblas_l2_size,
            ),
            strict=True,
        )
    )


def requested_openblas(request: RuntimeRequest) -> dict[str, str]:
    return {
        "build_configuration": request.build_configuration,
        "provider": request.provider,
        "version": request.version,
    }


def _optional_string(mapping: Mapping[str, object], key: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise NumericsRuntimeError(f"runtime field {key} must be a string or null")
    return value


def request_from_record(identity_value: object, environment_value: object) -> RuntimeRequest:
    identity = _mapping(identity_value, "requested OpenBLAS identity")
    if set(identity) != {"build_configuration", "provider", "version"}:
        raise NumericsRuntimeError("requested OpenBLAS identity fields differ")
    environment = _mapping(environment_value, "requested environment")
    if set(environment) != set(CONTROL_VARIABLES):
        raise NumericsRuntimeError("requested environment fields differ")
    try:
        thread_count = int(_string(environment, "OPENBLAS_NUM_THREADS"))
    except ValueError as error:
        raise NumericsRuntimeError("OPENBLAS_NUM_THREADS request must be an integer") from error
    request = RuntimeRequest(
        _string(identity, "provider"),
        _string(identity, "version"),
        _string(identity, "build_configuration"),
        thread_count,
        _string(environment, "OPENBLAS_CORETYPE"),
        _optional_string(environment, "NPY_DISABLE_CPU_FEATURES"),
        _optional_string(environment, "GLIBC_TUNABLES"),
        _optional_string(environment, "ATEN_CPU_CAPABILITY"),
        _optional_string(environment, "DNNL_MAX_CPU_ISA"),
        _optional_string(environment, "OPENBLAS_L2_SIZE"),
    )
    validate_request(request)
    return request


def request_arguments(request: RuntimeRequest) -> tuple[str, ...]:
    validate_request(request)
    optional = tuple("" if value is None else value for value in request[5:])
    return (
        request.provider,
        request.version,
        request.build_configuration,
        str(request.openblas_num_threads),
        request.openblas_coretype,
        *optional,
    )


def request_from_arguments(arguments: list[str]) -> RuntimeRequest:
    if len(arguments) != _RUNTIME_ARGUMENT_COUNT:
        raise NumericsRuntimeError("worker runtime-request argument count differs")
    try:
        thread_count = int(arguments[3])
    except ValueError as error:
        raise NumericsRuntimeError("OPENBLAS_NUM_THREADS must be an integer") from error
    optional = tuple(value or None for value in arguments[5:])
    request = RuntimeRequest(
        arguments[0], arguments[1], arguments[2], thread_count, arguments[4], *optional
    )
    validate_request(request)
    return request


def isolated_environment(
    inherited: Mapping[str, str], request: RuntimeRequest, source_path: str
) -> dict[str, str]:
    validate_request(request)
    environment = dict(inherited)
    for variable in tuple(environment):
        if (
            variable.startswith("OPENBLAS_")
            or variable in _CONFLICTING_THREAD_VARIABLES
            or variable in CONTROL_VARIABLES
        ):
            environment.pop(variable)
    environment.update(
        {name: value for name, value in requested_environment(request).items() if value is not None}
    )
    environment.update({"PYTHONNOUSERSITE": "1", "PYTHONPATH": source_path})
    return environment


def _openblas_library(candidates: tuple[Path, ...]) -> tuple[Path, ctypes.CDLL]:
    if len(candidates) != 1:
        raise NumericsRuntimeError(
            f"expected exactly one bundled OpenBLAS runtime, found {len(candidates)}"
        )
    return candidates[0], ctypes.CDLL(str(candidates[0]))


def _library_value(library: ctypes.CDLL, symbol: str, restype: OpenBlasRestype) -> bytes | int:
    try:
        function = library[symbol]
    except AttributeError as error:
        raise NumericsRuntimeError(f"runtime lacks attestation symbol {symbol}") from error
    function.restype = restype
    value = cast(bytes | int | None, function())
    if value is None:
        raise NumericsRuntimeError(f"attestation symbol {symbol} returned null")
    return value


def _attest_openblas(request: RuntimeRequest) -> dict[str, object]:
    configuration = _mapping(np.__config__.CONFIG, "NumPy build configuration")
    dependencies = _mapping(configuration.get("Build Dependencies"), "NumPy build dependencies")
    blas = _mapping(dependencies.get("blas"), "NumPy BLAS configuration")
    observed = (blas.get("name"), blas.get("version"), blas.get("openblas configuration"))
    expected = (request.provider, request.version, request.build_configuration)
    if observed != expected:
        raise NumericsRuntimeError(
            "resolved OpenBLAS provider, version, or configuration mismatched"
        )
    numpy_file = np.__file__
    if not isinstance(numpy_file, str):
        raise NumericsRuntimeError("NumPy has no filesystem identity for BLAS attestation")
    library_root = Path(numpy_file).resolve().parent.parent / "numpy.libs"
    candidates = tuple(
        sorted(path for path in library_root.glob("*openblas*.so*") if path.is_file())
    )
    path, library = _openblas_library(candidates)
    runtime_configuration = cast(
        bytes, _library_value(library, "scipy_openblas_get_config64_", ctypes.c_char_p)
    ).decode("ascii")
    thread_count = cast(
        int, _library_value(library, "scipy_openblas_get_num_threads64_", ctypes.c_int)
    )
    core = cast(
        bytes, _library_value(library, "scipy_openblas_get_corename64_", ctypes.c_char_p)
    ).decode("ascii")
    if thread_count != request.openblas_num_threads or core != request.openblas_coretype:
        raise NumericsRuntimeError("resolved OpenBLAS thread count or core mismatched its request")
    serialized = path.read_bytes()
    return {
        "build_configuration": request.build_configuration,
        "core": core,
        "library": {
            "byte_count": len(serialized),
            "path": f"numpy.libs/{path.name}",
            "sha256": hashlib.sha256(serialized).hexdigest(),
        },
        "provider": request.provider,
        "runtime_configuration": runtime_configuration,
        "thread_count": thread_count,
        "version": request.version,
    }


def _numpy_dispatch_targets() -> dict[str, dict[str, str]]:
    raw = np.lib.introspect.opt_func_info(func_name="^(add|exp|log)$", signature="float64")
    information = _mapping(raw, "NumPy dispatch information")
    selectors = {
        "add_float64_sum_proxy": ("add", "ddd"),
        "exp_float64": ("exp", "dd"),
        "log_float64": ("log", "dd"),
    }
    resolved: dict[str, dict[str, str]] = {}
    for name, (function_name, signature) in selectors.items():
        function = _mapping(information.get(function_name), f"NumPy {function_name} dispatch")
        target = _mapping(function.get(signature), f"NumPy {function_name} signature")
        resolved[name] = {
            "available": _string(target, "available"),
            "current": _string(target, "current"),
        }
    return resolved


def _glibc_version() -> str:
    library = ctypes.CDLL(None)
    value = _library_value(library, "gnu_get_libc_version", ctypes.c_char_p)
    return cast(bytes, value).decode("ascii")


def _mxcsr_negative_control() -> dict[str, str]:
    input_bits = np.asarray([1], dtype=np.uint64)
    product = np.multiply(input_bits.view(np.float64), np.asarray([2.0], dtype=np.float64))
    observed = int(product.view(np.uint64).item())
    if observed != _EXPECTED_SUBNORMAL_BITS:
        raise NumericsRuntimeError("MXCSR FTZ/DAZ negative control flushed a subnormal")
    return {
        "input_bits": "0000000000000001",
        "product_bits": f"{observed:016x}",
        "status": "subnormals_preserved",
    }


def attest_runtime(request: RuntimeRequest) -> dict[str, object]:
    """Resolve what the fresh NumPy-only worker can truthfully observe."""

    validate_request(request)
    if "torch" in sys.modules:
        raise NumericsRuntimeError("Torch must not be loaded in the canonical NumPy worker")
    process_environment = {name: os.environ.get(name) for name in CONTROL_VARIABLES}
    if process_environment != requested_environment(request):
        raise NumericsRuntimeError("worker process environment differs from the control request")
    openblas = _attest_openblas(request)
    controls: dict[str, object] = {
        "OPENBLAS_NUM_THREADS": {"resolution": "attested", "value": openblas["thread_count"]},
        "OPENBLAS_CORETYPE": {"resolution": "attested", "value": openblas["core"]},
        "NPY_DISABLE_CPU_FEATURES": {
            "resolution": "attested",
            "value": _numpy_dispatch_targets(),
        },
        "GLIBC_TUNABLES": {
            "resolution": "unobservable_no_current_process_query",
            "value": {"active_hwcaps": None, "glibc_version": _glibc_version()},
        },
        "ATEN_CPU_CAPABILITY": {
            "resolution": "not_applicable_consumer_not_loaded",
            "value": None,
        },
        "DNNL_MAX_CPU_ISA": {
            "resolution": "not_applicable_consumer_not_loaded",
            "value": None,
        },
        "OPENBLAS_L2_SIZE": {
            "resolution": _L2_SIZE_RESOLUTION,
            "value": process_environment["OPENBLAS_L2_SIZE"],
        },
    }
    return {
        "controls": controls,
        "mxcsr_negative_control": _mxcsr_negative_control(),
        "openblas": openblas,
        "process_environment": process_environment,
    }


def _validate_control_entry(controls: Mapping[str, object], name: str) -> Mapping[str, object]:
    entry = _mapping(controls.get(name), f"resolved {name}")
    if set(entry) != {"resolution", "value"}:
        raise NumericsRuntimeError(f"resolved {name} fields differ")
    _string(entry, "resolution")
    return entry


def _validate_openblas(value: object, request: RuntimeRequest) -> None:
    openblas = _mapping(value, "resolved OpenBLAS")
    if set(openblas) != _OPENBLAS_FIELDS:
        raise NumericsRuntimeError("resolved OpenBLAS fields differ")
    observed = (
        _string(openblas, "provider"),
        _string(openblas, "version"),
        _string(openblas, "build_configuration"),
        _integer(openblas, "thread_count"),
        _string(openblas, "core"),
    )
    expected = request[:5]
    if observed != expected:
        raise NumericsRuntimeError("resolved OpenBLAS fields do not match the request")
    _string(openblas, "runtime_configuration")
    library = _mapping(openblas.get("library"), "OpenBLAS library identity")
    if set(library) != {"byte_count", "path", "sha256"}:
        raise NumericsRuntimeError("OpenBLAS library identity fields differ")
    if _integer(library, "byte_count") < 1 or not _string(library, "path").startswith(
        "numpy.libs/"
    ):
        raise NumericsRuntimeError("OpenBLAS library identity differs")
    if _SHA256.fullmatch(_string(library, "sha256")) is None:
        raise NumericsRuntimeError("OpenBLAS library digest differs")


def _validate_controls(value: object, request: RuntimeRequest) -> None:
    controls = _mapping(value, "resolved control matrix")
    if set(controls) != set(CONTROL_VARIABLES):
        raise NumericsRuntimeError("resolved control matrix fields differ")
    entries = {name: _validate_control_entry(controls, name) for name in CONTROL_VARIABLES}
    if entries["OPENBLAS_NUM_THREADS"] != {
        "resolution": "attested",
        "value": request.openblas_num_threads,
    }:
        raise NumericsRuntimeError("OPENBLAS_NUM_THREADS resolution differs")
    if entries["OPENBLAS_CORETYPE"] != {
        "resolution": "attested",
        "value": request.openblas_coretype,
    }:
        raise NumericsRuntimeError("OPENBLAS_CORETYPE resolution differs")
    dispatch = _mapping(entries["NPY_DISABLE_CPU_FEATURES"].get("value"), "NumPy dispatch targets")
    if entries["NPY_DISABLE_CPU_FEATURES"].get("resolution") != "attested" or set(dispatch) != {
        "add_float64_sum_proxy",
        "exp_float64",
        "log_float64",
    }:
        raise NumericsRuntimeError("NumPy dispatch resolution differs")
    for item in dispatch.values():
        target = _mapping(item, "NumPy dispatch target")
        if set(target) != {"available", "current"}:
            raise NumericsRuntimeError("NumPy dispatch target fields differ")
        _string(target, "available")
        _string(target, "current")
    glibc = entries["GLIBC_TUNABLES"]
    glibc_value = _mapping(glibc.get("value"), "glibc resolution")
    if (
        glibc.get("resolution") != "unobservable_no_current_process_query"
        or set(glibc_value) != {"active_hwcaps", "glibc_version"}
        or glibc_value["active_hwcaps"] is not None
    ):
        raise NumericsRuntimeError("GLIBC_TUNABLES resolution differs")
    _string(glibc_value, "glibc_version")
    unavailable = {"resolution": "not_applicable_consumer_not_loaded", "value": None}
    if entries["ATEN_CPU_CAPABILITY"] != unavailable or entries["DNNL_MAX_CPU_ISA"] != unavailable:
        raise NumericsRuntimeError("unloaded Torch/oneDNN control resolution differs")
    if entries["OPENBLAS_L2_SIZE"] != {
        "resolution": _L2_SIZE_RESOLUTION,
        "value": request.openblas_l2_size,
    }:
        raise NumericsRuntimeError("OPENBLAS_L2_SIZE resolution differs")


def validate_attestation(value: object, request: RuntimeRequest) -> Mapping[str, object]:
    root = _mapping(value, "runtime attestation")
    if set(root) != {
        "controls",
        "mxcsr_negative_control",
        "openblas",
        "process_environment",
    }:
        raise NumericsRuntimeError("runtime attestation fields differ")
    process_environment = _mapping(root.get("process_environment"), "process environment")
    if process_environment != requested_environment(request):
        raise NumericsRuntimeError("worker process environment differs from its request")
    _validate_openblas(root.get("openblas"), request)
    _validate_controls(root.get("controls"), request)
    mxcsr = _mapping(root.get("mxcsr_negative_control"), "MXCSR negative control")
    expected_mxcsr = {
        "input_bits": "0000000000000001",
        "product_bits": "0000000000000002",
        "status": "subnormals_preserved",
    }
    if mxcsr != expected_mxcsr:
        raise NumericsRuntimeError("MXCSR FTZ/DAZ negative control differs")
    return root
