"""Name-bound IREE StableHLO dispatch, upload helpers, and result records."""

from __future__ import annotations

import dataclasses
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ...kernels.native_ports import NativeDeviceArray, NativeHalDevice
from ...kernels.route_evidence import IreeRouteEvidence
from ...kernels.runtime_owner import (
    _IreeKernelRuntime,
    _LoadedKernel,
    compile_exported_stablehlo,
)
from ...kernels.storage_port import (
    array_storage_operations,
    read_device_array_to_host,
    read_device_arrays_batched,
)
from ..errors import EngineError, EngineErrorCode
from .manifest import (
    ExportedModuleSpec,
    ExportedOptimizerParameterSpec,
    ExportedScenarioManifest,
)

F64_COMPILER_ARGUMENTS: tuple[str, ...] = ("--iree-input-demote-f64-to-f32=false",)
_BF16_EXPONENT_MASK = np.uint16(0x7F80)


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedForwardExecutionResult:
    """Host arrays and route provenance captured from exported forward (and optional loss)."""

    forward_arrays: dict[str, NDArray[Any]]
    loss: NDArray[Any] | None
    routes: tuple[IreeRouteEvidence, ...]
    compiler_arguments: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedBackwardExecutionResult:
    """Host arrays and route provenance captured from exported restored-cache backward."""

    loss: NDArray[Any]
    input_gradient: NDArray[Any]
    parameter_gradients: dict[str, NDArray[Any]]
    routes: tuple[IreeRouteEvidence, ...]
    compiler_arguments: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedGraphExecutionResult:
    """Host arrays and route provenance captured from exported forward + jax.grad backward."""

    forward_arrays: dict[str, NDArray[Any]]
    loss: NDArray[Any]
    input_gradient: NDArray[Any]
    parameter_gradients: dict[str, NDArray[Any]]
    routes: tuple[IreeRouteEvidence, ...]
    compiler_arguments: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedOptimizerStepResult:
    """Host parameters, state arrays, and route provenance from one exported optimizer step."""

    parameters: dict[str, NDArray[Any]]
    state_arrays: dict[str, NDArray[Any]]
    routes: tuple[IreeRouteEvidence, ...]
    compiler_arguments: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ExportedSessionInputs:
    """Initial host arrays uploaded once when opening an ExportedResidentSession."""

    parameters_by_name: Mapping[str, NDArray[Any]]
    input_array: NDArray[Any]
    target_array: NDArray[Any] | None = None
    optimizer_state_by_name: Mapping[str, NDArray[Any]] | None = None
    cohort_activity: NDArray[Any] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _OptimizerDeviceBindings:
    parameters: Mapping[str, NativeDeviceArray]
    gradients: Mapping[str, NativeDeviceArray]
    state: Mapping[str, NativeDeviceArray]
    activity: NativeDeviceArray


@dataclasses.dataclass(frozen=True, slots=True)
class _OptimizerDispatchOutputs:
    parameters: dict[str, NativeDeviceArray]
    state: dict[str, NativeDeviceArray]
    advance_ok: NativeDeviceArray
    parameter_oks: tuple[tuple[str, NativeDeviceArray], ...]


def _extra_args(spec: ExportedModuleSpec) -> tuple[str, ...]:
    return F64_COMPILER_ARGUMENTS if spec.needs_f64 else ()


def _upload(device: NativeHalDevice, value: NDArray[Any]) -> NativeDeviceArray:
    storage = array_storage_operations()
    contiguous = np.ascontiguousarray(value)
    return storage.upload(device, contiguous, implicit_host_transfer=False)


def _prepare_parameter_array(
    name: str,
    raw: NDArray[Any],
    compute_dtype: str,
    *,
    prepared: bool,
) -> NDArray[Any]:
    master = np.asarray(raw, dtype=np.float32)
    if not prepared:
        return master
    if not bool(np.isfinite(master).all()):
        raise EngineError(
            EngineErrorCode.NONFINITE,
            f"JAX-exported resident prediction refused nonfinite parameter {name}",
        )
    if compute_dtype == "bf16":
        rounded = master.astype(np.dtype("bfloat16"))
        if not bool(np.all((rounded.view(np.uint16) & _BF16_EXPONENT_MASK) != _BF16_EXPONENT_MASK)):
            raise EngineError(
                EngineErrorCode.NONFINITE,
                f"JAX-exported resident prediction parameter overflowed bf16: {name}",
            )
        return rounded
    return master


def _upload_parameters(
    device: NativeHalDevice,
    manifest: ExportedScenarioManifest,
    parameters_by_name: Mapping[str, NDArray[Any]],
) -> dict[str, NativeDeviceArray]:
    return {
        name: _upload(
            device,
            _prepare_parameter_array(
                name,
                parameters_by_name[name],
                manifest.compute_dtype,
                prepared=manifest.prepared_parameters,
            ),
        )
        for name in manifest.parameter_names
    }


def _validate_session_inputs(
    manifest: ExportedScenarioManifest,
    inputs: ExportedSessionInputs,
) -> None:
    if (inputs.optimizer_state_by_name is None) != (inputs.cohort_activity is None):
        raise ValueError(
            "ExportedSessionInputs must provide both optimizer_state_by_name and "
            "cohort_activity or neither"
        )
    if manifest.loss_identity is None and inputs.target_array is not None:
        raise ValueError("forward-only exported manifest does not accept target_array")
    if manifest.prepared_parameters and inputs.optimizer_state_by_name is not None:
        raise ValueError("prepared-parameter prediction manifest does not accept optimizer state")


def _upload_forward_leaves(
    device: NativeHalDevice,
    manifest: ExportedScenarioManifest,
    forward_arrays_by_name: Mapping[str, NDArray[Any]],
) -> dict[str, NativeDeviceArray]:
    leaf_devices: dict[str, NativeDeviceArray] = {}
    for name, dtype_tag in zip(
        manifest.forward_leaf_names, manifest.forward_leaf_dtypes, strict=True
    ):
        expected_dt = np.dtype("bfloat16") if dtype_tag == "bf16" else np.dtype(np.float32)
        leaf_devices[name] = _upload(
            device, np.asarray(forward_arrays_by_name[name], dtype=expected_dt)
        )
    return leaf_devices


def _read_device_map(
    names: Sequence[str],
    device_map: Mapping[str, NativeDeviceArray],
) -> dict[str, NDArray[Any]]:
    host_arrays = read_device_arrays_batched(tuple(device_map[name] for name in names))
    return dict(zip(names, host_arrays, strict=True))


def _as_device_tuple(result: object, expected_count: int) -> tuple[NativeDeviceArray, ...]:
    if expected_count == 1:
        return (cast(NativeDeviceArray, result),)
    if not isinstance(result, (tuple, list)):
        raise ValueError(
            f"IREE exported function returned {type(result).__name__}, expected {expected_count}"
        )
    if len(result) != expected_count:
        raise ValueError(
            f"IREE exported function returned {len(result)} tensors, expected {expected_count}"
        )
    return tuple(cast(NativeDeviceArray, item) for item in result)


def _invoke_named(
    loaded: _LoadedKernel,
    spec: ExportedModuleSpec,
    inputs_by_name: Mapping[str, NativeDeviceArray],
) -> dict[str, NativeDeviceArray]:
    """Bind inputs and outputs strictly by manifest name, never by positional index."""
    missing = [name for name in spec.input_names if name not in inputs_by_name]
    if missing:
        raise ValueError(f"missing named inputs for {spec.module_id}: {missing}")
    ordered_args = [inputs_by_name[name] for name in spec.input_names]
    outputs = _as_device_tuple(loaded.live_function()(*ordered_args), len(spec.output_names))
    return dict(zip(spec.output_names, outputs, strict=True))


def _load_module(runtime: _IreeKernelRuntime, spec: ExportedModuleSpec) -> _LoadedKernel:
    return runtime.loaded_exported(
        spec.module_name,
        spec.mlir_text,
        entry_name=spec.entry_name,
        extra_compiler_arguments=_extra_args(spec),
    )


def _target_numpy_dtype(loss_identity: str | None) -> type[np.float32] | type[np.uint32]:
    if loss_identity == "mean_squared_error":
        return np.float32
    if loss_identity == "softmax_cross_entropy":
        return np.uint32
    raise ValueError(f"unsupported loss_identity: {loss_identity!r}")


def _upload_initial_state(
    device: NativeHalDevice,
    manifest: ExportedScenarioManifest,
    state_arrays_by_name: Mapping[str, NDArray[Any]],
) -> dict[str, NativeDeviceArray]:
    if manifest.first_beta_product_name is None or manifest.second_beta_product_name is None:
        raise ValueError("exported manifest does not include optimizer beta product names")
    uploaded: dict[str, NativeDeviceArray] = {
        manifest.first_beta_product_name: _upload(
            device,
            np.asarray(state_arrays_by_name[manifest.first_beta_product_name], dtype=np.float32),
        ),
        manifest.second_beta_product_name: _upload(
            device,
            np.asarray(state_arrays_by_name[manifest.second_beta_product_name], dtype=np.float32),
        ),
    }
    for param_spec in manifest.optimizer_parameters:
        for state_index, state_name in enumerate(param_spec.state_tensor_names):
            raw = state_arrays_by_name[state_name]
            is_q8_code = param_spec.storage_kind == "blockwise_q8" and state_index in (0, 2)
            dtype: type[np.uint8] | type[np.float32] = np.uint8 if is_q8_code else np.float32
            uploaded[state_name] = _upload(device, np.asarray(raw, dtype=dtype))
    return uploaded


def _load_optimizer_modules(
    runtime: _IreeKernelRuntime,
    manifest: ExportedScenarioManifest,
) -> tuple[_LoadedKernel, tuple[tuple[ExportedOptimizerParameterSpec, _LoadedKernel], ...]]:
    if (
        manifest.optimizer_advance is None
        or manifest.first_beta_product_name is None
        or manifest.second_beta_product_name is None
    ):
        raise ValueError("exported manifest does not include optimizer modules")
    advance_loaded = _load_module(runtime, manifest.optimizer_advance)
    param_loaded = tuple(
        (param_spec, _load_module(runtime, param_spec.artifact))
        for param_spec in manifest.optimizer_parameters
    )
    return advance_loaded, param_loaded


def _dispatch_optimizer_step(
    manifest: ExportedScenarioManifest,
    advance_loaded: _LoadedKernel,
    param_loaded: Sequence[tuple[ExportedOptimizerParameterSpec, _LoadedKernel]],
    bindings: _OptimizerDeviceBindings,
) -> _OptimizerDispatchOutputs:
    """Queue cohort advance and all parameter updates on device using name-based bindings."""
    if (
        manifest.optimizer_advance is None
        or manifest.first_beta_product_name is None
        or manifest.second_beta_product_name is None
    ):
        raise ValueError("exported manifest does not include optimizer modules")
    first_name = manifest.first_beta_product_name
    second_name = manifest.second_beta_product_name
    advance_out = _invoke_named(
        advance_loaded,
        manifest.optimizer_advance,
        {
            "first_beta_product": bindings.state[first_name],
            "second_beta_product": bindings.state[second_name],
            "cohort_activity": bindings.activity,
        },
    )
    next_first = advance_out["first_beta_product"]
    next_second = advance_out["second_beta_product"]
    candidate_params: dict[str, NativeDeviceArray] = {}
    candidate_state: dict[str, NativeDeviceArray] = {
        first_name: next_first,
        second_name: next_second,
    }
    param_oks: list[tuple[str, NativeDeviceArray]] = []
    for param_spec, loaded in param_loaded:
        param_name = param_spec.parameter_name
        param_inputs: dict[str, NativeDeviceArray] = {
            param_name: bindings.parameters[param_name],
            f"gradient.{param_name}": bindings.gradients[param_name],
            "first_beta_product": next_first,
            "second_beta_product": next_second,
            "cohort_activity": bindings.activity,
        }
        for state_name in param_spec.state_tensor_names:
            param_inputs[state_name] = bindings.state[state_name]
        param_out = _invoke_named(loaded, param_spec.artifact, param_inputs)
        candidate_params[param_name] = param_out[param_name]
        for state_name in param_spec.state_tensor_names:
            candidate_state[state_name] = param_out[state_name]
        param_oks.append((param_name, param_out["finite"]))
    return _OptimizerDispatchOutputs(
        parameters=candidate_params,
        state=candidate_state,
        advance_ok=advance_out["finite"],
        parameter_oks=tuple(param_oks),
    )


def compile_exported_bundle_for_arguments(
    manifest: ExportedScenarioManifest,
    base_compiler_arguments: Sequence[str],
) -> dict[str, bytes]:
    """AOT-compile every StableHLO module in one bundle for the caller's target arguments."""
    modules: list[ExportedModuleSpec] = [manifest.forward]
    if manifest.loss is not None:
        modules.append(manifest.loss)
    if manifest.backward is not None:
        modules.append(manifest.backward)
    if manifest.optimizer_advance is not None:
        modules.append(manifest.optimizer_advance)
    modules.extend(param.artifact for param in manifest.optimizer_parameters)
    compiled: dict[str, bytes] = {}
    for spec in modules:
        args = [*base_compiler_arguments, *_extra_args(spec)]
        vmfb = compile_exported_stablehlo(spec.mlir_text, args)
        if not vmfb:
            raise ValueError(f"IREE AOT compilation emitted empty VMFB for {spec.module_id}")
        compiled[spec.module_id] = vmfb
    return compiled


@dataclasses.dataclass(frozen=True, slots=True)
class _GraphDispatchOutputs:
    forward_leaves: dict[str, NativeDeviceArray]
    forward_finite: NativeDeviceArray
    loss: NativeDeviceArray
    parameter_gradients: dict[str, NativeDeviceArray]
    input_gradient: NativeDeviceArray
    backward_finite: NativeDeviceArray


_STEP_STATUS_ERRORS = (
    (EngineErrorCode.NONFINITE, "JAX-exported resident forward reported a nonfinite value"),
    (EngineErrorCode.NONFINITE, "JAX-exported resident backward reported a nonfinite value"),
    (
        EngineErrorCode.NONFINITE,
        "JAX-exported resident cohort advance reported invalid state",
    ),
)


def _read_binary32_loss(loss_device: NativeDeviceArray) -> float:
    loss_val = float(
        struct.unpack(
            "<f", np.asarray(read_device_array_to_host(loss_device), dtype="<f4").tobytes()
        )[0]
    )
    if not math.isfinite(loss_val):
        raise EngineError(
            EngineErrorCode.NONFINITE, "JAX-exported resident loss reported a nonfinite value"
        )
    return loss_val


def _verify_step_status_flags(
    opt: _OptimizerDispatchOutputs, status: Sequence[NDArray[Any]]
) -> None:
    for flag, (code, message) in zip(status[:3], _STEP_STATUS_ERRORS, strict=True):
        if not bool(flag.item()):
            raise EngineError(code, message)
    for (param_name, _ok_dev), ok_arr in zip(opt.parameter_oks, status[3:], strict=True):
        if not bool(ok_arr.item()):
            raise EngineError(
                EngineErrorCode.NONFINITE,
                f"JAX-exported resident optimizer failed finiteness for {param_name}",
            )


def _status_device_arrays(
    graph: _GraphDispatchOutputs, opt: _OptimizerDispatchOutputs
) -> tuple[NativeDeviceArray, ...]:
    return (
        graph.forward_finite,
        graph.backward_finite,
        opt.advance_ok,
        *(ok_dev for _name, ok_dev in opt.parameter_oks),
    )


def _check_train_step_status(graph: _GraphDispatchOutputs, opt: _OptimizerDispatchOutputs) -> None:
    _verify_step_status_flags(opt, read_device_arrays_batched(_status_device_arrays(graph, opt)))


def _read_train_step_status_and_loss(
    graph: _GraphDispatchOutputs, opt: _OptimizerDispatchOutputs
) -> float:
    status_and_loss = read_device_arrays_batched((*_status_device_arrays(graph, opt), graph.loss))
    _verify_step_status_flags(opt, status_and_loss[:-1])
    return float(status_and_loss[-1].item())
