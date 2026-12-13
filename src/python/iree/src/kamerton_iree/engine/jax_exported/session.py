"""Resident IREE session over name-bound JAX-exported StableHLO modules."""

from __future__ import annotations

from collections.abc import Mapping
from types import TracebackType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...kernels.native_ports import NativeDeviceArray
from ...kernels.route_evidence import IreeRouteEvidence
from ...kernels.runtime_owner import _default_runtime, _IreeKernelRuntime, _LoadedKernel
from ...kernels.storage_port import read_device_array_to_host, read_device_arrays_batched
from ..errors import EngineError, EngineErrorCode
from .dispatch import (
    F64_COMPILER_ARGUMENTS,
    ExportedBackwardExecutionResult,
    ExportedForwardExecutionResult,
    ExportedGraphExecutionResult,
    ExportedOptimizerStepResult,
    ExportedSessionInputs,
    _check_train_step_status,
    _dispatch_optimizer_step,
    _GraphDispatchOutputs,
    _invoke_named,
    _load_module,
    _load_optimizer_modules,
    _OptimizerDeviceBindings,
    _OptimizerDispatchOutputs,
    _read_binary32_loss,
    _read_device_map,
    _read_train_step_status_and_loss,
    _target_numpy_dtype,
    _upload,
    _upload_forward_leaves,
    _upload_initial_state,
    _upload_parameters,
    _validate_session_inputs,
    compile_exported_bundle_for_arguments,
)
from .manifest import ExportedOptimizerParameterSpec, ExportedScenarioManifest


def _read_forward_result(
    manifest: ExportedScenarioManifest,
    runtime: _IreeKernelRuntime,
    to_read: list[NativeDeviceArray],
    routes: tuple[IreeRouteEvidence, ...],
    *,
    has_loss: bool,
) -> ExportedForwardExecutionResult:
    leaf_names = manifest.forward_leaf_names
    batched = read_device_arrays_batched(to_read)
    if not bool(batched[0].item()):
        raise EngineError(
            EngineErrorCode.NONFINITE, "JAX-exported IREE forward reported a nonfinite value"
        )
    forward_arrays = dict(zip(leaf_names, batched[1 : 1 + len(leaf_names)], strict=True))
    loss_value: NDArray[Any] | None = None
    if has_loss:
        if not bool(batched[1 + len(leaf_names)].item()):
            raise EngineError(
                EngineErrorCode.NONFINITE, "JAX-exported IREE loss reported a nonfinite value"
            )
        loss_value = batched[2 + len(leaf_names)]
    return ExportedForwardExecutionResult(
        forward_arrays=forward_arrays,
        loss=loss_value,
        routes=routes,
        compiler_arguments=runtime.target.compiler_arguments,
    )


def _read_graph_capture_result(
    manifest: ExportedScenarioManifest,
    runtime: _IreeKernelRuntime,
    dispatched: _GraphDispatchOutputs,
    routes: tuple[IreeRouteEvidence, ...],
) -> ExportedGraphExecutionResult:
    leaf_names = manifest.forward_leaf_names
    param_names = manifest.parameter_names
    batched = read_device_arrays_batched(
        (
            dispatched.forward_finite,
            dispatched.backward_finite,
            *(dispatched.forward_leaves[name] for name in leaf_names),
            dispatched.loss,
            *(dispatched.parameter_gradients[name] for name in param_names),
            dispatched.input_gradient,
        )
    )
    if not bool(batched[0].item()):
        raise EngineError(
            EngineErrorCode.NONFINITE, "JAX-exported IREE forward reported a nonfinite value"
        )
    if not bool(batched[1].item()):
        raise EngineError(
            EngineErrorCode.NONFINITE, "JAX-exported IREE backward reported a nonfinite value"
        )
    offset = 2
    forward_arrays = dict(zip(leaf_names, batched[offset : offset + len(leaf_names)], strict=True))
    offset += len(leaf_names)
    loss = batched[offset]
    offset += 1
    parameter_gradients = dict(
        zip(param_names, batched[offset : offset + len(param_names)], strict=True)
    )
    input_gradient = batched[offset + len(param_names)]
    return ExportedGraphExecutionResult(
        forward_arrays=forward_arrays,
        loss=loss,
        input_gradient=input_gradient,
        parameter_gradients=parameter_gradients,
        routes=routes,
        compiler_arguments=runtime.target.compiler_arguments,
    )


def _read_backward_from_cache(
    manifest: ExportedScenarioManifest,
    runtime: _IreeKernelRuntime,
    bwd: Mapping[str, NativeDeviceArray],
    route: IreeRouteEvidence,
) -> ExportedBackwardExecutionResult:
    param_names = manifest.parameter_names
    batched = read_device_arrays_batched(
        (bwd["finite"], bwd["loss"], bwd["input_gradient"], *(bwd[name] for name in param_names))
    )
    if not bool(batched[0].item()):
        raise EngineError(
            EngineErrorCode.NONFINITE, "JAX-exported IREE backward reported a nonfinite value"
        )
    return ExportedBackwardExecutionResult(
        loss=batched[1],
        input_gradient=batched[2],
        parameter_gradients=dict(zip(param_names, batched[3:], strict=True)),
        routes=(route,),
        compiler_arguments=runtime.target.compiler_arguments,
    )


class ExportedResidentSession:
    """Compile once, bind all tensors by name, keep state resident, and sync once per step."""

    def __init__(
        self,
        manifest: ExportedScenarioManifest,
        inputs: ExportedSessionInputs,
    ) -> None:
        _validate_session_inputs(manifest, inputs)
        self._manifest = manifest
        self._runtime = _default_runtime()
        self._device = self._runtime.borrow_device()
        self._forward_loaded = _load_module(self._runtime, manifest.forward)
        self._loss_loaded = (
            _load_module(self._runtime, manifest.loss) if manifest.loss is not None else None
        )
        self._backward_loaded = (
            _load_module(self._runtime, manifest.backward)
            if manifest.backward is not None
            else None
        )
        self._parameter_devices = _upload_parameters(
            self._device, manifest, inputs.parameters_by_name
        )
        self._input_device = _upload(self._device, np.asarray(inputs.input_array, dtype=np.float32))
        self._target_device: NativeDeviceArray | None = None
        if inputs.target_array is not None:
            target_dtype = _target_numpy_dtype(manifest.loss_identity)
            self._target_device = _upload(
                self._device, np.asarray(inputs.target_array, dtype=target_dtype)
            )
        self._advance_loaded: _LoadedKernel | None = None
        self._param_loaded: tuple[tuple[ExportedOptimizerParameterSpec, _LoadedKernel], ...] = ()
        self._state_devices: dict[str, NativeDeviceArray] | None = None
        self._activity_device: NativeDeviceArray | None = None
        if inputs.optimizer_state_by_name is not None and inputs.cohort_activity is not None:
            self._advance_loaded, self._param_loaded = _load_optimizer_modules(
                self._runtime, manifest
            )
            self._state_devices = _upload_initial_state(
                self._device, manifest, inputs.optimizer_state_by_name
            )
            self._activity_device = _upload(
                self._device, np.asarray(inputs.cohort_activity, dtype=np.uint8)
            )
        self._last_loss_device: NativeDeviceArray | None = None
        self._closed = False

    def __enter__(self) -> ExportedResidentSession:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Drop device-array references before runtime teardown."""
        if self._closed:
            return
        self._closed = True
        self._parameter_devices.clear()
        self._state_devices = None
        self._activity_device = None
        self._last_loss_device = None

    def _require_open(self) -> None:
        if self._closed:
            raise ValueError("ExportedResidentSession is closed")

    def _forward_route(self) -> IreeRouteEvidence:
        return self._runtime.route(
            self._forward_loaded,
            numeric_route=f"jax_exported_stablehlo_{self._manifest.compute_dtype}_forward",
            nonfinite_status_route="device_is_finite_boolean_and_reduction",
        )

    def _backward_route(self) -> IreeRouteEvidence:
        assert self._backward_loaded is not None
        return self._runtime.route(
            self._backward_loaded,
            numeric_route=f"jax_exported_stablehlo_{self._manifest.compute_dtype}_backward",
            nonfinite_status_route="device_is_finite_boolean_and_reduction",
        )

    def _dispatch_forward_only(
        self, input_array: NDArray[Any] | None = None
    ) -> dict[str, NativeDeviceArray]:
        self._require_open()
        input_dev = (
            self._input_device
            if input_array is None
            else _upload(self._device, np.asarray(input_array, dtype=np.float32))
        )
        return _invoke_named(
            self._forward_loaded,
            self._manifest.forward,
            {**self._parameter_devices, "input_tensor": input_dev},
        )

    def default_input_device(self) -> NativeDeviceArray:
        """Return the initial input batch uploaded at session creation."""
        self._require_open()
        return self._input_device

    def upload_input(self, input_array: NDArray[Any]) -> NativeDeviceArray:
        """Upload one host FP32 input batch onto this session's resident device."""
        self._require_open()
        return _upload(self._device, np.asarray(input_array, dtype=np.float32))

    def step_forward_device(
        self, input_device: NativeDeviceArray
    ) -> tuple[NativeDeviceArray, IreeRouteEvidence]:
        """Run one resident forward pass on a device-resident input and check finiteness."""
        self._require_open()
        fwd = _invoke_named(
            self._forward_loaded,
            self._manifest.forward,
            {**self._parameter_devices, "input_tensor": input_device},
        )
        if not bool(read_device_array_to_host(fwd["finite"]).item()):
            raise EngineError(
                EngineErrorCode.NONFINITE,
                "JAX-exported resident forward reported a nonfinite value",
            )
        return fwd["activation_cache.output_projection"], self._forward_route()

    def step_forward(
        self, input_array: NDArray[Any] | None = None
    ) -> tuple[NativeDeviceArray, IreeRouteEvidence]:
        """Run one resident forward pass, check finiteness, and return device output."""
        self._require_open()
        input_dev = (
            self._input_device
            if input_array is None
            else _upload(self._device, np.asarray(input_array, dtype=np.float32))
        )
        return self.step_forward_device(input_dev)

    def capture_forward(
        self,
        input_array: NDArray[Any] | None = None,
        target_array: NDArray[Any] | None = None,
    ) -> ExportedForwardExecutionResult:
        """Run forward (and optional loss) and capture all forward leaves in one batched read."""
        fwd = self._dispatch_forward_only(input_array)
        leaf_names = self._manifest.forward_leaf_names
        routes: list[IreeRouteEvidence] = [self._forward_route()]
        to_read: list[NativeDeviceArray] = [fwd["finite"], *(fwd[name] for name in leaf_names)]
        has_loss = target_array is not None
        if has_loss:
            if self._loss_loaded is None or self._manifest.loss is None:
                raise ValueError("forward-only exported manifest cannot evaluate loss")
            target_dev = _upload(
                self._device,
                np.asarray(target_array, dtype=_target_numpy_dtype(self._manifest.loss_identity)),
            )
            loss_out = _invoke_named(
                self._loss_loaded,
                self._manifest.loss,
                {
                    "activation_cache.output_projection": fwd["activation_cache.output_projection"],
                    "target": target_dev,
                },
            )
            to_read.extend((loss_out["finite"], loss_out["loss"]))
            routes.append(
                self._runtime.route(
                    self._loss_loaded,
                    numeric_route=f"jax_exported_stablehlo_{self._manifest.compute_dtype}_loss",
                    nonfinite_status_route="device_is_finite_boolean_and_reduction",
                )
            )
        return _read_forward_result(
            self._manifest, self._runtime, to_read, tuple(routes), has_loss=has_loss
        )

    def capture_backward_from_cache(
        self,
        forward_arrays_by_name: Mapping[str, NDArray[Any]],
        target_array: NDArray[Any],
    ) -> ExportedBackwardExecutionResult:
        """Run exported backward directly from restored activation-cache leaves."""
        self._require_open()
        if self._backward_loaded is None or self._manifest.backward is None:
            raise ValueError("forward-only exported manifest does not include a backward module")
        leaf_devices = _upload_forward_leaves(self._device, self._manifest, forward_arrays_by_name)
        target_dev = _upload(
            self._device,
            np.asarray(target_array, dtype=_target_numpy_dtype(self._manifest.loss_identity)),
        )
        bwd = _invoke_named(
            self._backward_loaded,
            self._manifest.backward,
            {**self._parameter_devices, **leaf_devices, "target": target_dev},
        )
        return _read_backward_from_cache(self._manifest, self._runtime, bwd, self._backward_route())

    def _dispatch_graph(
        self,
        input_array: NDArray[Any] | None = None,
        target_array: NDArray[Any] | None = None,
    ) -> _GraphDispatchOutputs:
        self._require_open()
        if self._backward_loaded is None or self._manifest.backward is None:
            raise ValueError("forward-only exported manifest does not include a backward module")
        target_dev = (
            self._target_device
            if target_array is None
            else _upload(
                self._device,
                np.asarray(target_array, dtype=_target_numpy_dtype(self._manifest.loss_identity)),
            )
        )
        if target_dev is None:
            raise ValueError("graph backward dispatch requires a target array")
        fwd = self._dispatch_forward_only(input_array)
        leaf_map = {name: fwd[name] for name in self._manifest.forward_leaf_names}
        bwd = _invoke_named(
            self._backward_loaded,
            self._manifest.backward,
            {**self._parameter_devices, **leaf_map, "target": target_dev},
        )
        return _GraphDispatchOutputs(
            forward_leaves=leaf_map,
            forward_finite=fwd["finite"],
            loss=bwd["loss"],
            parameter_gradients={name: bwd[name] for name in self._manifest.parameter_names},
            input_gradient=bwd["input_gradient"],
            backward_finite=bwd["finite"],
        )

    def _dispatch_train_step(
        self,
        input_array: NDArray[Any] | None,
        target_array: NDArray[Any] | None,
        cohort_activity: NDArray[Any] | None,
    ) -> tuple[_GraphDispatchOutputs, _OptimizerDispatchOutputs]:
        self._require_open()
        if (
            self._advance_loaded is None
            or self._state_devices is None
            or self._activity_device is None
        ):
            raise ValueError("ExportedResidentSession was not opened with optimizer state")
        activity_dev = (
            self._activity_device
            if cohort_activity is None
            else _upload(self._device, np.asarray(cohort_activity, dtype=np.uint8))
        )
        graph = self._dispatch_graph(input_array, target_array)
        bindings = _OptimizerDeviceBindings(
            parameters=self._parameter_devices,
            gradients=graph.parameter_gradients,
            state=self._state_devices,
            activity=activity_dev,
        )
        opt = _dispatch_optimizer_step(
            self._manifest, self._advance_loaded, self._param_loaded, bindings
        )
        return graph, opt

    def step_train(
        self,
        input_array: NDArray[Any] | None = None,
        target_array: NDArray[Any] | None = None,
        cohort_activity: NDArray[Any] | None = None,
    ) -> float:
        """Execute one resident forward+backward+optimizer step with one final host sync."""
        graph, opt = self._dispatch_train_step(input_array, target_array, cohort_activity)
        loss_val = _read_train_step_status_and_loss(graph, opt)
        self._parameter_devices, self._state_devices = opt.parameters, opt.state
        return loss_val

    def step_train_resident(self, input_array: NDArray[Any], target_array: NDArray[Any]) -> None:
        """Execute one resident training step, synchronizing status without host loss readback."""
        graph, opt = self._dispatch_train_step(input_array, target_array, None)
        _check_train_step_status(graph, opt)
        self._parameter_devices, self._state_devices = opt.parameters, opt.state
        self._last_loss_device = graph.loss

    def read_last_loss(self) -> float:
        """Read the retained final-step scalar binary32 loss once at session finish."""
        self._require_open()
        if self._last_loss_device is None:
            raise ValueError("resident session has no completed training loss")
        return _read_binary32_loss(self._last_loss_device)

    def graph_routes(self) -> tuple[IreeRouteEvidence, ...]:
        """Return executed forward (and backward if loaded) route provenance."""
        if self._backward_loaded is not None:
            return (self._forward_route(), self._backward_route())
        return (self._forward_route(),)

    def read_parameters(self) -> dict[str, NDArray[Any]]:
        """Read resident master parameters to host in one batched HAL staging transfer."""
        self._require_open()
        if self._manifest.prepared_parameters:
            raise ValueError(
                "prepared-parameter prediction session does not retain fp32 master parameters"
            )
        return _read_device_map(self._manifest.parameter_names, self._parameter_devices)

    def read_state(self) -> dict[str, NDArray[Any]]:
        """Read resident optimizer state tensors to host in one batched HAL staging transfer."""
        self._require_open()
        if self._state_devices is None:
            raise ValueError("resident session has no optimizer state")
        return _read_device_map(tuple(self._state_devices), self._state_devices)

    def capture_graph_step(
        self,
        input_array: NDArray[Any] | None = None,
        target_array: NDArray[Any] | None = None,
    ) -> ExportedGraphExecutionResult:
        """Execute one forward+backward step through this session and capture all host outputs."""
        dispatched = self._dispatch_graph(input_array, target_array)
        return _read_graph_capture_result(
            self._manifest, self._runtime, dispatched, self.graph_routes()
        )


__all__ = [
    "F64_COMPILER_ARGUMENTS",
    "ExportedBackwardExecutionResult",
    "ExportedForwardExecutionResult",
    "ExportedGraphExecutionResult",
    "ExportedOptimizerStepResult",
    "ExportedResidentSession",
    "ExportedSessionInputs",
    "compile_exported_bundle_for_arguments",
]
