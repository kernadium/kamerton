"""One-shot execution entrypoints over JAX-exported StableHLO bundles on IREE."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...kernels.runtime_owner import _default_runtime
from ...kernels.storage_port import read_device_arrays_batched
from ..errors import EngineError, EngineErrorCode
from .dispatch import (
    ExportedGraphExecutionResult,
    ExportedOptimizerStepResult,
    ExportedSessionInputs,
    _dispatch_optimizer_step,
    _load_optimizer_modules,
    _OptimizerDeviceBindings,
    _upload,
    _upload_initial_state,
)
from .manifest import ExportedScenarioManifest
from .session import ExportedResidentSession


def execute_exported_graph(
    manifest: ExportedScenarioManifest,
    parameters_by_name: Mapping[str, NDArray[Any]],
    input_array: NDArray[Any],
    target_array: NDArray[Any],
) -> ExportedGraphExecutionResult:
    """Run exported forward and jax.grad backward via ExportedResidentSession."""
    with ExportedResidentSession(
        manifest, ExportedSessionInputs(parameters_by_name, input_array, target_array)
    ) as session:
        return session.capture_graph_step()


def execute_exported_optimizer_step(
    manifest: ExportedScenarioManifest,
    parameters_by_name: Mapping[str, NDArray[Any]],
    gradients_by_name: Mapping[str, NDArray[Any]],
    state_arrays_by_name: Mapping[str, NDArray[Any]],
    cohort_activity: NDArray[Any],
) -> ExportedOptimizerStepResult:
    """Run exported optimizer advance and parameter updates via the single dispatch path."""
    runtime = _default_runtime()
    device = runtime.borrow_device()
    advance_loaded, param_loaded = _load_optimizer_modules(runtime, manifest)
    bindings = _OptimizerDeviceBindings(
        parameters={
            name: _upload(device, np.asarray(parameters_by_name[name], dtype=np.float32))
            for name in manifest.parameter_names
        },
        gradients={
            name: _upload(device, np.asarray(gradients_by_name[name], dtype=np.float32))
            for name in manifest.parameter_names
        },
        state=_upload_initial_state(device, manifest, state_arrays_by_name),
        activity=_upload(device, np.asarray(cohort_activity, dtype=np.uint8)),
    )
    opt = _dispatch_optimizer_step(manifest, advance_loaded, param_loaded, bindings)
    param_names = tuple(spec.parameter_name for spec, _loaded in param_loaded)
    state_names = tuple(opt.state)
    batched = read_device_arrays_batched(
        (
            opt.advance_ok,
            *(ok_dev for _name, ok_dev in opt.parameter_oks),
            *(opt.parameters[name] for name in param_names),
            *(opt.state[name] for name in state_names),
        )
    )
    if not bool(batched[0].item()):
        raise EngineError(
            EngineErrorCode.NONFINITE,
            "JAX-exported IREE cohort advance reported invalid optimizer state",
        )
    ok_end = 1 + len(opt.parameter_oks)
    for (param_name, _ok_dev), ok_arr in zip(opt.parameter_oks, batched[1:ok_end], strict=True):
        if not bool(ok_arr.item()):
            raise EngineError(
                EngineErrorCode.NONFINITE,
                f"JAX-exported IREE optimizer update reported nonfinite/invalid state for "
                f"{param_name}",
            )
    param_end = ok_end + len(param_names)
    next_parameters = dict(zip(param_names, batched[ok_end:param_end], strict=True))
    next_state = dict(zip(state_names, batched[param_end:], strict=True))
    routes = (
        runtime.route(
            advance_loaded,
            numeric_route="jax_exported_stablehlo_optimizer_advance",
            nonfinite_status_route="device_is_finite_boolean_and_reduction",
        ),
        *(
            runtime.route(
                loaded,
                numeric_route=f"jax_exported_stablehlo_optimizer_{spec.storage_kind}",
                nonfinite_status_route="device_is_finite_boolean_and_reduction",
            )
            for spec, loaded in param_loaded
        ),
    )
    return ExportedOptimizerStepResult(
        parameters=next_parameters,
        state_arrays=next_state,
        routes=routes,
        compiler_arguments=runtime.target.compiler_arguments,
    )


__all__ = [
    "execute_exported_graph",
    "execute_exported_optimizer_step",
]
