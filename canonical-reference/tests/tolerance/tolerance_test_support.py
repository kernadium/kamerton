"""Existing small graph fixtures and captured traces for tolerance boundary tests."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.diagnostics import (
    gradient_row_evidence,
    tolerance_calibration,
)
from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedToleranceScope
from kamerton_canonical.diagnostics.tolerance_comparison_identity import calibrated_comparison_id
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.engine import (
    BackwardRequest,
    CachedForwardRequest,
    ForwardNumericRequest,
    backward,
    forward,
    parameter_specs,
)
from kamerton_canonical.kernels.numeric_trace import NumericTrace
from kamerton_canonical.runner.tolerance_evidence import tolerance_asset

_CONFIGURATION_SHA256 = "c" * 64


def asset_configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def asset_workload(loss_identity: LossIdentity) -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=2, loss_identity=loss_identity)


def asset_parameters(configuration: ModelConfiguration) -> dict[str, NDArray[np.float32]]:
    result: dict[str, NDArray[np.float32]] = {}
    value = np.float32(0.05)
    for spec in parameter_specs(configuration):
        if spec.kind == "normalization_scale":
            tensor = np.ones(spec.shape, dtype=np.float32)
        else:
            tensor = np.arange(np.prod(spec.shape), dtype=np.float32).reshape(spec.shape)
            tensor = (tensor + np.float32(1.0)) * value
            value += np.float32(0.01)
        result[spec.name] = tensor
    return result


def asset_input() -> NDArray[np.float32]:
    return np.array([[0.2, -0.4], [0.6, 0.1]], dtype=np.float32)


def asset_target(loss_identity: LossIdentity) -> NDArray[np.float32] | NDArray[np.uint32]:
    if loss_identity == "mean_squared_error":
        return np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)
    return np.array([0, 1], dtype=np.uint32)


def captured_run(
    loss_identity: LossIdentity,
    numeric_mode: NumericMode = "fp32",
) -> tuple[ModelConfiguration, WorkloadConfiguration, NumericTrace, NumericTrace]:
    configuration = asset_configuration()
    workload_configuration = asset_workload(loss_identity)
    parameters = asset_parameters(configuration)
    result = forward(
        configuration,
        workload_configuration,
        parameters,
        asset_input(),
        CachedForwardRequest(
            "tol-asset",
            _CONFIGURATION_SHA256,
            ForwardNumericRequest(
                numeric_mode=numeric_mode,
                capture_numeric_trace=True,
            ),
        ),
    )
    backward_result = backward(
        configuration,
        workload_configuration,
        parameters,
        result,
        BackwardRequest(asset_target(loss_identity), _CONFIGURATION_SHA256),
    )
    assert result.numeric_trace is not None
    assert backward_result.numeric_trace is not None
    return (
        configuration,
        workload_configuration,
        result.numeric_trace,
        backward_result.numeric_trace,
    )


@dataclass(frozen=True, slots=True)
class _EdgeContext:
    configuration: ModelConfiguration
    workload_configuration: WorkloadConfiguration
    trace: NumericTrace
    fp32_asset: tolerance_asset.GraphPhaseToleranceAsset
    bf16_asset: tolerance_asset.GraphPhaseToleranceAsset


def edge_parameters(configuration: ModelConfiguration) -> dict[str, NDArray[np.float32]]:
    return {
        spec.name: (
            np.ones(spec.shape, dtype=np.float32)
            if spec.kind == "normalization_scale"
            else np.full(spec.shape, np.float32(0.125), dtype=np.float32)
        )
        for spec in parameter_specs(configuration)
    }


def edge_capture(
    configuration: ModelConfiguration,
    parameters: dict[str, NDArray[np.float32]],
    numeric_mode: NumericMode,
) -> tuple[NumericTrace, tolerance_asset.GraphPhaseToleranceAsset]:
    result = forward(
        configuration,
        edge_workload(),
        parameters,
        np.asarray([[0.25]], dtype=np.float32),
        CachedForwardRequest(
            "tolerance-contract-edge",
            _CONFIGURATION_SHA256,
            ForwardNumericRequest(
                numeric_mode=numeric_mode,
                capture_numeric_trace=True,
            ),
        ),
    )
    assert result.numeric_trace is not None
    asset = tolerance_asset.derive_graph_phase_tolerance_asset(
        configuration, edge_workload(), "canonical_forward_v1", numeric_mode, result.numeric_trace
    )
    return result.numeric_trace, asset


def edge_workload() -> WorkloadConfiguration:
    return WorkloadConfiguration(batch_size=1, loss_identity="mean_squared_error")


def assert_unlisted_tuple_is_analytic(scope: CalibratedToleranceScope, name: str) -> None:
    """Exercise both comparison views and the row join, retaining each independent predicate."""
    direct = tolerance_calibration.resolve_calibrated_role(scope, "graph", name, "0" * 64)
    compared = tolerance_calibration.resolve_calibrated_comparisons(
        scope, (("graph", calibrated_comparison_id("graph", name)),), "0" * 64
    )
    assert direct is None
    assert not isinstance(compared, NoEvidence) and tuple(compared.values()) == (None,)
    assert gradient_row_evidence.resolve_gradient_row_evidence(scope, name) is None
