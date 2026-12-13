"""Given/When/Then contracts for the complete engine.backward transaction on CPU fake kernels.

The forward result, its activation cache and every backward kernel facade are production code; only
the device-module loaders and the executable-device predicate are replaced
(tests/engine/graph/engine_graph_test_support.py). Refusals must leave the one-use graph authority
unclaimed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    LossIdentity,
    NumericDataType,
)
from kamerton_triton.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import (
    BackwardResult,
    ForwardResult,
    GraphBackwardError,
    GraphBackwardErrorCode,
    ParameterRegistry,
    backward,
    forward,
)
from kamerton_triton.engine._execution_route import compute_element_dtype
from kamerton_triton.engine.cache.activation_cache import require_activation_cache
from kamerton_triton.kernels import KernelError, KernelErrorCode, KernelExecutionScope
from tests.engine.graph.engine_graph_test_support import (
    BATCH,
    GENERATION,
    RECEIPT_VALUE,
    admit,
    graph_input,
    graph_parameters,
    graph_target,
    host_values,
    install_graph_boundary,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.kernels.kernel_launch_test_support import FakeKernel
from tests.kernels.mean_squared_error.mean_squared_error_test_support import (
    FakeMeanSquaredErrorModule,
)

type TargetBuilder = Callable[[AdmittedConfiguration, pytest.MonkeyPatch], object]
type ForwardForgery = Callable[[ForwardResult, ParameterRegistry], ForwardResult]


def _forward(
    configuration: AdmittedConfiguration,
) -> tuple[ParameterRegistry, ForwardResult]:
    parameters = graph_parameters(configuration)
    result = forward(configuration, parameters, graph_input(configuration), batch_identity=BATCH)
    return parameters, result


def _unclaimed(
    configuration: AdmittedConfiguration, parameters: ParameterRegistry, result: ForwardResult
) -> bool:
    scope = KernelExecutionScope(BATCH, GENERATION)
    cache = result.activation_cache
    return (
        require_activation_cache(cache, configuration.configuration_sha256, scope, parameters)
        is cache
    )


def _foreign_target(_configuration: AdmittedConfiguration, _patch: pytest.MonkeyPatch) -> object:
    return object()


def _resized_target(configuration: AdmittedConfiguration, _patch: pytest.MonkeyPatch) -> object:
    view = graph_target(configuration)
    torch_backend.logical_tensor(view).resize_(9)
    return view


def _class_target(_configuration: AdmittedConfiguration, _patch: pytest.MonkeyPatch) -> object:
    return admit(torch.tensor([0, 1], dtype=torch.uint32))


def _fp64_target(_configuration: AdmittedConfiguration, _patch: pytest.MonkeyPatch) -> object:
    return admit(torch.full((2, 2), 0.25, dtype=torch.float64))


def _autograd_target(_configuration: AdmittedConfiguration, _patch: pytest.MonkeyPatch) -> object:
    tensor = torch.full((2, 2), 0.25, dtype=torch.float32, requires_grad=True)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(2))


def _hidden_target(configuration: AdmittedConfiguration, patch: pytest.MonkeyPatch) -> object:
    view = graph_target(configuration)
    patch.setattr(torch_backend, "has_executable_gpu_device", lambda item: item is not view)
    return view


def _remote_target(configuration: AdmittedConfiguration, patch: pytest.MonkeyPatch) -> object:
    view = graph_target(configuration)
    patch.setattr(torch_backend, "same_device", lambda _left, right: right is not view)
    return view


def _unset_forward(_result: ForwardResult, parameters: ParameterRegistry) -> ForwardResult:
    del parameters
    return object.__new__(ForwardResult)


def _mismatched_forward(result: ForwardResult, _parameters: ParameterRegistry) -> ForwardResult:
    forged = object.__new__(ForwardResult)
    object.__setattr__(forged, "_output", result.activation_cache.input_tensor)
    object.__setattr__(forged, "_activation_cache", result.activation_cache)
    return forged


def _write_target_then_sum(*arguments: object, **_keywords: object) -> None:
    target, partial_sums = arguments[1], arguments[2]
    assert isinstance(target, torch.Tensor)
    assert isinstance(partial_sums, torch.Tensor)
    target.add_(0.0)
    partial_sums.fill_(1.0)


class WhenGraphBackwardCompletesOnTheKernelBoundary:
    @pytest.mark.parametrize(
        ("loss", "output_bias", "compute_dtype"),
        (
            pytest.param(
                LossIdentity.MEAN_SQUARED_ERROR, False, NumericDataType.FP32, id="mse-fp32"
            ),
            pytest.param(
                LossIdentity.SOFTMAX_CROSS_ENTROPY, True, NumericDataType.FP32, id="sce-fp32-bias"
            ),
            pytest.param(
                LossIdentity.MEAN_SQUARED_ERROR, True, NumericDataType.BF16, id="mse-bf16-bias"
            ),
            pytest.param(
                LossIdentity.SOFTMAX_CROSS_ENTROPY, False, NumericDataType.BF16, id="sce-bf16"
            ),
        ),
    )
    def should_publish_the_loss_and_one_gradient_per_parameter(
        self,
        loss: LossIdentity,
        output_bias: bool,
        compute_dtype: NumericDataType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one complete forward result of an authenticated graph and its selected target
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(
            output_bias=output_bias, loss_identity=loss, compute_dtype=compute_dtype
        )
        parameters, result = _forward(configuration)

        # When: engine.backward consumes the forward result
        gradients = backward(configuration, parameters, result, graph_target(configuration))

        # Then: the scalar loss, graph input gradient and canonical registry are published
        assert host_values(gradients.loss) == [RECEIPT_VALUE]
        assert gradients.input_gradient.descriptor.shape_dimensions == (2, 3)
        assert gradients.input_gradient.descriptor.element_dtype is compute_element_dtype(
            configuration
        )
        registry = gradients.gradient_registry
        assert [entry.name for entry in registry] == [entry.name for entry in parameters]
        assert [entry.tensor_view.descriptor.shape_dimensions for entry in registry] == [
            entry.descriptor.shape.dimensions for entry in parameters
        ]
        assert {entry.tensor_view.descriptor.element_dtype for entry in registry} == {
            ElementDataType.FP32
        }
        assert (registry.batch_identity, registry.source_parameter_generation_id) == (
            BATCH,
            GENERATION,
        )

    def should_consume_the_forward_authority_exactly_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one forward result whose backward already completed once
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters, result = _forward(configuration)
        target = graph_target(configuration)
        backward(configuration, parameters, result, target)

        # When: the same forward result is offered to backward again
        with pytest.raises(KernelError) as captured:
            backward(configuration, parameters, result, target)

        # Then: the claimed activation cache is stale
        assert captured.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_keep_the_published_result_immutable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: one complete backward result
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters, result = _forward(configuration)
        published = backward(configuration, parameters, result, graph_target(configuration))

        # When: a caller rebinds its loss or constructs a result directly
        with pytest.raises(AttributeError) as rebinding:
            published.__setattr__("_loss", published.input_gradient)
        with pytest.raises(TypeError) as construction:
            BackwardResult()

        # Then: neither route changes or forges backward authority
        assert str(rebinding.value) == "BackwardResult is immutable"
        expected = "BackwardResult values are created only by engine.backward"
        assert str(construction.value) == expected


class WhenGraphBackwardRefusesItsInputs:
    def should_refuse_an_unimplemented_execution_route(self) -> None:
        # Given: an authenticated loss-bearing configuration with unsupported FP16 compute
        configuration = admitted_graph_configuration(compute_dtype=NumericDataType.FP16)

        # When: engine.backward admits the configuration
        with pytest.raises(GraphBackwardError) as captured:
            backward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(ForwardResult, object()),
                cast(TensorView, object()),
            )

        # Then: the unimplemented route is refused before any registry is read
        assert captured.value.code is GraphBackwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE

    def should_refuse_a_foreign_parameter_registry(self) -> None:
        # Given: an admitted strict configuration and a foreign registry object
        configuration = admitted_graph_configuration()

        # When: engine.backward authenticates the registry
        with pytest.raises(GraphBackwardError) as captured:
            backward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(ForwardResult, object()),
                cast(TensorView, object()),
            )

        # Then: the registry refusal precedes any forward-result inspection
        assert captured.value.code is GraphBackwardErrorCode.INVALID_PARAMETER_REGISTRY

    def should_refuse_a_value_that_is_not_a_forward_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an authentic registry and a foreign forward-result object
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters = graph_parameters(configuration)

        # When: engine.backward authenticates the forward result
        with pytest.raises(GraphBackwardError) as captured:
            backward(
                configuration,
                parameters,
                cast(ForwardResult, object()),
                graph_target(configuration),
            )

        # Then: only an exact ForwardResult carries graph authority
        assert captured.value.code is GraphBackwardErrorCode.INVALID_FORWARD_RESULT

    @pytest.mark.parametrize(
        "forge",
        (
            pytest.param(_unset_forward, id="unset-slots"),
            pytest.param(_mismatched_forward, id="output-not-cache-output"),
        ),
    )
    def should_refuse_a_forged_forward_result_as_stale(
        self, forge: ForwardForgery, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a real forward result reassembled into an exact but inconsistent ForwardResult
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters, result = _forward(configuration)
        forged = forge(result, parameters)

        # When: engine.backward authenticates the forged result
        with pytest.raises(KernelError) as captured:
            backward(configuration, parameters, forged, graph_target(configuration))

        # Then: the graph authority is reported stale and the real cache stays unclaimed
        assert captured.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert _unclaimed(configuration, parameters, result)

    @pytest.mark.parametrize(
        ("build", "code"),
        (
            pytest.param(_foreign_target, GraphBackwardErrorCode.INVALID_TARGET, id="foreign"),
            pytest.param(_resized_target, GraphBackwardErrorCode.INVALID_TARGET, id="resized"),
            pytest.param(_class_target, GraphBackwardErrorCode.INVALID_TARGET, id="class-indices"),
            pytest.param(_fp64_target, GraphBackwardErrorCode.INVALID_TARGET, id="fp64"),
            pytest.param(_autograd_target, GraphBackwardErrorCode.INVALID_TARGET, id="autograd"),
            pytest.param(
                _hidden_target, GraphBackwardErrorCode.GPU_DEVICE_UNAVAILABLE, id="no-device"
            ),
            pytest.param(_remote_target, GraphBackwardErrorCode.DEVICE_MISMATCH, id="other-device"),
        ),
    )
    def should_refuse_the_target_without_claiming_the_cache(
        self, build: TargetBuilder, code: GraphBackwardErrorCode, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one complete MSE forward result and exactly one defective target
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters, result = _forward(configuration)
        target = build(configuration, monkeypatch)

        # When: engine.backward admits the target
        with pytest.raises(GraphBackwardError) as captured:
            backward(configuration, parameters, result, cast(TensorView, target))

        # Then: the typed target refusal leaves the graph authority unclaimed
        assert captured.value.code is code
        monkeypatch.undo()
        install_graph_boundary(monkeypatch)
        assert _unclaimed(configuration, parameters, result)


class WhenGraphBackwardCannotPublishAtomically:
    def should_refuse_a_cache_that_no_longer_authenticates_for_backward(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a forward result whose retained final normalized view left the device afterwards
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters, result = _forward(configuration)
        retained = result.activation_cache.final_normalization.normalized
        monkeypatch.setattr(
            torch_backend, "has_executable_gpu_device", lambda view: view is not retained
        )

        # When: engine.backward mints its private working cache
        with pytest.raises(GraphBackwardError) as captured:
            backward(configuration, parameters, result, graph_target(configuration))

        # Then: the private transaction is refused as a publication failure
        assert captured.value.code is GraphBackwardErrorCode.RESULT_PUBLICATION_FAILED

    def should_refuse_a_target_written_during_the_transaction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a device loss launch that also writes the borrowed target in place
        squared_error = FakeMeanSquaredErrorModule()
        squared_error._mean_squared_error_partial_kernel = FakeKernel(_write_target_then_sum)
        install_graph_boundary(monkeypatch, squared_error=squared_error)
        configuration = admitted_graph_configuration()
        parameters, result = _forward(configuration)

        # When: engine.backward reaches atomic publication
        with pytest.raises(GraphBackwardError) as captured:
            backward(configuration, parameters, result, graph_target(configuration))

        # Then: the borrowed-epoch check refuses publication and the cache stays unclaimed
        assert captured.value.code is GraphBackwardErrorCode.BORROWED_VALUE_CHANGED
        assert _unclaimed(configuration, parameters, result)
