"""Given/When/Then contracts for the complete engine.predict transaction on CPU fake kernels.

``predict`` runs the graph forward for output only, or for output and loss, without building any
backward cache, then publishes fresh values after checking that no borrowed operand changed. The
graph kernels are the CPU fakes of tests/engine/graph/engine_graph_test_support.py (structural
values; only the device boundary is replaced). Each test fixes one published result or one refusal.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import LossIdentity, NumericDataType
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine import (
    GraphForwardError,
    GraphForwardErrorCode,
    predict,
)
from kamerton_triton.engine.prediction import prediction as prediction_module
from tests.engine.graph.engine_graph_test_support import (
    BATCH,
    admit,
    graph_input,
    graph_parameters,
    graph_target,
    host_values,
    install_graph_boundary,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration


class WhenPredictionCompletes:
    @pytest.mark.parametrize(
        ("loss", "compute_dtype", "loss_present"),
        (
            pytest.param(None, NumericDataType.FP32, False, id="output-only-fp32"),
            pytest.param(None, NumericDataType.BF16, False, id="output-only-bf16"),
            pytest.param(
                LossIdentity.MEAN_SQUARED_ERROR, NumericDataType.FP32, True, id="squared-error"
            ),
            pytest.param(
                LossIdentity.SOFTMAX_CROSS_ENTROPY, NumericDataType.FP32, True, id="cross-entropy"
            ),
        ),
    )
    def should_publish_a_fresh_output_and_exactly_the_configured_loss(
        self,
        monkeypatch: pytest.MonkeyPatch,
        loss: LossIdentity | None,
        compute_dtype: NumericDataType,
        loss_present: bool,
    ) -> None:
        # Given: an authenticated graph, its registry, one input and the configured target
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(
            loss_identity=loss, compute_dtype=compute_dtype
        )
        parameters = graph_parameters(configuration)
        target = graph_target(configuration) if loss is not None else None

        # When: engine.predict runs once
        result = predict(
            configuration,
            parameters,
            graph_input(configuration),
            target=target,
            batch_identity=BATCH,
        )

        # Then: the output has the configured head shape and compute dtype; the loss is scalar
        descriptor = result.output.descriptor
        expected_dtype = (
            ElementDataType.BF16 if compute_dtype is NumericDataType.BF16 else ElementDataType.FP32
        )
        assert (descriptor.shape_dimensions, descriptor.element_dtype) == ((2, 2), expected_dtype)
        assert (result.loss is not None) is loss_present
        if result.loss is not None:
            assert result.loss.descriptor.shape_dimensions == ()


def _foreign_type(_target: TensorView) -> object:
    return torch.zeros((2, 2))


def _wrong_shape(_target: TensorView) -> object:
    return admit(torch.zeros((2, 3), dtype=torch.float32))


def _requires_grad(_target: TensorView) -> object:
    return admit(torch.zeros((2, 2), dtype=torch.float32, requires_grad=True))


def _rebound(target: TensorView) -> object:
    torch_backend.logical_tensor(target).set_(
        torch.zeros((2, 2)).untyped_storage(), 0, (2, 2), (2, 1)
    )
    return target


class WhenPredictionRefusesItsTarget:
    @pytest.mark.parametrize(
        ("forge", "message"),
        (
            pytest.param(_foreign_type, "target is not a TensorView", id="framework-tensor"),
            pytest.param(
                _wrong_shape, "prediction requires the declared source target", id="wrong-shape"
            ),
            pytest.param(
                _requires_grad,
                "prediction requires the declared source target",
                id="requires-grad",
            ),
            pytest.param(
                _rebound, "prediction target storage binding changed", id="storage-rebound"
            ),
        ),
    )
    def should_refuse_the_target_before_any_kernel_launch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        forge: Callable[[TensorView], object],
        message: str,
    ) -> None:
        # Given: a squared-error graph and a target that breaks one declared rule
        boundary = install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        target = forge(graph_target(configuration))

        # When: engine.predict is asked to run with it
        with pytest.raises(GraphForwardError) as refused:
            predict(
                configuration,
                graph_parameters(configuration),
                graph_input(configuration),
                target=target,  # type: ignore[arg-type]  # negative control: forged targets
                batch_identity=BATCH,
            )

        # Then: the typed target refusal names the rule and no multiplication launched
        assert (refused.value.code, str(refused.value)) == (
            GraphForwardErrorCode.INVALID_TARGET,
            message,
        )
        assert boundary.matrix.calls == []

    def should_refuse_a_target_on_another_device(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a device predicate that places the target away from the input
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        target = graph_target(configuration)
        monkeypatch.setattr(torch_backend, "same_device", lambda _anchor, view: view is not target)

        # When: engine.predict runs
        with pytest.raises(GraphForwardError) as refused:
            predict(
                configuration,
                graph_parameters(configuration),
                graph_input(configuration),
                target=target,
                batch_identity=BATCH,
            )

        # Then: the device mismatch has its own code
        assert refused.value.code is GraphForwardErrorCode.DEVICE_MISMATCH


class WhenPredictionCannotPublish:
    def should_refuse_an_input_written_during_the_transaction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an input conversion that also writes the borrowed input in place
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(loss_identity=None)
        convert = kernels.dtype_conversion

        def converting_then_writing(
            source: TensorView, *arguments: object, **keywords: object
        ) -> object:
            converted = convert(source, *arguments, **keywords)  # type: ignore[arg-type]  # negative control: forwards the facade's own arguments
            torch_backend.logical_tensor(source).add_(0.0)
            return converted

        monkeypatch.setattr(kernels, "dtype_conversion", converting_then_writing)

        # When: engine.predict reaches publication
        with pytest.raises(GraphForwardError) as refused:
            predict(
                configuration,
                graph_parameters(configuration),
                graph_input(configuration),
                target=None,
                batch_identity=BATCH,
            )

        # Then: the borrowed-epoch check refuses publication
        assert (refused.value.code, str(refused.value)) == (
            GraphForwardErrorCode.BORROWED_VALUE_CHANGED,
            "prediction operands changed",
        )

    def should_refuse_an_output_that_fails_fresh_authentication(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an output validator that rejects the fresh prediction output
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(loss_identity=None)

        def rejecting(*_arguments: object) -> None:
            raise ValueError("synthetic output authentication failure")

        monkeypatch.setattr(prediction_module, "validate_fresh_compute_output", rejecting)

        # When: engine.predict reaches publication
        with pytest.raises(GraphForwardError) as refused:
            predict(
                configuration,
                graph_parameters(configuration),
                graph_input(configuration),
                target=None,
                batch_identity=BATCH,
            )

        # Then: publication fails as a whole and keeps the validator's cause
        assert (refused.value.code, str(refused.value)) == (
            GraphForwardErrorCode.RESULT_PUBLICATION_FAILED,
            "prediction output authentication failed",
        )
        assert str(refused.value.__cause__) == "synthetic output authentication failure"

    def should_leave_the_input_values_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: one input whose values are recorded before prediction
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration(loss_identity=None)
        input_tensor = graph_input(configuration)
        before = host_values(input_tensor)

        # When: engine.predict runs output-only
        predict(
            configuration,
            graph_parameters(configuration),
            input_tensor,
            target=None,
            batch_identity=BATCH,
        )

        # Then: the borrowed input holds exactly its original values
        assert host_values(input_tensor) == before
