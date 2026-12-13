"""Host admission and publication guards for genuine no-retain graph prediction."""

from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.forward_runtime import TorchEngineDeviceOperations
from kamerton_triton.configuration import LossIdentity
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import (
    GraphForwardError,
    GraphForwardErrorCode,
    ParameterRegistry,
    forward,
    predict,
)
from kamerton_triton.engine._owned_tensor import BorrowedTensorEpoch
from kamerton_triton.engine.forward import _ForwardExecution
from kamerton_triton.engine.prediction import prediction
from kamerton_triton.engine.prediction.prediction import _publish_prediction, _require_target
from tests.engine.graph.engine_graph_test_support import (
    BATCH,
    graph_input,
    graph_parameters,
    graph_target,
    install_graph_boundary,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.kernels.kernel_view_test_support import view
from tests.random_number_generation.parameter_initialization_test_support import torch_engine_device


class WhenRetainedForwardPublishesScalarLoss:
    @pytest.mark.parametrize(
        ("fault", "code"),
        [
            pytest.param(
                "missing", GraphForwardErrorCode.RESULT_PUBLICATION_FAILED, id="missing-loss"
            ),
            pytest.param(
                "invalid", GraphForwardErrorCode.RESULT_PUBLICATION_FAILED, id="invalid-loss"
            ),
            pytest.param(
                "mutated", GraphForwardErrorCode.BORROWED_VALUE_CHANGED, id="parameter-mutation"
            ),
        ],
    )
    def should_preserve_native_publication_errors_and_all_borrowed_epochs(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fault: str,
        code: GraphForwardErrorCode,
    ) -> None:
        # Given: a retained graph whose optional scalar-loss seam violates one publication rule.
        install_graph_boundary(monkeypatch)
        configuration = admitted_graph_configuration()
        parameters = graph_parameters(configuration)
        result = forward(
            configuration, parameters, graph_input(configuration), batch_identity=BATCH
        )
        original = prediction._predict_loss

        def fail(
            execution: _ForwardExecution, output: TensorView, target: TensorView | None
        ) -> TensorView | None:
            loss = original(execution, output, target)
            if fault == "missing":
                return None
            if fault == "invalid":
                return output
            torch_backend.logical_tensor(parameters["input_projection.weight"].tensor_view).add_(
                1.0
            )
            return loss

        monkeypatch.setattr(prediction, "_predict_loss", fail)
        # When: loss publication authenticates fresh scalar storage and the complete epoch.
        with pytest.raises(GraphForwardError) as failure:
            prediction.loss_from_forward(
                configuration, parameters, result, graph_target(configuration)
            )
        # Then: callers receive the native publication class, not an assertion or raw storage error.
        assert failure.value.code is code


class WhenPredictionAuthenticatesConfiguration:
    def should_refuse_stale_configuration_before_inspecting_other_arguments(self) -> None:
        # Given: the exact configuration object no longer carries its authenticated digest
        configuration = admitted_graph_configuration(loss_identity=None)
        object.__setattr__(configuration, "configuration_sha256", "0" * 64)

        # When: the no-retain graph route is selected with deliberately invalid other arguments
        with pytest.raises(GraphForwardError) as failure:
            predict(
                configuration,
                cast(ParameterRegistry, object()),
                cast(TensorView, object()),
                target=None,
                batch_identity="prediction",
            )

        # Then: configuration authentication rejects before any storage or kernel access
        assert failure.value.code is GraphForwardErrorCode.INVALID_CONFIGURATION


@pytest.mark.parametrize(
    ("loss", "target"),
    [
        pytest.param(None, view([[0.0, 0.0], [0.0, 0.0]]), id="unrequested_target"),
        pytest.param(LossIdentity.MEAN_SQUARED_ERROR, None, id="missing_target"),
        pytest.param(LossIdentity.MEAN_SQUARED_ERROR, view([0.0, 0.0]), id="mse_rank"),
        pytest.param(
            LossIdentity.MEAN_SQUARED_ERROR,
            view([[0.0, 0.0], [0.0, 0.0]], dtype=torch.bfloat16),
            id="mse_requires_source_fp32",
        ),
        pytest.param(LossIdentity.SOFTMAX_CROSS_ENTROPY, view([0.0, 1.0]), id="class_dtype"),
    ],
)
class WhenPredictionRequiresAnExplicitSourceTarget:
    def should_refuse_mismatched_target_before_graph_execution(
        self, loss: LossIdentity | None, target: TensorView | None
    ) -> None:
        # Given: the requested loss and original target violate the closed ordinary shape
        configuration = admitted_graph_configuration(loss_identity=loss)

        # When: prediction authenticates its target before graph computation
        with pytest.raises(GraphForwardError) as failure:
            _require_target(configuration, target, torch_engine_device(view([[1.0]])))

        # Then: no alternate loss or source dtype is inferred
        assert failure.value.code is GraphForwardErrorCode.INVALID_TARGET


class WhenPredictionPublishesOnlyCompleteValues:
    def should_refuse_borrowed_mutation_and_allow_a_fresh_epoch_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an original input changes after its epoch was recorded
        configuration = admitted_graph_configuration(loss_identity=None)
        source = view([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        borrowed = BorrowedTensorEpoch.capture((source,), TorchEngineDeviceOperations())
        output = view([[0.0, 0.0], [0.0, 0.0]])
        torch_backend.logical_tensor(source).add_(1.0)
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)

        # When: publication authenticates the stale epoch and then a separately fresh one
        with pytest.raises(GraphForwardError) as failure:
            _publish_prediction(configuration, borrowed, output, None)
        retried = _publish_prediction(
            configuration,
            BorrowedTensorEpoch.capture((source,), TorchEngineDeviceOperations()),
            output,
            None,
        )

        # Then: no stale output is returned and the result retains only output and absent loss
        assert failure.value.code is GraphForwardErrorCode.BORROWED_VALUE_CHANGED
        assert retried.output is output
        assert retried.loss is None
        assert retried.__slots__ == ("output", "loss")
