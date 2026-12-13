"""Physical no-retain graph execution against existing independent graph oracles."""

import gc
import weakref
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import AdmittedConfiguration, LossIdentity, NumericDataType
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import ParameterRegistry, forward, initialize, predict
from kamerton_triton.engine.cache.activation_cache import ActivationCache
from kamerton_triton.kernels import KernelError, KernelErrorCode
from tests.engine.graph.graph_forward_test_support import (
    admitted_graph_configuration,
    graph_input,
    graph_target,
)
from tests.engine.graph.graph_tolerance_test_support import graph_loss_check, graph_output_check
from tests.engine.prediction.test_prediction_operator_contract import forbid_backward_caches
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


@pytest.mark.parametrize(
    "compute_dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("output_bias", [False, True], ids=["biasless", "biased"])
@pytest.mark.parametrize(
    "loss_identity",
    [None, LossIdentity.MEAN_SQUARED_ERROR, LossIdentity.SOFTMAX_CROSS_ENTROPY],
    ids=["output_only", "mse", "softmax"],
)
class WhenTheNoRetainGraphExecutesOnGpu:
    def should_match_existing_graph_math_without_creating_or_retaining_backward_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
        compute_dtype: NumericDataType,
        output_bias: bool,
        loss_identity: LossIdentity | None,
    ) -> None:
        # Given: independent expected math and the cached route's output before caches are forbidden
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration(
            compute_dtype=compute_dtype, output_bias=output_bias, loss_identity=loss_identity
        )
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        input_tensor, input_view = graph_input(torch_backend.logical_tensor(anchor).device)
        check_output = graph_output_check(compute_dtype, configuration, parameters, input_tensor)
        cached = forward(configuration, parameters, input_view, batch_identity="cached_prediction")
        target, check_loss = _loss_check(
            configuration, parameters, (input_tensor, cached.activation_cache), loss_identity
        )
        forbid_backward_caches(monkeypatch)
        created: list[weakref.ReferenceType[torch.Tensor]] = []
        original = torch_backend.admit_contiguous_tensor

        def admit(tensor: object) -> TensorView:
            value = original(tensor)
            created.append(weakref.ref(torch_backend.logical_tensor(value)))
            return value

        monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", admit)

        # When: prediction executes the actual no-retain kernels and optional scalar loss
        result = predict(
            configuration, parameters, input_view, target=target, batch_identity="prediction"
        )
        gc.collect()

        # Then: output bits match cached arithmetic, independent limits hold (BF16 under TOL-001),
        # and temporaries die
        actual = torch_backend.logical_tensor(result.output)
        assert torch.equal(actual, torch_backend.logical_tensor(cached.output))
        check_output(actual)
        retained = {id(actual)}
        if check_loss is None:
            assert result.loss is None
        else:
            assert result.loss is not None
            loss = torch_backend.logical_tensor(result.loss)
            retained.add(id(loss))
            check_loss(loss)
        assert created
        assert all(item() is None or id(item()) in retained for item in created)


def _loss_check(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    forward_inputs: tuple[torch.Tensor, ActivationCache],
    loss_identity: LossIdentity | None,
) -> tuple[TensorView | None, Callable[[torch.Tensor], None] | None]:
    if loss_identity is None:
        return None, None
    input_tensor, engine_cache = forward_inputs
    target_tensor, target = graph_target(loss_identity, input_tensor.device)
    compute_dtype = configuration.execution_configuration.compute_data_type
    return target, graph_loss_check(
        compute_dtype, configuration, parameters, (input_tensor, target_tensor), engine_cache
    )


@pytest.mark.parametrize("nonfinite_role", ["input", "target"], ids=["input", "target"])
class WhenNoRetainPredictionFailsItsStrictPhase:
    def should_publish_nothing_and_allow_retry_with_unmodified_parameters(
        self, monkeypatch: pytest.MonkeyPatch, nonfinite_role: str
    ) -> None:
        # Given: one nonfinite source operand and forbidden backward-cache constructors
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration(compute_dtype=NumericDataType.BF16)
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        device = torch_backend.logical_tensor(anchor).device
        input_tensor, input_view = graph_input(device)
        target_tensor, target = graph_target(LossIdentity.MEAN_SQUARED_ERROR, device)
        source = input_tensor if nonfinite_role == "input" else target_tensor
        original = source.clone()
        before = [torch_backend.logical_tensor(entry.tensor_view).clone() for entry in parameters]
        source.fill_(float("nan"))
        forbid_backward_caches(monkeypatch)

        # When: strict prediction fails and the exact source is repaired for a fresh attempt
        with pytest.raises(KernelError) as failure:
            predict(configuration, parameters, input_view, target=target, batch_identity="invalid")
        source.copy_(original)
        result = predict(
            configuration, parameters, input_view, target=target, batch_identity="retry"
        )

        # Then: the strict error exposes no partial result and all master bytes survive retry
        assert failure.value.code is KernelErrorCode.NONFINITE
        assert result.loss is not None
        assert all(
            torch.equal(saved, torch_backend.logical_tensor(entry.tensor_view))
            for saved, entry in zip(before, parameters, strict=True)
        )
