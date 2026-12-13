from typing import Literal

import pytest
import torch
from kamerton_canonical.configuration import OptimizerConfiguration, OptimizerVariantPayload
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference

from kamerton_pytorch.graph import InferenceGraph, resident_graph
from kamerton_pytorch.training import native_adamw, train_batch
from kamerton_pytorch.training_session import ResidentTraining, TrainingBatch, TrainingPlan
from kamerton_pytorch.training_state import capture_master_weights


def _bias_only_graph(classes: int = 1) -> InferenceGraph:
    return InferenceGraph(
        {
            "input_projection.weight": torch.ones(1, 1),
            "final_normalization.normalization_scale": torch.ones(1),
            "output_projection.weight": torch.zeros(classes, 1),
            "output_projection.bias": torch.ones(classes),
        },
        block_count=0,
        epsilon=1.0,
    )


def _configuration() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="adamw32",
        learning_rate=0.5,
        beta_one=0.0,
        beta_two=0.0,
        optimizer_epsilon=2.0,
        weight_decay=0.5,
        variant_payload=OptimizerVariantPayload(),
    )


@pytest.mark.parametrize("mode", ("fp32", "bf16"), ids=("fp32", "bf16"))
def test_should_update_native_masters_when_bias_has_a_known_gradient(
    mode: Literal["fp32", "bf16"],
) -> None:
    # Given: the output is just its unit bias; all other gradients are zero.
    graph = _bias_only_graph()
    optimizer = native_adamw(graph, _configuration())
    # When: one sample has target 2, so MSE is 1 and the bias gradient is -2.
    loss = train_batch(
        graph,
        optimizer,
        (torch.zeros(1, 1), torch.full((1, 1), 2.0)),
        loss_identity="mean_squared_error",
        numeric_mode=mode,
    )
    # Then: bias increases by 0.5 * 2 / (2 + 2); scale receives only decay.
    assert torch.equal(loss, torch.tensor(1.0))
    assert not loss.requires_grad
    assert graph.output_bias is not None
    assert torch.equal(graph.output_bias, torch.tensor([1.25]))
    assert torch.equal(graph.scale, torch.tensor([0.75]))
    assert all(parameter.dtype == torch.float32 for parameter in graph.parameters())
    state = optimizer.state[graph.output_bias]
    expected_gradient = -2.0
    assert state["exp_avg"].item() == expected_gradient
    assert state["exp_avg_sq"].item() == expected_gradient**2
    assert state["step"].item() == 1
    with pytest.raises(ValueError, match="step counter"):
        capture_master_weights(graph, optimizer, completed_steps=2)


def test_should_average_class_gradients_when_training_with_cross_entropy() -> None:
    # Given: equal starting logits and three of four labels in class 1.
    graph = _bias_only_graph(classes=2)
    optimizer = native_adamw(graph, _configuration())
    # When: applying one native cross-entropy update.
    loss = train_batch(
        graph,
        optimizer,
        (torch.zeros(4, 1), torch.tensor([1, 0, 1, 1])),
        loss_identity="softmax_cross_entropy",
        numeric_mode="fp32",
    )
    # Then: the known mean loss and the updated biases both agree.
    torch.testing.assert_close(loss, torch.log(torch.tensor(2.0)))
    # Mean bias gradients are +1/4 and -1/4. With zero betas, each AdamW update is 1/18.
    assert graph.output_bias is not None
    torch.testing.assert_close(graph.output_bias, torch.tensor([1 - 1 / 18, 1 + 1 / 18]))


def _batch_and_plan(target_value: float) -> tuple[TrainingBatch, TrainingPlan]:
    source = RequestArtifactReference(
        name="input",
        contract_id="test",
        media_type="test",
        path="input",
        byte_count="4",
        sha256="a" * 64,
    )
    target = RequestArtifactReference(
        name="target",
        contract_id="test",
        media_type="test",
        path="target",
        byte_count="4",
        sha256="b" * 64,
    )
    batch = TrainingBatch((source, target), (torch.zeros(1, 1), torch.full((1, 1), target_value)))
    plan = TrainingPlan(
        loss_identity="mean_squared_error",
        numeric_mode="fp32",
        step_limit=3,
        cyclic=True,
        initial_generation="0" * 64,
        request_sha256="c" * 64,
    )
    return batch, plan


def test_should_keep_updated_parameters_when_training_across_commands() -> None:
    # Given: one resident pair with target 2 and a cyclic plan permitting three updates.
    batch, plan = _batch_and_plan(2.0)
    # When: two separate RUN requests complete and FINISH captures the actual prefix.
    with ResidentTraining(_bias_only_graph(), _configuration(), (batch,), plan) as session:
        session.run(1)
        session.run(1)
        captured = session.finish_session()
        # Then: the second loss used the updated bias of 1.25, not the starting value of 1.
        (last,) = captured.steps
        assert last["loss"] == (2.0 - 1.25) ** 2
        # Independent SHA-256 framing: domain, four length-prefixed ASCII digests, u64 step.
        assert last["incoming_parameter_generation_id"] == (
            "d7c3c6f638dd9aa3d64d3da94a4e508c4b6db26313e8cbe380a0282edafe9309"
        )
        assert last["outgoing_parameter_generation_id"] == (
            "497444e86c0bd8fbd167ba55ed5fd3f8f081483f315b324485e2a21d44723fb6"
        )
        assert {record.name for record in captured.masters} == {
            "input_projection.weight",
            "final_normalization.normalization_scale",
            "output_projection.weight",
            "output_projection.bias",
        }
        with pytest.raises(RuntimeError, match="finalized"):
            session.run(1)


def test_should_discard_range_when_an_earlier_loss_overflows() -> None:
    # Given: a finite FP32 target whose squared error overflows, followed by an ordinary pair.
    overflow, plan = _batch_and_plan(1e20)
    ordinary, _ = _batch_and_plan(2.0)
    with ResidentTraining(
        _bias_only_graph(), _configuration(), (overflow, ordinary), plan
    ) as session:
        # When: both updates are requested together, the cyclic tracker retains only its last loss.
        with pytest.raises(FloatingPointError, match="non-finite loss"):
            session.run(2)
        # Then: the earlier overflow cannot be hidden by that last loss or published as success.
        with pytest.raises(RuntimeError, match="closed"):
            session.finish_session()


def test_should_synchronize_cuda_stream_before_checking_finiteness_when_training_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a resident training session targeting a ROCm CUDA device with instrumented stream sync.
    events: list[str] = []
    batch, plan = _batch_and_plan(2.0)

    class _ObservedStream:
        def synchronize(self) -> None:
            events.append("sync")

    class _ObservedFinite:
        def __and__(self, _other: object) -> _ObservedFinite:
            return self

        def item(self) -> bool:
            events.append("finite_item")
            return True

    def _current_stream(device: torch.device) -> _ObservedStream:
        assert device == torch.device("cuda:0")
        return _ObservedStream()

    monkeypatch.setattr(torch.cuda, "current_stream", _current_stream)
    monkeypatch.setattr(torch, "isfinite", lambda _loss: _ObservedFinite())
    with ResidentTraining(_bias_only_graph(), _configuration(), (batch,), plan) as session:
        session._device = torch.device("cuda:0")
        # When: one training range executes on the ROCm device path.
        session.run(1)
        # Then: stream synchronization completes strictly before reading the finiteness flag.
        assert events == ["sync", "finite_item"]


def test_should_close_resident_session_when_training_step_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a resident training session whose native step raises a device runtime failure.
    batch, plan = _batch_and_plan(2.0)

    def _fail_step(*_arguments: object, **_kwargs: object) -> torch.Tensor:
        raise RuntimeError("HIP out of memory")

    monkeypatch.setattr("kamerton_pytorch.training_session.train_batch", _fail_step)
    session = ResidentTraining(_bias_only_graph(), _configuration(), (batch,), plan)
    # When: running a step hits the device runtime failure.
    with pytest.raises(RuntimeError, match="HIP out of memory"):
        session.run(1)
    # Then: the session closes immediately and refuses finalization.
    with pytest.raises(RuntimeError, match="closed"):
        session.finish_session()


@pytest.mark.parametrize(
    ("hip_version", "cuda_available", "expected_error", "pattern"),
    [
        (None, False, ValueError, "ROCm build"),
        ("7.1.0", False, RuntimeError, "not visible"),
    ],
    ids=("no-hip-build", "device-invisible"),
)
def test_should_refuse_rocm_graph_when_rocm_runtime_or_device_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    hip_version: str | None,
    cuda_available: bool,
    expected_error: type[Exception],
    pattern: str,
) -> None:
    # Given: CPU master tensors and an unavailable ROCm runtime or invisible GPU device.
    parameters = {
        name: parameter.detach().clone() for name, parameter in _bias_only_graph().named_masters()
    }
    monkeypatch.setattr(torch.version, "hip", hip_version)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    # When: requesting a ROCm resident graph on that runtime.
    # Then: it refuses explicitly without CPU fallback.
    with pytest.raises(expected_error, match=pattern):
        resident_graph(parameters, block_count=0, epsilon=1.0, device=torch.device("cuda:0"))
