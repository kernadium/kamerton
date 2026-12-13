"""Resident training ranges using the same native AdamW instance across commands."""

from dataclasses import dataclass
from typing import Literal

import torch
from kamerton_canonical.configuration import OptimizerConfiguration
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_canonical.tensorpack import TensorRecord
from kamerton_python_shared.optimizer.state.values import optimizer_apply_generation
from kamerton_python_shared.training.train_sequence import PreparedTrainSessionBase

from .graph import InferenceGraph
from .training import native_adamw, train_batch
from .training_state import capture_master_weights


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    sources: tuple[RequestArtifactReference, RequestArtifactReference]
    tensors: tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingPlan:
    loss_identity: Literal["mean_squared_error", "softmax_cross_entropy"]
    numeric_mode: Literal["fp32", "bf16"]
    step_limit: int
    cyclic: bool
    initial_generation: str
    request_sha256: str


@dataclass(frozen=True, slots=True)
class TrainingCapture:
    masters: tuple[TensorRecord, ...]
    steps: list[dict[str, object]]


class ResidentTraining(PreparedTrainSessionBase[TrainingCapture, torch.Tensor]):
    """Take ownership of an already-private graph and admitted device-resident batches."""

    def __init__(
        self,
        graph: InferenceGraph,
        optimizer: OptimizerConfiguration,
        batches: tuple[TrainingBatch, ...],
        plan: TrainingPlan,
    ) -> None:
        self._graph: InferenceGraph | None = graph.train()
        self._optimizer: torch.optim.AdamW | None = native_adamw(graph, optimizer)
        self._device = graph.input_projection.device
        self._finite_losses: torch.Tensor | None = None
        self._batches = batches
        self._plan = plan
        self._generation = plan.initial_generation
        self._init_train_tracker(
            tuple(batch.sources for batch in batches),
            step_count=plan.step_limit,
            cyclic=plan.cyclic,
            read_loss=lambda value: float(value.item()),
        )

    def _require_active(self) -> tuple[InferenceGraph, torch.optim.AdamW]:
        if self._graph is None or self._optimizer is None or self._finished:
            raise RuntimeError("native training is closed or finalized")
        return self._graph, self._optimizer

    def _advance(self, ordinal: int) -> None:
        graph, optimizer = self._require_active()
        batch = self._batches[self._tracker.pair_ordinal(ordinal)]
        loss = train_batch(
            graph,
            optimizer,
            batch.tensors,
            loss_identity=self._plan.loss_identity,
            numeric_mode=self._plan.numeric_mode,
        )
        finite = torch.isfinite(loss)
        self._finite_losses = (
            finite if self._finite_losses is None else self._finite_losses & finite
        )
        incoming = self._generation
        self._generation = optimizer_apply_generation(
            b"kamerton.pytorch.comparison-step/v1",
            (incoming, self._plan.request_sha256, *(source.sha256 for source in batch.sources)),
            ((ordinal + 1).to_bytes(8, "big"),),
        )
        self._tracker.record_step(
            ordinal, loss, incoming_generation=incoming, outgoing_generation=self._generation
        )

    def run(self, count: int) -> None:
        try:
            super().run(count)
            if self._device.type == "cuda":
                torch.cuda.current_stream(self._device).synchronize()
            if self._finite_losses is None or not self._finite_losses.item():
                raise FloatingPointError("native training produced a non-finite loss")
            self._finite_losses = None
        except RuntimeError, FloatingPointError, MemoryError:
            self.close()
            raise

    def _capture_final(self, completed: int) -> TrainingCapture:
        graph, optimizer = self._require_active()
        return TrainingCapture(
            capture_master_weights(graph, optimizer, completed),
            self._tracker.finalize_steps(outgoing_generation=self._generation),
        )

    def close(self) -> None:
        self._graph = None
        self._optimizer = None
        self._finite_losses = None
        self._batches = ()
        self._tracker.clear()
