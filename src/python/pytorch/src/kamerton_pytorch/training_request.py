"""Authenticate the training workload and its finite set of host inputs before device work."""

from dataclasses import dataclass
from typing import Literal

import torch
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, RequestedExecution
from kamerton_canonical.tensorpack import TensorRecord
from kamerton_python_shared.data_type.artifact_budgets import (
    graph_record_layout,
    record_budget,
    require_parameter_extent,
)
from kamerton_python_shared.host_capacity import query_host_limit, require_host_capacity
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT, TENSORPACK_FORMAT
from kamerton_python_shared.runner.session_wire import MAXIMUM_FRAME_BYTES
from kamerton_python_shared.training.apply_records import decode_apply_freeze
from kamerton_python_shared.training.train_sequence import (
    admit_train_sequence_control,
    comparison_train_sequence_roles,
)

from .fresh_optimizer import require_fresh_adamw_pack
from .graph import resident_graph
from .request_admission import ReadSource, admit_configuration, read_pack
from .stored_inputs import master_weights, training_pair
from .training_lineage import initial_generation
from .training_session import ResidentTraining, TrainingBatch, TrainingPlan


@dataclass(frozen=True, slots=True)
class HostTrainingWorkload:
    configuration: ConfigurationRecord
    numeric_mode: Literal["bf16", "fp32"]
    parameters: tuple[TensorRecord, ...]
    batches: tuple[TrainingBatch, ...]
    step_limit: int
    cyclic: bool
    generation: str
    request_sha256: str


def _require_all_active(
    request: ParsedRequest, model: ModelConfiguration, read: ReadSource
) -> None:
    source = next(item for item in request.inputs if item.name == "freeze_selection")
    if (source.contract_id, source.media_type) != PROTOCOL_FORMAT:
        raise ValueError("freeze_selection must be protocol JSON")
    selected = decode_apply_freeze(
        model, read(source, MAXIMUM_FRAME_BYTES), source.sha256, ValueError, OSError
    )
    if selected.update_cohort_ordinals:
        raise ValueError("native PyTorch training does not support frozen cohorts")


def read_training_workload(
    request: ParsedRequest,
    selected: RequestedExecution,
    read: ReadSource,
    *,
    session_limit: int | None = None,
) -> HostTrainingWorkload:
    """Authenticate a fresh state, its starting weights, and all declared batches on the host."""
    config, mode = admit_configuration(request, selected, "train")
    optimizer, workload = config.optimizer_configuration, config.workload_configuration
    if optimizer is None or optimizer.optimizer_variant != "adamw32":
        variant = "unspecified" if optimizer is None else optimizer.optimizer_variant
        raise ValueError(f"native PyTorch training requires adamw32, not {variant}")
    if workload is None or workload.loss_identity is None:
        raise ValueError("native PyTorch training requires a configured loss")
    if any(
        source.name in {"parameter_state_report", "last_reset_event"} for source in request.inputs
    ):
        raise ValueError(
            "native PyTorch training starts fresh; continuation and reset history are unsupported"
        )
    roles = comparison_train_sequence_roles(request, session_work_limit=session_limit)
    (output,) = request.expected_outputs
    if (output.contract_id, output.media_type) != TENSORPACK_FORMAT:
        raise ValueError("next_parameters must be a TensorPack")
    count = admit_train_sequence_control(roles, lambda source: read(source, 128))
    model = config.model_configuration
    require_parameter_extent(model)
    _require_all_active(request, model, read)
    state_pack = next(item for item in request.inputs if item.name == "optimizer_state_tensorpack")
    require_fresh_adamw_pack(model, state_pack, read)
    weights = record_budget(
        (part.name.canonical_name, 4, part.shape.dimensions)
        for part in plan_parameter_shapes(model)
    )
    input_budget, target_budget = (
        record_budget(
            graph_record_layout(model, workload.batch_size, workload.loss_identity, 4, role)
        )
        for role in ("input", "target")
    )
    pair_bytes = input_budget.maximum_file_byte_count + target_budget.maximum_file_byte_count
    require_host_capacity(
        weights.maximum_file_byte_count + len(roles.pairs) * pair_bytes,
        "PyTorch training graph inputs",
        query_host_limit,
    )
    parameters = next(reference for reference in request.inputs if reference.name == "parameters")
    masters = read_pack(parameters, weights, read)
    generation = initial_generation(request, config, masters, read)
    batches = []
    for sources in roles.pairs:
        (inputs,) = read_pack(sources[0], input_budget, read)
        (target,) = read_pack(sources[1], target_budget, read)
        batches.append(TrainingBatch(sources, training_pair(model, workload, (inputs, target))))
    return HostTrainingWorkload(
        config,
        mode,
        masters,
        tuple(batches),
        count,
        roles.cyclic,
        generation,
        request.request_sha256,
    )


def prepare_fresh_training(
    host: HostTrainingWorkload,
    device: torch.device,
) -> ResidentTraining:
    """Build a fresh native session; the caller must admit fresh state before calling."""
    model = host.configuration.model_configuration
    optimizer = host.configuration.optimizer_configuration
    workload = host.configuration.workload_configuration
    if optimizer is None or workload is None or workload.loss_identity is None:
        raise ValueError("training requires an optimizer and a loss")
    graph = resident_graph(
        master_weights(model, host.parameters), model.block_count, model.rms_epsilon, device
    )
    batches = []
    for batch in host.batches:
        inputs, targets = batch.tensors
        batches.append(
            TrainingBatch(
                batch.sources, (inputs.to(device, copy=True), targets.to(device, copy=True))
            )
        )
    plan = TrainingPlan(
        loss_identity=workload.loss_identity,
        numeric_mode=host.numeric_mode,
        step_limit=host.step_limit,
        cyclic=host.cyclic,
        initial_generation=host.generation,
        request_sha256=host.request_sha256,
    )
    return ResidentTraining(graph, optimizer, tuple(batches), plan)
