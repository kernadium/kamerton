"""Bind the Python family's initialized masters on the selected native PyTorch device."""

from functools import partial
from pathlib import Path

import torch
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    derive_optimizer_state_compatibility,
)
from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, RequestedExecution
from kamerton_canonical.tensorpack import TensorRecord
from kamerton_python_shared.training.ordinary_init import (
    InitializationPorts,
    prepare_initialization,
)

from .artifacts import read_source, request_relative
from .graph import resident_graph
from .publication import make_report, publish_payloads
from .request_admission import admit_configuration
from .stored_inputs import master_weights
from .training import native_adamw
from .training_state import snapshot_master


def _bind_masters(
    config: ConfigurationRecord, device: torch.device, masters: tuple[TensorRecord, ...]
) -> tuple[TensorRecord, ...]:
    model = config.model_configuration
    graph = resident_graph(
        master_weights(model, masters), model.block_count, model.rms_epsilon, device
    )
    if any(parameter.device != device for parameter in graph.parameters()):
        raise RuntimeError("initialized weights are not on the requested device")
    optimizer = config.optimizer_configuration
    if optimizer is not None and native_adamw(graph, optimizer).state:
        raise RuntimeError("a newly created native AdamW already has optimizer state")
    return tuple(snapshot_master(name, master) for name, master in graph.named_masters())


def initialize(
    request: ParsedRequest,
    selected: RequestedExecution,
    device: torch.device,
    directory: Path,
    transaction: OrdinaryArtifactTransaction,
) -> EngineReport:
    config, _ = admit_configuration(request, selected, "init")
    payloads = prepare_initialization(
        request,
        config,
        InitializationPorts(
            read=partial(read_source, directory),
            destination=lambda path: transaction.destination(
                str(request_relative(path)), directory
            ),
            bind=partial(_bind_masters, config, device),
            derive_compatibility=derive_optimizer_state_compatibility,
        ),
    )
    return publish_payloads(
        request, directory, transaction, payloads, partial(make_report, request, selected)
    )
