"""Join an ordinary forward request to its selected runtime, source packs and resident graph."""

import torch
from kamerton_canonical.configuration import (
    plan_parameter_shapes,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
)
from kamerton_python_shared.data_type.artifact_budgets import (
    record_budget,
    require_parameter_extent,
)
from kamerton_python_shared.graph.forward_sequence import (
    FORWARD_CONTROL_ROLE,
    PreparedForwardRanges,
    forward_sequence_sources,
    parse_forward_count,
)
from kamerton_python_shared.host_capacity import query_host_limit, require_host_capacity
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT

from .inference import ForwardExecution
from .request_admission import ReadSource, admit_configuration, read_pack
from .stored_inputs import prepare_stored_forward


def _batch(
    source: RequestArtifactReference, budget: TensorPackResourceBudget, read: ReadSource
) -> TensorRecord:
    (record,) = read_pack(source, budget, read)
    if record.dtype is not TensorDType.FP32:
        raise ValueError("ordinary forward inputs require FP32 storage")
    return record


def _forward_sources(
    request: ParsedRequest, read: ReadSource, session_limit: int | None
) -> tuple[RequestArtifactReference, tuple[RequestArtifactReference, ...], int]:
    """Resolve the declared parameter pack, input cycle and authenticated work limit."""
    references = {item.name: item for item in request.inputs}
    if len(references) != len(request.inputs):
        raise ValueError("input roles must be unique")
    if len(request.expected_outputs) != 1 or request.expected_outputs[0].name != "output":
        raise ValueError("forward requires one output declaration")
    output = request.expected_outputs[0]
    if (output.contract_id, output.media_type) != TENSORPACK_FORMAT:
        raise ValueError("output must be a TensorPack")
    if FORWARD_CONTROL_ROLE in references:
        inputs = forward_sequence_sources(request)
        if len(references) != len(inputs) + 2:
            raise ValueError("the PyTorch anchor does not consume reset or optimizer lineage")
        # Even the largest valid count in this canonical two-field control fits in 128 bytes.
        count = parse_forward_count(
            read(references[FORWARD_CONTROL_ROLE], 128),
            len(inputs),
            session=session_limit is not None,
        )
        if session_limit is not None and session_limit != count:
            raise ValueError("session and authenticated forward limits differ")
    elif session_limit is None and set(references) == {"parameters", "input"}:
        inputs, count = (references["input"],), 1
    else:
        raise ValueError("a forward session requires authenticated sequence control")
    return references["parameters"], inputs, count


def prepare_request(
    request: ParsedRequest,
    selected: RequestedExecution,
    device: torch.device,
    read: ReadSource,
    *,
    session_limit: int | None = None,
) -> PreparedForwardRanges[torch.Tensor, torch.Tensor]:
    config, mode = admit_configuration(request, selected, "forward")
    if config.optimizer_configuration is not None:
        raise ValueError(
            f"forward cannot execute optimizer {config.optimizer_configuration.optimizer_variant}"
        )
    workload = config.workload_configuration
    if workload is None or workload.loss_identity is not None:
        raise ValueError("forward sequences require a workload without a loss")
    parameters, inputs, count = _forward_sources(request, read, session_limit)
    model = config.model_configuration
    require_parameter_extent(model)
    weights = record_budget(
        (part.name.canonical_name, 4, part.shape.dimensions)
        for part in plan_parameter_shapes(model)
    )
    batch = record_budget((("input", 4, (workload.batch_size, model.input_width)),))
    require_host_capacity(
        weights.maximum_file_byte_count + len(inputs) * batch.maximum_file_byte_count,
        "PyTorch forward inputs",
        query_host_limit,
    )
    return prepare_stored_forward(
        model,
        read_pack(parameters, weights, read),
        tuple(_batch(source, batch, read) for source in inputs),
        batch_size=workload.batch_size,
        execution=ForwardExecution(
            numeric_mode=mode, device=device, forward_limit=count, session=session_limit is not None
        ),
    )
