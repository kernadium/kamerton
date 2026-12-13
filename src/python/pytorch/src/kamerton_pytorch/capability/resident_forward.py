"""Observe two distinct inputs twice using the ordinary resident inference path."""

from typing import Literal

import torch
from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes

from ..inference import ForwardExecution, prepare_forward


def require_resident_cycle(device: torch.device, mode: Literal["bf16", "fp32"]) -> None:
    model = ModelConfiguration(
        input_width=1,
        model_width=1,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        output_bias=False,
        rms_epsilon=0.5,
    )
    masters = {
        part.name.canonical_name: torch.ones(part.shape.dimensions, dtype=torch.float32)
        for part in plan_parameter_shapes(model)
    }
    inputs = tuple(torch.tensor([[value]], dtype=torch.float32) for value in (0.5, -1.0))
    two_cycles = 2 * len(inputs)
    execution = ForwardExecution(
        numeric_mode=mode, device=device, forward_limit=two_cycles, session=True
    )
    with prepare_forward(
        masters,
        inputs,
        block_count=model.block_count,
        rms_epsilon=model.rms_epsilon,
        execution=execution,
    ) as operation:
        operation.run(len(inputs))
        operation.run(len(inputs))
        result = operation.finish()
        expected_dtype = torch.bfloat16 if mode == "bf16" else torch.float32
        if (
            operation.completed_work != two_cycles
            or result.device != device
            or result.dtype != expected_dtype
            or result.shape != (1, 1)
            or not torch.isfinite(result).all().item()
        ):
            raise RuntimeError("the resident cycle did not return its completed native projection")
