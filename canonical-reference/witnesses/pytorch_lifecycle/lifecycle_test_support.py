"""Small existing-contract fixtures with literal input bytes, not canonical execution."""

from dataclasses import replace

import numpy as np

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
)
from kamerton_canonical.optimizer.ports import optimizer_reset_prng_semantics_id
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import (
    FloatArray,
    input_array,
    records_digest,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_reset import ResetMaterial, ResetSlice
from witnesses.pytorch_lifecycle.pytorch_lifecycle_state import LifecycleContext
from witnesses.pytorch_witnesses.pytorch_graph import witness_parameter_specs


def context(*, hybrid: bool = False, width: int = 2, intermediate: int = 3) -> LifecycleContext:
    model = ModelConfiguration(
        input_width=width,
        model_width=width,
        intermediate_width=intermediate,
        block_count=1,
        output_width=width,
        rms_epsilon=1e-5,
        output_bias=True,
    )
    optimizer = OptimizerConfiguration(
        optimizer_variant="hybrid_blockwise_adamw8bit" if hybrid else "adamw32",
        learning_rate=0.125,
        beta_one=0.5,
        beta_two=0.25,
        optimizer_epsilon=0.125,
        weight_decay=0.25,
        variant_payload=OptimizerVariantPayload(),
    )
    return LifecycleContext(model, optimizer)


def registry(configuration: LifecycleContext, value: float) -> dict[str, FloatArray]:
    return {
        spec.name: np.full(spec.shape, value, dtype=np.float32)
        for spec in witness_parameter_specs(configuration.model)
    }


def reset_material(configuration: LifecycleContext, indices: tuple[int, ...]) -> ResetMaterial:
    # PRNG/init are separate exact authorities; these literal slices are not generated answers.
    slices = []
    for index in indices:
        records = tuple(
            input_array(
                f"blocks.00000000.{role}.weight",
                np.full((configuration.model.model_width,), value + index, dtype=np.float32),
            )
            for role, value in (
                ("up_projection", 3.0),
                ("gate_projection", 5.0),
                ("down_projection", 7.0),
            )
        )
        slices.append(ResetSlice(0, index, 1, *records))
    material = ResetMaterial(
        tuple(slices),
        configuration.identity,
        records_digest(
            input_array(name, values) for name, values in registry(configuration, 2.0).items()
        ),
        "0x000000000000002a",
        optimizer_reset_prng_semantics_id(),
        "4" * 64,
        "0" * 64,
        "literal_test_input_not_prng_evidence",
    )
    return replace(material, expected_material_identity=material.identity)
