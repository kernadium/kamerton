"""Generate small exact optimizer-step vectors, separate from common conformance answers."""

import argparse
import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ...configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    plan_parameter_shapes,
)
from ...configuration.codec import canonical_bytes
from ...configuration.optimizer import OptimizerVariant
from ...configuration.source_closure import canonical_source_closure
from ...data_type import FloatTensor
from ...engine import GradientRegistry
from ...optimizer.cohorts import FreezeSelection
from ...optimizer.ports import optimizer_parameter_specifications
from ...optimizer.state_persistence.state_records import optimizer_state_records
from ...optimizer.update import core as optimizer_core
from ...optimizer.update.core import OptimizerStepRequest
from ...optimizer.update.transaction_generation import OptimizerOnlyContext
from ..optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)

_FROZEN_STEP = 2


def _array(shape: tuple[int, ...], period: int, denominator: int) -> FloatTensor:
    offsets = np.arange(np.prod(shape), dtype=np.int64) % period - period // 2
    return (offsets.astype(np.float32) / np.float32(denominator)).reshape(shape)


def _case(variant: OptimizerVariant, width: int, intermediate: int) -> dict[str, object]:
    model = ModelConfiguration(
        input_width=2,
        model_width=width,
        intermediate_width=intermediate,
        block_count=1,
        output_width=2,
        output_bias=True,
        rms_epsilon=1e-6,
    )
    optimizer = OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=0.03125,
        momentum=0.5,
        beta_one=0.5,
        beta_two=0.25,
        optimizer_epsilon=0.0009765625,
        weight_decay=0.125,
        variant_payload=OptimizerVariantPayload(),
    )
    plan = plan_parameter_shapes(model)
    specs = optimizer_parameter_specifications(plan)
    parameters: Mapping[str, FloatTensor] = {spec.name: _array(spec.shape, 7, 16) for spec in specs}
    initial = {name: tensor.astype("<f4").tobytes().hex() for name, tensor in parameters.items()}
    gradients = {spec.name: _array(spec.shape, 5, 32) for spec in specs}
    registry_port = canonical_optimizer_parameter_registry_port()
    state = optimizer_core.create_state(
        parameter_plan=plan,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
        parameter_registry_port=registry_port,
    )
    steps = []
    for ordinal in range(3):
        # Two active steps then one complete neuron frozen across its three matrix slices.
        frozen = (str(2 * width),) if ordinal == _FROZEN_STEP else ()
        result = optimizer_core.apply_step(
            parameter_plan=plan,
            optimizer_configuration=optimizer,
            request=OptimizerStepRequest(
                parameter_registry=parameters,
                gradient_registry=GradientRegistry(
                    entries=gradients, source_parameter_generation_id=state.parameter_generation_id
                ),
                optimizer_state=state,
                freeze_selection=FreezeSelection(update_cohort_ordinals=frozen),
                phase_context=OptimizerOnlyContext(),
            ),
            parameter_registry_port=registry_port,
        )
        parameters, state = result.parameter_registry, result.optimizer_state
        steps.append(
            {
                "frozen_cohorts": list(frozen),
                "parameters": {
                    name: tensor.astype("<f4").tobytes().hex()
                    for name, tensor in parameters.items()
                },
                "state_records": {
                    record.name: record.payload.hex()
                    for record in optimizer_state_records(plan, state)
                },
            }
        )
    return {
        "variant": variant,
        "model_width": width,
        "intermediate_width": intermediate,
        "initial_parameters": initial,
        "gradients": {
            name: tensor.astype("<f4").tobytes().hex() for name, tensor in gradients.items()
        },
        "steps": steps,
    }


def generate_vectors() -> bytes:
    """Run the real canonical transaction, never a copied optimizer formula."""
    root = Path(__file__).resolve().parents[2]
    repository = root.parents[2]
    sources = [
        *canonical_source_closure(
            root, ("kamerton_canonical.runner.muon_reference_assets.vectors",)
        ),
        *repository.glob("spec/optimizer-codebooks/*"),
    ]
    identity = hashlib.sha256(
        canonical_bytes(
            {
                str(path.relative_to(repository)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(sources)
            }
        )
    ).hexdigest()
    variants: tuple[OptimizerVariant, ...] = ("muon_hybrid32", "muon_hybrid_blockwise8bit")
    return (
        canonical_bytes(
            {
                "schema": "kamerton.muon-step-kat/v1",
                "source_closure_sha256": identity,
                "scope": "direct_optimizer_steps_not_engine_qualification",
                "cases": [
                    _case(variant, width, intermediate)
                    for variant in variants
                    for width, intermediate in ((2, 3), (3, 2), (257, 3))
                ],
            }
        )
        + b"\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    payload = generate_vectors()
    if arguments.check:
        if arguments.output.read_bytes() != payload:
            raise SystemExit("Muon step vectors differ from the current reference")
    else:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        with arguments.output.open("xb") as destination:
            destination.write(payload)
    print("Muon step vectors: 6 cases, 18 complete optimizer steps")


if __name__ == "__main__":
    main()
