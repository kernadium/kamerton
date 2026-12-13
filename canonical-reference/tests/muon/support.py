"""Small Muon fixtures composed through existing canonical runner/registry ports."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import GradientRegistry
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateBindings,
    dump_state,
)
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_records
from kamerton_canonical.optimizer.state_persistence.state_resource_budget import (
    optimizer_state_resource_budget,
)
from kamerton_canonical.optimizer.update.core import (
    OptimizerState,
    OptimizerStepRequest,
    OptimizerStepResult,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import apply_step
from kamerton_canonical.tensorpack import TensorRecord, decode_tensorpack
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    candidate,
    graph,
    parameters,
)


@dataclass(frozen=True)
class MuonQ8StateRecordFixture:
    model: ModelConfiguration
    candidate: OptimizerStateAndLedger
    before_state_bytes: tuple[tuple[str, bytes], ...]
    bindings: OptimizerStateBindings
    payloads: OptimizerStateArtifactPayloads
    decoded_records: tuple[TensorRecord, ...]


def muon_configuration(variant: OptimizerVariant) -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=variant,
        learning_rate=0.03125,
        momentum=0.5,
        beta_one=0.5,
        beta_two=0.25,
        optimizer_epsilon=0.0009765625,
        weight_decay=0.125,
        variant_payload=OptimizerVariantPayload(),
    )


def muon_request(
    parameters: Mapping[str, FloatTensor],
    state: OptimizerState,
    *,
    freeze: FreezeSelection = ALL_COHORTS_ACTIVE,
    gradients: Mapping[str, FloatTensor] | None = None,
) -> OptimizerStepRequest:
    values = (
        gradients
        if gradients is not None
        else {
            name: np.full(tensor.shape, 0.125, dtype=np.float32)
            for name, tensor in parameters.items()
        }
    )
    return OptimizerStepRequest(
        parameter_registry=parameters,
        gradient_registry=GradientRegistry(
            entries=values, source_parameter_generation_id=state.parameter_generation_id
        ),
        optimizer_state=state,
        freeze_selection=freeze,
        phase_context=OptimizerOnlyContext(),
    )


def apply_muon(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    parameters: Mapping[str, FloatTensor],
    state: OptimizerState,
    *,
    freeze: FreezeSelection = ALL_COHORTS_ACTIVE,
) -> OptimizerStepResult:
    return apply_step(
        graph_configuration=model,
        optimizer_configuration=optimizer,
        request=muon_request(parameters, state, freeze=freeze),
    )


def state_bytes(model: ModelConfiguration, state: OptimizerState) -> tuple[tuple[str, bytes], ...]:
    records = optimizer_state_records(plan_parameter_shapes(model), state)
    return tuple((record.name, record.payload) for record in records)


def q8_state_record_fixture() -> MuonQ8StateRecordFixture:
    """Return a valid native Muon q8 candidate and its independently decoded records."""
    model = graph("adamw32")
    optimizer = muon_configuration("muon_hybrid_blockwise8bit")
    values = parameters(model)
    original = candidate(model, optimizer, values)
    before = state_bytes(model, original.optimizer_state)
    live_bindings = bindings(model, optimizer, values)
    payloads = dump_state(bindings=live_bindings, candidate=original)
    decoded_records = decode_tensorpack(
        payloads.state_tensorpack_bytes,
        expected_sha256=hashlib.sha256(payloads.state_tensorpack_bytes).hexdigest(),
        resource_budget=optimizer_state_resource_budget(
            plan_parameter_shapes(model), optimizer.optimizer_variant
        ),
    )
    return MuonQ8StateRecordFixture(
        model=model,
        candidate=original,
        before_state_bytes=before,
        bindings=live_bindings,
        payloads=payloads,
        decoded_records=decoded_records,
    )
