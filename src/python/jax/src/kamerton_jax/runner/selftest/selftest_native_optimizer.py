"""Private selftest optimizer capture through ordinary JAX load/apply/dump owners only."""

from dataclasses import dataclass
from io import BytesIO

from kamerton_jax import engine, optimizer
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.engine.parameters.gradient_persistence import restore_gradient_records
from kamerton_jax.optimizer.state import state_tensor_views

from .._ordinary_admission import ORDINARY_BUDGET
from .._ordinary_state_capture import capture_parameter_state
from ..training.optimizer_state import compose_optimizer_state_dump, compose_optimizer_state_load
from ..training.optimizer_step import compose_optimizer_step
from .selftest_optimizer_inputs import PreparedOptimizerSelftest


@dataclass(frozen=True, slots=True)
class CapturedOptimizerSelftest:
    parameters: bytes
    parameter_identity: engine.EngineStateArtifact
    state: optimizer.OptimizerStateDump


def capture_optimizer_selftest(prepared: PreparedOptimizerSelftest) -> CapturedOptimizerSelftest:
    """No reference outputs are inputs, no CPU fallback, no public publication."""
    configuration = prepared.configuration
    anchor = ordinary_runtime.create_device_anchor()
    parameters = engine.load_state(
        configuration,
        BytesIO(prepared.parameters),
        prepared.parameter_identity,
        anchor,
        resource_budget=ORDINARY_BUDGET,
    ).parameters
    loaded = compose_optimizer_state_load(
        configuration, parameters, prepared.state, prepared.descriptor_identity
    )
    gradients = restore_gradient_records(
        configuration,
        parameters,
        prepared.gradients,
        batch_identity=prepared.batch_identity,
        borrowed_views=state_tensor_views(loaded.optimizer_state),
    )
    next_parameters, next_state = compose_optimizer_step(
        configuration,
        parameters,
        gradients,
        loaded.optimizer_state,
        freeze_selection=prepared.freeze_selection,
    )
    state = compose_optimizer_state_dump(
        configuration,
        next_parameters,
        optimizer.OptimizerStateAndLedger(
            optimizer_state=next_state,
            neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
        ),
    )
    payload, artifact = capture_parameter_state(configuration, next_parameters, ORDINARY_BUDGET)
    return CapturedOptimizerSelftest(payload, artifact, state)
