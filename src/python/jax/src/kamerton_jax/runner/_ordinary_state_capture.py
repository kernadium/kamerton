"""Private JAX parameter-state capture with separate transaction and content identity."""

from kamerton_canonical.tensorpack import PrivateArtifactCapture

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.engine import EngineStateArtifact, ParameterRegistry, dump_state
from kamerton_jax.tensorpack import TensorPackResourceBudget


def capture_parameter_state(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    budget: TensorPackResourceBudget,
) -> tuple[bytes, EngineStateArtifact]:
    """Run the owned state operation into a private byte stage, never publish a file here."""
    capture = PrivateArtifactCapture()
    artifact = dump_state(configuration, parameters, capture, resource_budget=budget)
    return capture.payload, artifact
