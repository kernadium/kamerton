"""Native initialization and acyclic ordinary-init artifact construction."""

from kamerton_canonical.configuration import AuthenticatedInitializationInput
from kamerton_canonical.runner.protocol.record_identity import output_reference
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.initialization.lineage import ordinary_initialization_lineage
from kamerton_python_shared.runner.record_projection import finish_initial_training_lineage

from kamerton_triton import engine, optimizer
from kamerton_triton._internal import forward_runtime
from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)

from ._init_admission import InitializationAdmission
from ._materialization_admission import require_materialization_capacity
from ._state_configuration import target_configuration

__all__ = ["output_reference"]


def _lineage(
    request: ParsedRequest,
    admission: InitializationAdmission,
    seed: AuthenticatedInitializationInput,
    generation: str,
    payloads: dict[str, bytes],
) -> bytes:
    return ordinary_initialization_lineage(
        (request, target_configuration(admission.configuration), seed),
        generation,
        payloads,
        output_reference,
    )


def execute_native_initialization(
    request: ParsedRequest,
    admission: InitializationAdmission,
    seed: AuthenticatedInitializationInput,
) -> dict[str, bytes]:
    """Initialize through python_triton-owned math and serialize before publishing any output.

    Training captures the state TensorPack first, constructs its lineage, then binds the empty
    ledger and descriptor. The final dump reauthenticates the same private resident state; its
    TensorPack must be byte-identical, preventing a mixed-state publication.
    """

    configuration = admission.configuration
    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    require_materialization_capacity(configuration, device, initialization=True)
    parameters = engine.initialize(configuration, device, initialization_input=seed)
    parameter_payload, artifact = engine.capture_state(configuration, parameters)
    checked = engine.authenticate_graph_parameters(
        configuration, parameter_payload, artifact.sha256
    )
    generation = parameters.parameter_generation_id
    if (
        artifact != checked
        or generation != artifact.parameter_generation_id
        or generation != artifact.parameter_fingerprint
    ):
        raise RuntimeError("initial parameters do not bind their exact initial generation")
    payloads = {"initial_parameters": parameter_payload}
    if configuration.optimizer_configuration is None:
        payloads["initialization_record"] = _lineage(request, admission, seed, generation, payloads)
        return payloads
    source = ParameterRegistrySource(parameters)
    operations = TorchOptimizerDeviceOperations()
    state = optimizer.create_state(configuration, source, operations)
    state_payload = optimizer.capture_state_tensorpack(configuration, source, state, operations)
    return finish_initial_training_lineage(
        payloads,
        state_payload,
        lambda: _lineage(request, admission, seed, generation, payloads),
        lambda ledger: optimizer.dump_state(
            configuration,
            source,
            optimizer.OptimizerStateAndLedger(
                optimizer_state=state, neuron_reset_generation_ledger=ledger
            ),
            operations,
        ),
        "initial optimizer state changed while its lineage was constructed",
    )
