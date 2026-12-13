"""Ordinary init: authenticate the seed, bind the engine's masters, then build their lineage."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    InitializationInputError,
    OptimizerStateCompatibility,
    decode_initialization_input,
    optimizer_state_compatibility_sha256,
    plan_parameter_shapes,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensor_records
from kamerton_python_shared.data_type.artifact_budgets import (
    record_budget,
    require_parameter_extent,
)
from kamerton_python_shared.host_capacity import query_host_limit, require_host_capacity
from kamerton_python_shared.initialization.lineage import ordinary_initialization_lineage
from kamerton_python_shared.initialization.values import (
    materialize_host_parameters,
    parameter_fingerprint,
)
from kamerton_python_shared.optimizer.state.initial_storage import initial_adamw_pack
from kamerton_python_shared.runner.artifact_formats import (
    INIT_GRAPH_OUTPUT_FORMATS,
    INIT_TRAINING_OUTPUT_FORMATS,
    INITIALIZATION_INPUT_BYTE_COUNT,
    PROTOCOL_FORMAT,
)
from kamerton_python_shared.runner.record_projection import declared_output_reference

type BindMasters = Callable[[tuple[TensorRecord, ...]], tuple[TensorRecord, ...]]
type DeriveCompatibility = Callable[[ConfigurationRecord], OptimizerStateCompatibility]
type ReadSource = Callable[[RequestArtifactReference, int], bytes]


@dataclass(frozen=True, slots=True)
class InitializationPorts:
    """Engine-owned I/O, destination, device binding, and compatibility callbacks."""

    read: ReadSource
    destination: Callable[[str], Path]
    bind: BindMasters
    derive_compatibility: DeriveCompatibility


def _output_reference(
    request: ParsedRequest, name: str, payload: bytes
) -> RequestArtifactReference:
    return declared_output_reference(request, name, payload, RequestArtifactReference)


def _admit_seed(
    request: ParsedRequest,
    config: ConfigurationRecord,
    read: ReadSource,
    destination: Callable[[str], Path],
) -> AuthenticatedInitializationInput:
    if request.verb != "init" or config.workload_configuration is not None:
        raise ValueError("init requires a null workload configuration")
    if len(request.inputs) != 1 or request.inputs[0].name != "initialization_input":
        raise ValueError("init requires exactly one initialization input")
    source = request.inputs[0]
    if (source.contract_id, source.media_type) != PROTOCOL_FORMAT:
        raise ValueError("initialization input has the wrong format")
    optimizer = config.optimizer_configuration
    if optimizer is not None and optimizer.optimizer_variant != "adamw32":
        raise ValueError(f"unsupported initial optimizer storage: {optimizer.optimizer_variant}")
    formats = INIT_GRAPH_OUTPUT_FORMATS if optimizer is None else INIT_TRAINING_OUTPUT_FORMATS
    declarations = {
        item.name: (item.contract_id, item.media_type) for item in request.expected_outputs
    }
    if len(request.expected_outputs) != len(formats) or declarations != formats:
        raise ValueError("init requires the complete graph or optimizer output set")
    if len({destination(item.path) for item in request.expected_outputs}) != len(formats):
        raise ValueError("init outputs require distinct destinations")
    payload = read(source, INITIALIZATION_INPUT_BYTE_COUNT)
    try:
        return decode_initialization_input(
            payload, expected_byte_count=int(source.byte_count), expected_sha256=source.sha256
        )
    except InitializationInputError as error:
        raise OSError(str(error)) from error


def _seeded_masters(config: ConfigurationRecord, seed: int, bind: BindMasters) -> tuple[bytes, str]:
    model = config.model_configuration
    require_parameter_extent(model)
    plan = plan_parameter_shapes(model)
    budget = record_budget((part.name.canonical_name, 4, part.shape.dimensions) for part in plan)
    # The seed values, staging tensors, bound masters and their snapshot can coexist.
    require_host_capacity(
        4 * budget.maximum_file_byte_count, "initial parameters", query_host_limit
    )
    generated = materialize_host_parameters(model, plan, seed)
    records = tuple(
        TensorRecord(
            name=item.descriptor.name.canonical_name,
            dtype=TensorDType.FP32,
            shape=item.descriptor.shape.dimensions,
            payload=item.payload_bytes,
        )
        for item in generated
    )
    captured = bind(records)
    expected = {record.name: record for record in records}
    if len(captured) != len(expected) or {record.name: record for record in captured} != expected:
        raise RuntimeError("initialized native master weights differ from their seed")
    return encode_tensor_records(captured, budget), parameter_fingerprint(generated)


def _bind_initial_state(
    config: ConfigurationRecord,
    request: ParsedRequest,
    generation: str,
    payloads: dict[str, bytes],
    derive_compatibility: DeriveCompatibility,
) -> None:
    lineage = hashlib.sha256(payloads["initialization_record"]).hexdigest()
    ledger = encode_neuron_reset_generation_ledger(
        plan_parameter_shapes(config.model_configuration),
        create_neuron_reset_generation_ledger_root(lineage),
    )
    compatibility = derive_compatibility(config)
    descriptor = OptimizerStateArtifact(
        configuration_sha256=hashlib.sha256(request.configuration_json).hexdigest(),
        optimizer_state_compatibility=compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(compatibility),
        optimizer_variant="adamw32",
        parameter_generation_id=generation,
        state_tensorpack=payload_identity(payloads["initial_optimizer_state_tensorpack"]),
        neuron_reset_generation_ledger=payload_identity(ledger),
    )
    payloads["initial_neuron_reset_ledger"] = ledger
    payloads["initial_optimizer_state"] = encode_optimizer_state_artifact(descriptor)


def prepare_initialization(
    request: ParsedRequest,
    config: ConfigurationRecord,
    ports: InitializationPorts,
) -> dict[str, bytes]:
    """Prepare two graph outputs or five fresh training outputs; the caller publishes atomically."""
    seed = _admit_seed(request, config, ports.read, ports.destination)
    parameters, generation = _seeded_masters(config, seed.parameter_seed, ports.bind)
    payloads = {"initial_parameters": parameters}
    if config.optimizer_configuration is not None:
        payloads["initial_optimizer_state_tensorpack"] = initial_adamw_pack(
            config.model_configuration
        )
    payloads["initialization_record"] = ordinary_initialization_lineage(
        (request, config, seed), generation, payloads, _output_reference
    )
    if config.optimizer_configuration is not None:
        _bind_initial_state(config, request, generation, payloads, ports.derive_compatibility)
    return payloads
