"""Canonical host parameter/optimizer state initialization, decoding, and encoding for runner."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    decode_initialization_input,
    derive_optimizer_state_compatibility,
    optimizer_state_compatibility_sha256,
    plan_parameter_shapes,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    OrdinaryArtifactReference,
    encode_initialization_record,
    initialization_record,
)
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from kamerton_python_shared.initialization.values import (
    materialize_host_parameters,
    parameter_fingerprint,
)
from kamerton_python_shared.optimizer.program.input_signatures import (
    decode_frozen_cohort_ordinals,
)
from kamerton_python_shared.optimizer.state.inventory import eligible_blockwise_q8
from kamerton_python_shared.optimizer.state.persisted_values import cohort_product_count
from kamerton_python_shared.runner.record_projection import (
    ProducerFactsFields,
    declared_output_reference,
)
from kamerton_python_shared.training.train_sequence import (
    TRAIN_CONTROL_ROLE,
    TrainSequenceRoles,
    require_update_count_bound,
)
from numpy.typing import NDArray

from ..optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from .ordinary_admission import (
    AdmittedRequest,
    AuthenticatedSource,
    admit_training_plan,
    array_to_record,
    artifact_budget,
    decode_tensorpack_map,
    encode_records,
    parameter_budget,
    read_authenticated_artifacts,
    record_to_array,
    require_admitted_host_capacity,
    validate_artifact_declarations,
)
from .ordinary_provenance import (
    DecodedStateInputs,
    ParameterIdentity,
    authenticate_apply_state_and_gradients,
    authenticate_training_lineage,
    parameter_fingerprint_of,
)
from .ordinary_report import GraphSourceFormatError
from .ordinary_route import GraphAdmissionError

_MAXIMUM_COHORT_COUNT = 1 << 30


@dataclass(frozen=True, slots=True)
class PreparedTrainingInputs:
    """Validated host parameters, optimizer state, freeze activity, and step batches."""

    admitted: AdmittedRequest
    sources: dict[str, AuthenticatedSource]
    parameters_by_name: dict[str, NDArray[Any]]
    parameter_identity: ParameterIdentity
    state_arrays: dict[str, NDArray[Any]]
    cohort_activity: NDArray[Any]
    previous_update_count: int
    incoming_generation_id: str
    source_state_configuration_sha256: str
    ledger_bytes: bytes
    step_roles: tuple[tuple[str, str], ...]
    batches: tuple[tuple[NDArray[Any], NDArray[Any]], ...]
    step_count: int
    cyclic: bool
    gradients_by_name: dict[str, NDArray[Any]] | None = None


@dataclass(frozen=True, slots=True)
class StateOutputSpec:
    """Bundle of final state arrays and metadata encoded for lifecycle publication."""

    parameters: dict[str, NDArray[Any]]
    state_arrays: dict[str, NDArray[Any]]
    next_generation: str
    next_updates: int
    ledger_bytes: bytes


def next_generation_id(incoming: str, configuration_sha256: str, update_count: int) -> str:
    """Derive a deterministic parameter generation digest across optimizer updates."""
    digest = hashlib.sha256(b"kamerton.python_iree.parameter_generation.v1:")
    digest.update(incoming.encode("ascii"))
    digest.update(b":")
    digest.update(configuration_sha256.encode("ascii"))
    digest.update(b":")
    digest.update(str(update_count).encode("ascii"))
    return digest.hexdigest()


def initial_state_records(configuration: ConfigurationRecord) -> tuple[TensorRecord, ...]:
    """Construct canonical OPT-STATE-001 initial zero-moment and +1 cohort product records."""
    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        raise OptimizerStateError(
            OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED,
            "initial optimizer state requires an optimizer configuration",
        )
    model = configuration.model_configuration
    plan = plan_parameter_shapes(model)
    cohorts = cohort_product_count(model, _MAXIMUM_COHORT_COUNT)
    q8_enabled = optimizer.optimizer_variant == "hybrid_blockwise_adamw8bit"
    ones = np.ones((cohorts,), dtype=np.float32)
    records: list[TensorRecord] = [
        TensorRecord(
            name="optimizer_state.update_count",
            dtype=TensorDType.UINT64,
            shape=(),
            payload=struct.pack("<Q", 0),
        ),
        array_to_record("optimizer_state.first_beta_product", ones, TensorDType.FP32),
        array_to_record("optimizer_state.second_beta_product", ones, TensorDType.FP32),
    ]
    for descriptor in plan:
        name = descriptor.name.canonical_name
        dims = descriptor.shape.dimensions
        if eligible_blockwise_q8(q8_enabled, descriptor):
            blocks = (descriptor.shape.checked_element_count + 255) // 256
            records.extend(
                (
                    array_to_record(
                        f"{name}.first_moment.moment_code",
                        np.full(dims, 127, dtype=np.uint8),
                        TensorDType.UINT8,
                    ),
                    array_to_record(
                        f"{name}.first_moment.moment_scale",
                        np.zeros((blocks,), dtype=np.float32),
                        TensorDType.FP32,
                    ),
                    array_to_record(
                        f"{name}.second_moment.moment_code",
                        np.zeros(dims, dtype=np.uint8),
                        TensorDType.UINT8,
                    ),
                    array_to_record(
                        f"{name}.second_moment.moment_scale",
                        np.zeros((blocks,), dtype=np.float32),
                        TensorDType.FP32,
                    ),
                )
            )
        else:
            zeros = np.zeros(dims, dtype=np.float32)
            records.extend(
                (
                    array_to_record(f"{name}.first_moment", zeros, TensorDType.FP32),
                    array_to_record(f"{name}.second_moment", zeros, TensorDType.FP32),
                )
            )
    return tuple(records)


def encode_state_outputs(admitted: AdmittedRequest, spec: StateOutputSpec) -> dict[str, bytes]:
    """Encode final parameters, optimizer state TensorPack, descriptor, and ledger."""
    configuration = admitted.configuration
    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        raise OptimizerStateError(
            OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED,
            "encoding optimizer outputs requires an optimizer configuration",
        )
    plan = plan_parameter_shapes(configuration.model_configuration)
    param_bytes = encode_records(
        (
            array_to_record(
                item.name.canonical_name,
                spec.parameters[item.name.canonical_name],
                TensorDType.FP32,
            )
            for item in plan
        ),
        parameter_budget(configuration),
    )
    state_records: list[TensorRecord] = [
        TensorRecord(
            name="optimizer_state.update_count",
            dtype=TensorDType.UINT64,
            shape=(),
            payload=struct.pack("<Q", spec.next_updates),
        )
    ]
    for name, array in sorted(spec.state_arrays.items()):
        dtype = TensorDType.UINT8 if name.endswith(".moment_code") else TensorDType.FP32
        state_records.append(array_to_record(name, array, dtype))
    state_tpk_bytes = encode_records(
        state_records, artifact_budget(configuration, "optimizer_state_tensorpack")
    )
    compatibility = derive_optimizer_state_compatibility(configuration)
    descriptor = OptimizerStateArtifact(
        configuration_sha256=admitted.configuration_sha256,
        optimizer_state_compatibility=compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(compatibility),
        optimizer_variant=optimizer.optimizer_variant,
        parameter_generation_id=spec.next_generation,
        state_tensorpack=payload_identity(state_tpk_bytes),
        neuron_reset_generation_ledger=payload_identity(spec.ledger_bytes),
    )
    return {
        "next_parameters": param_bytes,
        "next_optimizer_state_tensorpack": state_tpk_bytes,
        "next_optimizer_state": encode_optimizer_state_artifact(descriptor),
        "next_neuron_reset_ledger": spec.ledger_bytes,
    }


def execute_init(
    admitted: AdmittedRequest, sources: dict[str, AuthenticatedSource]
) -> dict[str, bytes]:
    """Initialize canonical parameters and optional initial optimizer state and ledger."""
    request = admitted.request
    configuration = admitted.configuration
    if configuration.workload_configuration is not None:
        raise GraphAdmissionError("init requires null workload_configuration")
    if "initialization_input" not in sources:
        raise GraphAdmissionError("init requires initialization_input")
    init_source = sources["initialization_input"]
    initialization = decode_initialization_input(
        init_source.payload,
        expected_byte_count=len(init_source.payload),
        expected_sha256=init_source.reference.sha256,
    )
    plan = plan_parameter_shapes(configuration.model_configuration)
    host_params = materialize_host_parameters(
        configuration.model_configuration, plan, initialization.parameter_seed
    )
    generation_id = parameter_fingerprint(host_params)
    param_records = tuple(
        TensorRecord(
            name=item.descriptor.name.canonical_name,
            dtype=TensorDType.FP32,
            shape=item.descriptor.shape.dimensions,
            payload=item.payload_bytes,
        )
        for item in host_params
    )
    param_bytes = encode_records(param_records, parameter_budget(configuration))
    payloads: dict[str, bytes] = {"initial_parameters": param_bytes}
    state_ref: OrdinaryArtifactReference | None = None
    state_bytes: bytes | None = None
    if configuration.optimizer_configuration is not None:
        state_records = initial_state_records(configuration)
        state_bytes = encode_records(
            state_records, artifact_budget(configuration, "optimizer_state_tensorpack")
        )
        payloads["initial_optimizer_state_tensorpack"] = state_bytes
        state_ref = declared_output_reference(
            request, "initial_optimizer_state_tensorpack", state_bytes, OrdinaryArtifactReference
        )
    record = initialization_record(
        configuration=configuration,
        initialization_input=initialization,
        parameter_generation_id=generation_id,
        parameter_tensorpack=declared_output_reference(
            request, "initial_parameters", param_bytes, OrdinaryArtifactReference
        ),
        initial_state_tensorpack_or_null=state_ref,
    )
    record_bytes = encode_initialization_record(record)
    payloads["initialization_record"] = record_bytes
    if configuration.optimizer_configuration is not None and state_bytes is not None:
        ledger = create_neuron_reset_generation_ledger_root(
            hashlib.sha256(record_bytes).hexdigest()
        )
        ledger_bytes = encode_neuron_reset_generation_ledger(plan, ledger)
        compatibility = derive_optimizer_state_compatibility(configuration)
        descriptor = OptimizerStateArtifact(
            configuration_sha256=admitted.configuration_sha256,
            optimizer_state_compatibility=compatibility,
            optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(
                compatibility
            ),
            optimizer_variant=configuration.optimizer_configuration.optimizer_variant,
            parameter_generation_id=generation_id,
            state_tensorpack=payload_identity(state_bytes),
            neuron_reset_generation_ledger=payload_identity(ledger_bytes),
        )
        payloads["initial_optimizer_state"] = encode_optimizer_state_artifact(descriptor)
        payloads["initial_neuron_reset_ledger"] = ledger_bytes
    return payloads


def _decode_step_batches(
    configuration: ConfigurationRecord,
    verb: str,
    sources: dict[str, AuthenticatedSource],
    plan_roles: TrainSequenceRoles | None,
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[NDArray[Any], NDArray[Any]], ...]]:
    def _single(role: str, budget_role: str) -> NDArray[Any]:
        records = decode_tensorpack_map(
            sources[role].payload, artifact_budget(configuration, budget_role)
        )
        return record_to_array(next(iter(records.values())))

    if verb == "train":
        assert plan_roles is not None
        roles = tuple((in_ref.name, tgt_ref.name) for in_ref, tgt_ref in plan_roles.pairs)
        batches = tuple(
            (_single(in_role, "input"), _single(tgt_role, "target")) for in_role, tgt_role in roles
        )
        return roles, batches
    if verb == "train-step":
        return (("input", "target"),), ((_single("input", "input"), _single("target", "target")),)
    return (), ()


def _decode_state_and_freeze(
    configuration: ConfigurationRecord,
    sources: dict[str, AuthenticatedSource],
) -> tuple[
    OptimizerStateArtifact,
    int,
    tuple[TensorRecord, ...],
    dict[str, NDArray[Any]],
    NDArray[Any],
]:
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    state_src = sources["optimizer_state"]
    try:
        descriptor = decode_optimizer_state_artifact(
            state_src.payload,
            expected_byte_count=len(state_src.payload),
            expected_sha256=state_src.reference.sha256,
        )
    except Exception as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_ARTIFACT, f"invalid optimizer_state descriptor: {error}"
        ) from error
    if descriptor.optimizer_variant != optimizer.optimizer_variant:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_OPTIMIZER_STATE,
            "optimizer_state variant differs from configuration",
        )
    expected_compat = optimizer_state_compatibility_sha256(
        derive_optimizer_state_compatibility(configuration)
    )
    if descriptor.optimizer_state_compatibility_sha256 != expected_compat:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_OPTIMIZER_STATE,
            "optimizer_state compatibility digest differs from configuration",
        )
    state_payload = sources["optimizer_state_tensorpack"].payload
    if descriptor.state_tensorpack != payload_identity(state_payload):
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_OPTIMIZER_STATE,
            "optimizer_state_tensorpack bytes differ from optimizer_state descriptor",
        )
    ledger_payload = sources["neuron_reset_ledger"].payload
    if descriptor.neuron_reset_generation_ledger != payload_identity(ledger_payload):
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_OPTIMIZER_STATE,
            "neuron_reset_ledger bytes differ from optimizer_state descriptor",
        )
    state_records = decode_tensorpack_map(
        state_payload,
        artifact_budget(configuration, "optimizer_state_tensorpack"),
    )
    if "optimizer_state.update_count" not in state_records:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_OPTIMIZER_STATE,
            "optimizer_state_tensorpack lacks optimizer_state.update_count",
        )
    previous_updates = struct.unpack("<Q", state_records["optimizer_state.update_count"].payload)[0]
    state_arrays = {
        name: record_to_array(record)
        for name, record in state_records.items()
        if name != "optimizer_state.update_count"
    }
    freeze_src = sources["freeze_selection"]
    freeze = decode_freeze_selection_json(
        configuration.model_configuration,
        freeze_src.payload,
        expected_byte_count=len(freeze_src.payload),
        expected_sha256=freeze_src.reference.sha256,
    )
    frozen = decode_frozen_cohort_ordinals(
        freeze.update_cohort_ordinals, configuration.model_configuration
    )
    cohorts = cohort_product_count(configuration.model_configuration, _MAXIMUM_COHORT_COUNT)
    activity = np.array(
        [0 if ordinal in frozen else 1 for ordinal in range(cohorts)], dtype=np.uint8
    )
    return descriptor, previous_updates, tuple(state_records.values()), state_arrays, activity


def _require_fresh_state(
    configuration: ConfigurationRecord,
    records: tuple[TensorRecord, ...],
    *,
    verb: str,
) -> None:
    expected = {item.name: item for item in initial_state_records(configuration)}
    actual = {item.name: item for item in records}
    if actual != expected:
        raise GraphAdmissionError(
            f"{verb} initial optimizer_state_tensorpack differs from canonical initial values"
        )


def prepare_training_inputs(
    admitted: AdmittedRequest,
    directory: Path,
    facts: ProducerFactsFields,
    *,
    session_work_limit: int | None = None,
) -> PreparedTrainingInputs:
    """Authenticate control, parameters, optimizer state, lineage, freeze, and step batches."""
    request = admitted.request
    configuration = admitted.configuration
    if configuration.optimizer_configuration is None:
        raise OptimizerStateError(
            OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED,
            f"{request.verb} requires an explicit optimizer configuration",
        )
    validate_artifact_declarations(request)
    plan_roles, step_count = admit_training_plan(
        admitted, directory, session_work_limit=session_work_limit
    )
    require_admitted_host_capacity(configuration)
    sources = read_authenticated_artifacts(
        request, directory, exclude=frozenset({TRAIN_CONTROL_ROLE})
    )
    plan = plan_parameter_shapes(configuration.model_configuration)
    param_map = decode_tensorpack_map(
        sources["parameters"].payload, parameter_budget(configuration)
    )
    expected_params = tuple(item.name.canonical_name for item in plan)
    if set(param_map) != set(expected_params):
        raise GraphSourceFormatError("parameter tensorpack names differ from GRAPH-001 plan")
    parameters_by_name = {name: record_to_array(param_map[name]) for name in expected_params}
    fingerprint = parameter_fingerprint_of(configuration, parameters_by_name)
    descriptor, previous_updates, state_records, state_arrays, activity = _decode_state_and_freeze(
        configuration, sources
    )
    decoded = DecodedStateInputs(
        descriptor,
        state_records,
        ParameterIdentity(descriptor.parameter_generation_id, fingerprint),
        _require_fresh_state,
    )
    if request.verb == "apply-optimizer":
        param_identity, gradients_by_name = authenticate_apply_state_and_gradients(
            admitted, sources, decoded, facts
        )
    else:
        param_identity = authenticate_training_lineage(admitted, sources, decoded)
        gradients_by_name = None
    step_roles, batches = _decode_step_batches(configuration, request.verb, sources, plan_roles)
    try:
        require_update_count_bound(previous_updates, step_count)
    except ValueError as error:
        raise GraphAdmissionError(str(error)) from error
    return PreparedTrainingInputs(
        admitted=admitted,
        sources=sources,
        parameters_by_name=parameters_by_name,
        parameter_identity=param_identity,
        state_arrays=state_arrays,
        cohort_activity=activity,
        previous_update_count=previous_updates,
        incoming_generation_id=param_identity.parameter_generation_id,
        source_state_configuration_sha256=descriptor.configuration_sha256,
        ledger_bytes=sources["neuron_reset_ledger"].payload,
        step_roles=step_roles,
        batches=batches,
        step_count=step_count,
        cyclic=plan_roles is not None and plan_roles.cyclic,
        gradients_by_name=gradients_by_name,
    )
