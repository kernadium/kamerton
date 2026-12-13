"""Authenticated structural train-step fixtures, never a numerical/reference implementation."""

import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import rfc8785
from kamerton_canonical.configuration import optimizer_state_compatibility_sha256
from kamerton_canonical.configuration import plan_parameter_shapes as canonical_plan
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    encode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    OrdinaryArtifactReference,
    encode_initialization_record,
    initialization_record,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    LossIdentity,
    NumericDataType,
    OptimizerVariant,
    parse_configuration,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine import authenticate_graph_parameters
from kamerton_triton.optimizer.inventory import build_state_inventory
from kamerton_triton.optimizer.state_identity import state_identity
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._state_inputs import target_configuration
from kamerton_triton.runner.training._train_admission import (
    TRAIN_INPUT_FORMATS,
    TRAIN_OUTPUT_FORMATS,
)
from kamerton_triton.tensorpack import TensorRecord, encode
from tests.optimizer.state.optimizer_state_test_support import optimizer_configuration
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_input,
)
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document


def configuration_for(document: dict[str, object]) -> AdmittedConfiguration:
    payload = rfc8785.dumps(cast(Any, document["configuration"]))
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def put_payload(directory: Path, name: str, payload: bytes) -> dict[str, str]:
    contract, media = TRAIN_INPUT_FORMATS[name]
    path = name + (".tpk" if "tensorpack" in contract else ".json")
    (directory / path).write_bytes(payload)
    return {
        "name": name,
        "contract_id": contract,
        "media_type": media,
        "path": path,
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _initial_state_records(configuration: AdmittedConfiguration) -> list[TensorRecord]:
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    inventory = build_state_inventory(
        configuration.model_configuration,
        plan_parameter_shapes(configuration.model_configuration),
        optimizer.optimizer_variant,
    )
    return [
        TensorRecord(
            item.canonical_name,
            item.element_dtype,
            item.shape.dimensions,
            item.fill_storage_bits.to_bytes(item.element_dtype.byte_count, "little")
            * item.shape.checked_element_count,
        )
        for item in inventory.tensor_specs()
    ] + [
        TensorRecord(
            "optimizer_state.update_count", ElementDataType.UINT64, (), struct.pack("<Q", 0)
        ),
    ]


def _state_references(directory: Path, document: dict[str, object]) -> tuple[dict[str, str], ...]:
    configuration = configuration_for(document)
    canonical = target_configuration(configuration)
    references = cast(list[dict[str, str]], document["inputs"])
    state = put_payload(
        directory,
        "optimizer_state_tensorpack",
        encode(_initial_state_records(configuration), FORWARD_RESOURCE_BUDGET),
    )
    parameter = references[0]
    artifact = authenticate_graph_parameters(
        configuration, (directory / parameter["path"]).read_bytes(), parameter["sha256"]
    )
    initialization = initialization_record(
        configuration=replace(canonical, workload_configuration=None),
        initialization_input=initialization_input(123),
        parameter_tensorpack=OrdinaryArtifactReference(
            **{**parameter, "name": "initial_parameters"}
        ),
        parameter_generation_id=artifact.parameter_generation_id,
        initial_state_tensorpack_or_null=OrdinaryArtifactReference(
            **{**state, "name": "initial_optimizer_state_tensorpack"}
        ),
    )
    initial = put_payload(
        directory, "initialization_record", encode_initialization_record(initialization)
    )
    ledger = put_payload(
        directory,
        "neuron_reset_ledger",
        encode_neuron_reset_generation_ledger(
            canonical_plan(canonical.model_configuration),
            create_neuron_reset_generation_ledger_root(initial["sha256"]),
        ),
    )
    identity = state_identity(configuration)
    descriptor = OptimizerStateArtifact(
        configuration_sha256=identity.configuration_sha256,
        optimizer_state_compatibility=identity.compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(
            identity.compatibility
        ),
        optimizer_variant=identity.compatibility.optimizer_variant,
        parameter_generation_id=artifact.parameter_generation_id,
        state_tensorpack=payload_identity((directory / state["path"]).read_bytes()),
        neuron_reset_generation_ledger=payload_identity((directory / ledger["path"]).read_bytes()),
    )
    return (
        state,
        initial,
        ledger,
        put_payload(directory, "optimizer_state", encode_optimizer_state_artifact(descriptor)),
        put_payload(directory, "freeze_selection", rfc8785.dumps({"frozen_cohort_ordinals": []})),
    )


def attach_initial_training_state(
    directory: Path,
    document: dict[str, object],
    variant: OptimizerVariant,
    parameter_payload: bytes | None = None,
) -> None:
    """Add the optimizer configuration and the real initial-state artifacts to a request."""

    configuration_document = cast(dict[str, object], document["configuration"])
    optimizer_document = json.loads(optimizer_configuration(variant).serialize())
    configuration_document["optimizer_configuration"] = optimizer_document[
        "optimizer_configuration"
    ]
    references = cast(list[dict[str, str]], document["inputs"])
    if parameter_payload is not None:
        references[0] = put_payload(directory, "parameters", parameter_payload)
    references.extend(_state_references(directory, document))


def training_document(
    directory: Path,
    *,
    loss: LossIdentity = LossIdentity.MEAN_SQUARED_ERROR,
    dtype: NumericDataType = NumericDataType.FP32,
    variant: OptimizerVariant = OptimizerVariant.ADAMW32,
    parameter_payload: bytes | None = None,
) -> dict[str, object]:
    document = request_document(directory, loss=loss, dtype=dtype)
    return complete_training_document(directory, document, variant, parameter_payload)


def complete_training_document(
    directory: Path,
    document: dict[str, object],
    variant: OptimizerVariant,
    parameter_payload: bytes | None = None,
) -> dict[str, object]:
    """Attach the existing training roles to a graph fixture of any admitted shape."""

    attach_initial_training_state(directory, document, variant, parameter_payload)
    document.update(
        verb="train-step",
        request_id="ordinary-initial-train-step",
        expected_outputs=[
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"outputs/{name}.tpk"
                if "tensorpack" in contract
                else f"outputs/{name}.json",
            }
            for name, (contract, media) in TRAIN_OUTPUT_FORMATS.items()
        ],
    )
    return document
