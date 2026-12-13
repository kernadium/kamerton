"""Shared construction helpers for ordinary protocol requests and artifact declarations."""

from __future__ import annotations

import hashlib

from kamerton_smoke.envelope import JsonObject, JsonValue

# Harness-owned fixture seed; the retained seed fixture binds its actual bytes,
# rather than acting as an engine default or selected measurement value.
TINY_PARAMETER_SEED = "0x0000000000000123"


def artifact_reference(
    name: str, path: str, payload: bytes, contract: str, media: str
) -> JsonObject:
    return {
        "name": name,
        "path": path,
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "contract_id": contract,
        "media_type": media,
    }


def configuration(profile: JsonObject, execution: JsonObject, *, training: bool) -> JsonObject:
    return {
        "contract_id": "kamerton:configuration:1.0",
        "model_configuration": profile["model_configuration"],
        "workload_configuration": profile["workload_configuration"] if training else None,
        "optimizer_configuration": profile["optimizer_configuration"],
        "execution_configuration": execution,
    }


def ordinary_request(
    identity: str,
    verb: str,
    execution: JsonObject,
    configuration: JsonObject,
    artifacts: tuple[list[JsonValue], list[JsonValue]],
) -> JsonObject:
    return {
        "allow_substitution": False,
        "configuration": configuration,
        "contract_id": "kamerton:engine_protocol:1.0",
        "expected_outputs": artifacts[1],
        "inputs": artifacts[0],
        "output_directory": "outputs",
        "request_id": identity,
        "requested_execution": execution,
        "verb": verb,
    }


def inference_configuration(
    profile: JsonObject, execution: JsonObject, *, initialize: bool = False
) -> JsonObject:
    """Use the exact model/route, with no optimizer and no in-engine loss.

    The original profile keeps its loss/target recipe for post-clock evaluation;
    it is never passed as a training configuration to the prediction owner.
    """
    workload = profile["workload_configuration"]
    if not isinstance(workload, dict):
        raise ValueError("inference requires an explicit workload")
    return {
        "contract_id": "kamerton:configuration:1.0",
        "model_configuration": profile["model_configuration"],
        "workload_configuration": None if initialize else {**workload, "loss_identity": None},
        "optimizer_configuration": None,
        "execution_configuration": execution,
    }


def output_declaration(name: str) -> JsonObject:
    tensorpack = name in {"output", "loss", "activation_cache"} or name.endswith(
        ("parameters", "state_tensorpack")
    )
    return {
        "name": name,
        "path": "outputs/" + name,
        "contract_id": "kamerton:tensorpack:1.0"
        if tensorpack
        else "kamerton:initialization:1.0"
        if name == "initialization_record"
        else "kamerton:optimizer_state:1.0",
        "media_type": "application/vnd.kamerton.tensorpack.v1"
        if tensorpack
        else "application/json",
    }


def initialization_outputs() -> list[JsonValue]:
    """PROTOCOL-001: parameters precede their record, then the bound ledger/state."""
    return [
        output_declaration(name)
        for name in (
            "initial_parameters",
            "initial_optimizer_state_tensorpack",
            "initialization_record",
            "initial_neuron_reset_ledger",
            "initial_optimizer_state",
        )
    ]


def capability_request(request_id: str, requested_execution: JsonObject) -> JsonObject:
    return {
        "allow_substitution": False,
        "configuration": {},
        "contract_id": "kamerton:engine_protocol:1.0",
        "expected_outputs": [
            {
                "contract_id": "kamerton:engine_protocol:1.0",
                "media_type": "application/json",
                "name": "capability_evidence",
                "path": "outputs/capability.json",
            }
        ],
        "inputs": [],
        "output_directory": "outputs",
        "request_id": request_id,
        "requested_execution": requested_execution,
        "verb": "capabilities",
    }


__all__ = [
    "TINY_PARAMETER_SEED",
    "artifact_reference",
    "capability_request",
    "configuration",
    "inference_configuration",
    "initialization_outputs",
    "ordinary_request",
    "output_declaration",
]
