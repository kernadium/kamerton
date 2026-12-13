"""Shared synthetic large-payload staging and inventory helpers for payload-record tests."""

from __future__ import annotations

import hashlib
import struct
from functools import cache
from pathlib import Path

from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.ordinary.ordinary_requests import artifact_reference
from kamerton_benchmark.results.verify import _verify_inventory
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.time_budget.train_sequence_inputs import (
    TRAIN_SEQUENCE_CONTROL_ROLE,
    train_sequence_control,
)

TENSORPACK = ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")
PROTOCOL_JSON = ("kamerton:engine_protocol:1.0", "application/json")
INIT_JSON = ("kamerton:initialization:1.0", "application/json")
OPT_JSON = ("kamerton:optimizer_state:1.0", "application/json")
REPO_ROOT = Path(__file__).resolve().parents[3]


def _f32(value: JsonValue) -> JsonValue:
    return (
        float(struct.unpack("<f", struct.pack("<f", float(value)))[0])
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else value
    )


def training_profile(network_number: int, recipe: str = "adamw32") -> JsonObject:
    """Load one training profile and round numeric optimizer fields to FP32."""
    wrapper = load_json(
        REPO_ROOT / f"benchmarks/profiles/training-network-{network_number}-batch1-{recipe}.json",
        "p",
    )
    network = load_json(REPO_ROOT / str(wrapper["network_profile"]), "network")
    opt = require_object(wrapper["optimizer_configuration"], "optimizer")
    return {
        "model_configuration": network["model_configuration"],
        "workload_configuration": network["workload_configuration"],
        "optimizer_configuration": {key: _f32(val) for key, val in opt.items()},
    }


@cache
def zero_digest(byte_count: int) -> str:
    """Return the SHA-256 hex digest of byte_count zero bytes."""
    digest, block = hashlib.sha256(), bytes(1 << 20)
    for offset in range(0, byte_count, len(block)):
        digest.update(block[: min(len(block), byte_count - offset)])
    return digest.hexdigest()


def zero_reference(name: str, field: str, byte_count: int) -> JsonObject:
    """Build a TensorPack artifact reference for a synthetic sparse zero file."""
    return {
        "name": name,
        "path": f"{field}/{name}",
        "contract_id": TENSORPACK[0],
        "media_type": TENSORPACK[1],
        "byte_count": str(byte_count),
        "sha256": zero_digest(byte_count),
    }


def write_artifact(path: Path, payload: bytes | int) -> None:
    """Write raw bytes or a sparse zero file of the requested byte count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, bytes):
        path.write_bytes(payload)
    else:
        with path.open("wb") as handle:
            handle.truncate(payload)


def reference_identity(reference: JsonObject) -> JsonObject:
    """Extract the five artifact-identity fields from a request/output reference."""
    return {
        key: reference[key] for key in ("name", "contract_id", "media_type", "byte_count", "sha256")
    }


def inputs_by_name(inputs: list[JsonValue]) -> dict[str, JsonObject]:
    """Index request input references by their declared artifact name."""
    return {str(require_object(item, "in")["name"]): require_object(item, "in") for item in inputs}


def stage_small_train_inputs(sample: Path, *, step_count: int) -> list[JsonValue]:
    """Write the seven small ordinary-training inputs and return their references."""
    small_inputs = (
        ("optimizer_state", b"{}", OPT_JSON),
        ("neuron_reset_ledger", b"{}", OPT_JSON),
        ("initialization_record", b"{}", INIT_JSON),
        ("freeze_selection", b"{}", PROTOCOL_JSON),
        (
            TRAIN_SEQUENCE_CONTROL_ROLE,
            train_sequence_control(step_count, cycle_length=1),
            PROTOCOL_JSON,
        ),
        ("step_00000000_input", b"TEST_ONLY_X", TENSORPACK),
        ("step_00000000_target", b"TEST_ONLY_Y", TENSORPACK),
    )
    references: list[JsonValue] = []
    for role, payload, (contract, media) in small_inputs:
        write_artifact(sample / "inputs" / role, payload)
        references.append(artifact_reference(role, f"inputs/{role}", payload, contract, media))
    return references


def train_step_provenance(named_inputs: dict[str, JsonObject]) -> JsonObject:
    """Build single-step training provenance bound to step 00000000 input/target."""
    return {
        "step_ordinal": "00000000",
        "loss": 1.0,
        "input_artifact_identity": reference_identity(named_inputs["step_00000000_input"]),
        "target_artifact_identity": reference_identity(named_inputs["step_00000000_target"]),
        "incoming_parameter_generation_id": "a" * 64,
        "outgoing_parameter_generation_id": "b" * 64,
    }


def success_report(
    request: JsonObject,
    outputs: list[JsonValue],
    *,
    snapshots: list[JsonValue] | None = None,
    train_steps: list[JsonValue] | None = None,
    update_evidence: JsonObject | None = None,
) -> JsonObject:
    """Build a synthetic successful completion report matching request identity."""
    return {
        "capabilities": None,
        "contract_id": request["contract_id"],
        "error": None,
        "exit_code": 0,
        "inputs": request["inputs"],
        "refusal": None,
        "request_id": request["request_id"],
        "request_sha256": sha256_bytes(canonical_json_bytes(request)),
        "requested_execution": request["requested_execution"],
        "resolved_execution": request["requested_execution"],
        "status": "success",
        "verb": request["verb"],
        "outputs": outputs,
        "provenance": {
            "snapshots": [] if snapshots is None else snapshots,
            "train_steps": [] if train_steps is None else train_steps,
            "selftest": None,
            "source_state_configuration_sha256": None,
            "update_evidence": update_evidence,
        },
    }


def verify_bundle_inventory(bundle: Path) -> dict[str, JsonObject]:
    """Run the result verifier's inventory check over every retained file."""
    files: list[JsonValue] = [
        file_record(bundle, path) for path in sorted(bundle.rglob("*")) if path.is_file()
    ]
    (bundle / "manifest.json").write_bytes(b"{}")
    try:
        return _verify_inventory(bundle, {"files": files, "file_count": len(files)})
    finally:
        (bundle / "manifest.json").unlink()
