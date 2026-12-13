"""Test-only literal request and persisted-producer wire fixtures, without engine execution."""

import hashlib
from typing import Any, cast

import pytest

from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError

_FORMAT_FAILURE_EXIT_CODE = 4

UPDATE_TRANSITION_CASES = (
    pytest.param(
        ("selftest",),
        {},
        2,
        "optimizer producer cannot carry selftest evidence",
        id="selftest",
    ),
    pytest.param(
        ("source_state_configuration_sha256",),
        "bad",
        4,
        "producer generation/configuration identity must be lowercase SHA-256",
        id="source-digest",
    ),
    pytest.param(
        ("update_evidence",),
        None,
        4,
        "producer optimizer evidence is malformed",
        id="missing-update",
    ),
    pytest.param(
        ("update_evidence", "after", "update_count"),
        "10",
        2,
        "producer state transition or artifact joins differ",
        id="count-jump",
    ),
    pytest.param(
        ("update_evidence", "after", "parameter_generation_id"),
        "6" * 64,
        2,
        "producer state transition or artifact joins differ",
        id="generation-stall",
    ),
    pytest.param(
        ("update_evidence", "before", "parameters", "sha256"),
        "1" * 64,
        2,
        "producer state transition or artifact joins differ",
        id="before-content",
    ),
    pytest.param(
        ("train_steps",),
        [],
        2,
        "train producer must carry its contiguous inline transitions",
        id="empty-train",
    ),
    pytest.param(
        ("train_steps", 0, "loss"),
        0.1,
        2,
        "producer loss must be exactly representable as finite binary32",
        id="loss-rounding",
    ),
    pytest.param(
        ("train_steps", 0, "loss"),
        1e100,
        2,
        "producer loss must be exactly representable as finite binary32",
        id="loss-overflow",
    ),
    pytest.param(
        ("train_steps", 0, "loss"),
        float("inf"),
        2,
        "producer loss must be exactly representable as finite binary32",
        id="loss-nonfinite",
    ),
    pytest.param(
        ("train_steps", 0, "step_ordinal"),
        "00000001",
        2,
        "producer inline transition is not contiguous or source-bound",
        id="ordinal-gap",
    ),
    pytest.param(
        ("train_steps", 0, "input_artifact_identity", "sha256"),
        "1" * 64,
        2,
        "producer inline transition is not contiguous or source-bound",
        id="step-source",
    ),
    pytest.param(
        ("train_steps", 0, "outgoing_parameter_generation_id"),
        "6" * 64,
        2,
        "producer inline transition is not contiguous or source-bound",
        id="step-stall",
    ),
    pytest.param(
        ("train_steps", 1, "outgoing_parameter_generation_id"),
        "8" * 64,
        2,
        "producer final inline generation differs from its update",
        id="final-generation",
    ),
)


def _mutate_wire(document: dict[str, Any], path: tuple[str | int, ...], value: object) -> None:
    selected: Any = document
    for key in path[:-1]:
        selected = selected[key]
    selected[path[-1]] = value


def _assert_wire_refusal(error: RecordAdmissionError, code: int, message: str) -> None:
    assert error.exit_code == code
    assert error.status == (
        "io_or_format_error"
        if code == _FORMAT_FAILURE_EXIT_CODE
        else "usage_or_configuration_error"
    )
    assert str(error) == message


def _producer_reference(name: str, *, state: bool = False) -> dict[str, str]:
    payload = name.encode()
    return {
        "name": name,
        "contract_id": "kamerton:optimizer_state:1.0" if state else "kamerton:tensorpack:1.0",
        "media_type": "application/json" if state else "application/vnd.kamerton.tensorpack.v1",
        "path": name + ".bin",
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _content(reference: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in reference.items() if key != "path"}


def _producer_report_document(verb: str = "forward") -> dict[str, Any]:
    """Represent structural receipts only: no emitted tensor, numerical result or device claim."""
    execution = cast(dict[str, str], _request_document()["requested_execution"])
    inputs = [_producer_reference(role) for role in ("parameters", "input")]
    outputs = [_producer_reference(role) for role in ("output", "activation_cache")]
    if verb == "backward":
        inputs.append(_producer_reference("target"))
        outputs = [_producer_reference(role) for role in ("backward_output", "gradient_snapshot")]
    elif verb == "backward-from-cache":
        inputs = [
            _producer_reference(role) for role in ("parameters", "activation_cache", "target")
        ]
        inputs.append(
            dict(
                _producer_reference("activation_cache_report"),
                contract_id="kamerton:engine_protocol:1.0",
                media_type="application/json",
            )
        )
        outputs = [_producer_reference(role) for role in ("backward_output", "gradient_snapshot")]
    return {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": "wire-producer",
        "request_sha256": "0" * 64,
        "verb": verb,
        "status": "success",
        "exit_code": 0,
        "requested_execution": execution,
        "resolved_execution": dict(execution),
        "inputs": inputs,
        "outputs": outputs,
        "error": None,
        "refusal": None,
        "capabilities": None,
        "provenance": {
            "snapshots": [],
            "train_steps": [],
            "selftest": None,
            "update_evidence": None,
            "source_state_configuration_sha256": None,
        },
    }


def _cache_report_document() -> dict[str, Any]:
    report = _producer_report_document()
    report["provenance"]["snapshots"] = [
        {
            **current_consumed_versions().document(),
            "configuration_sha256": "4" * 64,
            "parameter_inventory_sha256": "5" * 64,
            "parameter_generation_id": "6" * 64,
            "parameter_fingerprint_sha256": "7" * 64,
            "optimizer_state_identity": None,
            "prng_identity": None,
            "input_artifact_identities": [_content(report["inputs"][1])],
            "target_artifact_identity": None,
            "execution_identities": {
                name: dict(report[name]) for name in ("requested_execution", "resolved_execution")
            },
            "producer_identity": {"structural_fixture": True},
            "snapshot_identity": {
                "producer_verb": "forward",
                "phase": "forward",
                "type": "activation_cache_v1",
                "payload_artifact_name": "activation_cache",
            },
            "payload_inventory_identity": {"sha256": "8" * 64},
        }
    ]
    return report


def _update_report_document(verb: str = "train-step") -> dict[str, Any]:
    report = _producer_report_document(verb)
    states = ("parameters", "optimizer_state_tensorpack", "optimizer_state", "neuron_reset_ledger")
    inputs = [_producer_reference(role, state=role in states[2:]) for role in states]
    inputs.extend(
        [
            dict(
                _producer_reference("freeze_selection"),
                contract_id=report["contract_id"],
                media_type="application/json",
            ),
            dict(
                _producer_reference("initialization_record"),
                contract_id="kamerton:initialization:1.0",
                media_type="application/json",
            ),
        ]
    )
    outputs = [_producer_reference("next_" + role, state=role in states[2:]) for role in states]
    outputs[-1].update(byte_count=inputs[3]["byte_count"], sha256=inputs[3]["sha256"])
    steps = []
    if verb == "train":
        incoming = "6" * 64
        for ordinal, outgoing in enumerate(("9" * 64, "7" * 64)):
            pair = [
                _producer_reference(f"step_{ordinal:08d}_{role}") for role in ("input", "target")
            ]
            inputs.extend(pair)
            steps.append(
                {
                    "step_ordinal": f"{ordinal:08d}",
                    "loss": 0.5,
                    "incoming_parameter_generation_id": incoming,
                    "outgoing_parameter_generation_id": outgoing,
                    "input_artifact_identity": _content(pair[0]),
                    "target_artifact_identity": _content(pair[1]),
                }
            )
            incoming = outgoing
    else:
        inputs.extend(
            _producer_reference(role)
            for role in (
                ("input", "target")
                if verb == "train-step"
                else ("gradient_snapshot", "gradient_snapshot_report")
            )
        )
        if verb == "train-step":
            outputs.extend(
                _producer_reference(role)
                for role in ("output", "backward_output", "gradient_snapshot")
            )
    before: dict[str, Any] = {
        role: _content(reference) for role, reference in zip(states, inputs, strict=False)
    }
    after: dict[str, Any] = {
        role: dict(_content(reference), name="next_" + role)
        for role, reference in zip(states, outputs, strict=False)
    }
    before.update(parameter_generation_id="6" * 64, update_count="7")
    after.update(parameter_generation_id="7" * 64, update_count="9" if verb == "train" else "8")
    report.update(inputs=inputs, outputs=outputs)
    report["provenance"].update(
        train_steps=steps,
        source_state_configuration_sha256="8" * 64,
        update_evidence={
            "before": before,
            "after": after,
            "freeze_selection_artifact_identity": _content(inputs[4]),
        },
    )
    return report


def _request_document() -> dict[str, object]:
    return {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": "request-1",
        "verb": "forward",
        "output_directory": "outputs",
        "requested_execution": {
            "engine_id": "python_engine",
            "backend_id": "gpu_backend",
            "provider_id": "project_owned_provider",
            "configuration_id": "python_gpu_fp32",
            "target_id": "gpu",
            "device_id": "device0",
            "master_dtype": "fp32",
            "compute_dtype": "fp32",
            "accumulation_dtype": "fp32",
            "storage_dtype": "fp32",
            "materialization_permission": "forbid",
        },
        "allow_substitution": False,
        "configuration": {"note": "€"},
        "inputs": [
            {
                "name": "input",
                "contract_id": "kamerton:test_input:1.0",
                "media_type": "application/octet-stream",
                "path": "input.bin",
                "byte_count": "3",
                "sha256": "0" * 64,
            }
        ],
        "expected_outputs": [
            {
                "name": "result",
                "contract_id": "kamerton:test_result:1.0",
                "media_type": "application/json",
                "path": "outputs/result.json",
            }
        ],
    }


__all__ = ["_request_document"]
