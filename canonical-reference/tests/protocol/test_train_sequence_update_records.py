"""Known answers and refusal probes for cyclic train_sequence_control update joins."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import pytest
import rfc8785

from kamerton_canonical.runner.protocol import producer_records, update_records
from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError
from tests.protocol.protocol_request_support import (
    _assert_wire_refusal,
    _content,
    _producer_reference,
    _update_report_document,
)

_BEFORE_GEN = "6" * 64
_PREVIOUS_GEN = "9" * 64
_AFTER_GEN = "7" * 64
_OTHER_GEN = "8" * 64


def _control_reference(
    *,
    contract_id: str = "kamerton:engine_protocol:1.0",
    media_type: str = "application/json",
) -> dict[str, str]:
    payload = b'{"schema":"kamerton.train-sequence-control/v1","step_count":5}'
    return {
        "name": "train_sequence_control",
        "contract_id": contract_id,
        "media_type": media_type,
        "path": "train_sequence_control.json",
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _cyclic_train_report(
    *,
    pair_count: int = 2,
    before_count: int = 7,
    completed: int = 5,
    incoming_generation: str | None = None,
) -> dict[str, Any]:
    report = _update_report_document("train")
    inputs = [item for item in report["inputs"] if not item["name"].startswith("step_")]
    inputs.append(_control_reference())
    step_pairs: list[tuple[dict[str, str], dict[str, str]]] = []
    for ordinal in range(pair_count):
        pair_in = _producer_reference(f"step_{ordinal:08d}_input")
        pair_tg = _producer_reference(f"step_{ordinal:08d}_target")
        inputs.extend((pair_in, pair_tg))
        step_pairs.append((pair_in, pair_tg))
    expected_ordinal = (completed - 1) % pair_count
    final_in, final_tg = step_pairs[expected_ordinal]
    incoming = (
        incoming_generation
        if incoming_generation is not None
        else (_BEFORE_GEN if completed == 1 else _PREVIOUS_GEN)
    )
    report["inputs"] = inputs
    report["provenance"]["train_steps"] = [
        {
            "step_ordinal": f"{expected_ordinal:08d}",
            "loss": 0.5,
            "incoming_parameter_generation_id": incoming,
            "outgoing_parameter_generation_id": _AFTER_GEN,
            "input_artifact_identity": _content(final_in),
            "target_artifact_identity": _content(final_tg),
        }
    ]
    report["provenance"]["update_evidence"]["before"]["update_count"] = str(before_count)
    report["provenance"]["update_evidence"]["after"]["update_count"] = str(before_count + completed)
    return report


class WhenTrainSequenceControlJoinsCyclicSessionEvidence:
    @pytest.mark.parametrize(
        ("pair_count", "completed", "expected_ordinal"),
        (
            pytest.param(2, 1, "00000000", id="single-step-prefix"),
            pytest.param(2, 5, "00000000", id="cyclic-wrap-to-zero"),
            pytest.param(3, 5, "00000001", id="cyclic-wrap-nonzero"),
            pytest.param(2, 2_147_483_647, "00000000", id="max-session-steps"),
        ),
    )
    def should_admit_final_cyclic_step_and_cumulative_update_count(
        self, pair_count: int, completed: int, expected_ordinal: str
    ) -> None:
        # Given: a canonical train report carrying train_sequence_control and one final step record
        document = _cyclic_train_report(pair_count=pair_count, completed=completed)

        # When: provenance shape and update authority joins run on the report
        update_records.validate_provenance_shape(document)
        authority = update_records.update_authority(document)

        # Then: cumulative count, outer generations, and exact cyclic ordinal are accepted
        assert authority.before_generation == _BEFORE_GEN
        assert authority.after_generation == _AFTER_GEN
        assert authority.after_count - authority.before_count == completed
        assert document["provenance"]["train_steps"][0]["step_ordinal"] == expected_ordinal
        assert producer_records.producer_document(rfc8785.dumps(document)) == document

    def should_preserve_one_shot_contiguous_train_contract_without_control(self) -> None:
        # Given: an ordinary two-step train report with no train_sequence_control input
        document = _update_report_document("train")
        # When: update_count claims five steps while only two inline steps are recorded
        document["provenance"]["update_evidence"]["after"]["update_count"] = "12"
        # Then: one-shot train still requires exact len(train_steps) == after - before
        with pytest.raises(RecordAdmissionError) as refusal:
            update_records.update_authority(document)
        _assert_wire_refusal(refusal.value, 2, "producer state transition or artifact joins differ")


class WhenTrainSequenceControlViolatesClosedContract:
    @pytest.mark.parametrize(
        "verb",
        (
            pytest.param("train-step", id="train-step"),
            pytest.param("apply-optimizer", id="apply-optimizer"),
        ),
    )
    def should_refuse_control_artifact_on_non_train_verbs(self, verb: str) -> None:
        # Given: an otherwise valid non-train optimizer report with train_sequence_control added
        document = _update_report_document(verb)
        document["inputs"].append(_control_reference())
        # When: role admission runs
        # Then: non-train verbs reject train_sequence_control as an invalid artifact role
        with pytest.raises(RecordAdmissionError) as refusal:
            update_records.update_authority(document)
        _assert_wire_refusal(
            refusal.value, 4, "producer artifact roles do not match its verb and steps"
        )

    @pytest.mark.parametrize(
        ("mutation", "code", "message"),
        (
            pytest.param(
                "duplicate-control",
                4,
                "producer artifact roles do not match its verb and steps",
                id="duplicate-control",
            ),
            pytest.param(
                "bad-control-contract",
                2,
                "producer source-state format differs",
                id="bad-control-contract",
            ),
            pytest.param(
                "bad-control-media-type",
                2,
                "producer source-state format differs",
                id="bad-control-media-type",
            ),
            pytest.param(
                "bad-step-media-type",
                2,
                "producer source-state format differs",
                id="bad-step-media-type",
            ),
            pytest.param(
                "unpaired-step",
                4,
                "producer artifact roles do not match its verb and steps",
                id="unpaired-step",
            ),
            pytest.param(
                "noncontiguous-step",
                4,
                "producer artifact roles do not match its verb and steps",
                id="noncontiguous-step",
            ),
            pytest.param(
                "zero-pairs",
                4,
                "producer artifact roles do not match its verb and steps",
                id="zero-pairs",
            ),
            pytest.param(
                "too-many-pairs",
                4,
                "producer artifact roles do not match its verb and steps",
                id="too-many-pairs",
            ),
            pytest.param(
                "repeated-pair-identity",
                2,
                "cyclic train producer repeats a step input/target pair identity",
                id="repeated-pair-identity",
            ),
            pytest.param(
                "zero-completed",
                2,
                "cyclic train producer update count is outside session bounds",
                id="zero-completed",
            ),
            pytest.param(
                "negative-completed",
                2,
                "cyclic train producer update count is outside session bounds",
                id="negative-completed",
            ),
            pytest.param(
                "above-max-completed",
                2,
                "cyclic train producer update count is outside session bounds",
                id="above-max-completed",
            ),
            pytest.param(
                "empty-train-steps",
                2,
                "cyclic train producer must carry exactly one final inline transition",
                id="empty-train-steps",
            ),
            pytest.param(
                "two-train-steps",
                2,
                "cyclic train producer must carry exactly one final inline transition",
                id="two-train-steps",
            ),
            pytest.param(
                "wrong-cyclic-ordinal",
                2,
                "producer inline transition is not contiguous or source-bound",
                id="wrong-cyclic-ordinal",
            ),
            pytest.param(
                "wrong-step-input-identity",
                2,
                "producer inline transition is not contiguous or source-bound",
                id="wrong-step-input-identity",
            ),
            pytest.param(
                "wrong-step-target-identity",
                2,
                "producer inline transition is not contiguous or source-bound",
                id="wrong-step-target-identity",
            ),
            pytest.param(
                "single-step-incoming-mismatch",
                2,
                "producer inline transition is not contiguous or source-bound",
                id="single-step-incoming-mismatch",
            ),
            pytest.param(
                "multi-step-incoming-equals-before",
                2,
                "producer inline transition is not contiguous or source-bound",
                id="multi-step-incoming-equals-before",
            ),
            pytest.param(
                "outgoing-generation-mismatch",
                2,
                "producer final inline generation differs from its update",
                id="outgoing-generation-mismatch",
            ),
            pytest.param(
                "stalled-step-generation",
                2,
                "producer inline transition is not contiguous or source-bound",
                id="stalled-step-generation",
            ),
            pytest.param(
                "non-binary32-loss",
                2,
                "producer loss must be exactly representable as finite binary32",
                id="non-binary32-loss",
            ),
            pytest.param(
                "stalled-outer-generation",
                2,
                "producer state transition or artifact joins differ",
                id="stalled-outer-generation",
            ),
        ),
    )
    def should_refuse_single_defect_beside_valid_cyclic_report(
        self, mutation: str, code: int, message: str
    ) -> None:
        # Given: an otherwise valid cyclic train report mutated with exactly one defect
        document = (
            _cyclic_train_report(completed=1, incoming_generation=_OTHER_GEN)
            if mutation == "single-step-incoming-mismatch"
            else _cyclic_train_report()
        )
        _apply_cyclic_mutation(document, mutation)

        # When: update_authority authenticates the report
        # Then: the exact exit code, status, and refusal message are raised
        with pytest.raises(RecordAdmissionError) as refusal:
            update_records.update_authority(document)
        _assert_wire_refusal(refusal.value, code, message)


def _set_input_field(document: dict[str, Any], name: str, field: str, value: str) -> None:
    for item in document["inputs"]:
        if item["name"] == name:
            item[field] = value


def _mutate_noncontiguous(document: dict[str, Any]) -> None:
    for item in document["inputs"]:
        if item["name"].startswith("step_00000001_"):
            item["name"] = item["name"].replace("00000001", "00000002")


def _mutate_too_many_pairs(document: dict[str, Any]) -> None:
    for ordinal in range(2, 2046):
        document["inputs"].append(_producer_reference(f"step_{ordinal:08d}_input"))
        document["inputs"].append(_producer_reference(f"step_{ordinal:08d}_target"))


def _mutate_repeated_pair(document: dict[str, Any]) -> None:
    by_name = {item["name"]: item for item in document["inputs"]}
    for suffix in ("input", "target"):
        by_name[f"step_00000001_{suffix}"]["byte_count"] = by_name[f"step_00000000_{suffix}"][
            "byte_count"
        ]
        by_name[f"step_00000001_{suffix}"]["sha256"] = by_name[f"step_00000000_{suffix}"]["sha256"]


def _mutate_stalled_outer(document: dict[str, Any]) -> None:
    document["provenance"]["update_evidence"]["after"]["parameter_generation_id"] = _BEFORE_GEN
    document["provenance"]["train_steps"][0]["outgoing_parameter_generation_id"] = _BEFORE_GEN


def _set_after_count(value: str) -> Callable[[dict[str, Any]], None]:
    def apply(document: dict[str, Any]) -> None:
        document["provenance"]["update_evidence"]["after"]["update_count"] = value

    return apply


def _set_step_field(field: str, value: object) -> Callable[[dict[str, Any]], None]:
    def apply(document: dict[str, Any]) -> None:
        document["provenance"]["train_steps"][0][field] = value

    return apply


def _set_step_artifact_sha(field: str, digest: str) -> Callable[[dict[str, Any]], None]:
    def apply(document: dict[str, Any]) -> None:
        document["provenance"]["train_steps"][0][field]["sha256"] = digest

    return apply


_CYCLIC_MUTATIONS: dict[str, Callable[[dict[str, Any]], None]] = {
    "duplicate-control": lambda doc: doc["inputs"].append(_control_reference()),
    "bad-control-contract": lambda doc: _set_input_field(
        doc, "train_sequence_control", "contract_id", "kamerton:wrong:1.0"
    ),
    "bad-control-media-type": lambda doc: _set_input_field(
        doc, "train_sequence_control", "media_type", "application/octet-stream"
    ),
    "bad-step-media-type": lambda doc: _set_input_field(
        doc, "step_00000001_input", "media_type", "application/json"
    ),
    "unpaired-step": lambda doc: doc.__setitem__(
        "inputs", [item for item in doc["inputs"] if item["name"] != "step_00000001_target"]
    ),
    "noncontiguous-step": _mutate_noncontiguous,
    "zero-pairs": lambda doc: doc.__setitem__(
        "inputs", [item for item in doc["inputs"] if not item["name"].startswith("step_")]
    ),
    "too-many-pairs": _mutate_too_many_pairs,
    "repeated-pair-identity": _mutate_repeated_pair,
    "zero-completed": _set_after_count("7"),
    "negative-completed": _set_after_count("6"),
    "above-max-completed": _set_after_count(str(7 + 2_147_483_648)),
    "empty-train-steps": lambda doc: doc["provenance"].__setitem__("train_steps", []),
    "two-train-steps": lambda doc: doc["provenance"]["train_steps"].append(
        dict(doc["provenance"]["train_steps"][0])
    ),
    "wrong-cyclic-ordinal": _set_step_field("step_ordinal", "00000001"),
    "wrong-step-input-identity": _set_step_artifact_sha("input_artifact_identity", "1" * 64),
    "wrong-step-target-identity": _set_step_artifact_sha("target_artifact_identity", "1" * 64),
    "single-step-incoming-mismatch": lambda _doc: None,
    "multi-step-incoming-equals-before": _set_step_field(
        "incoming_parameter_generation_id", _BEFORE_GEN
    ),
    "outgoing-generation-mismatch": _set_step_field("outgoing_parameter_generation_id", _OTHER_GEN),
    "stalled-step-generation": _set_step_field("incoming_parameter_generation_id", _AFTER_GEN),
    "non-binary32-loss": _set_step_field("loss", 0.1),
    "stalled-outer-generation": _mutate_stalled_outer,
}


def _apply_cyclic_mutation(document: dict[str, Any], mutation: str) -> None:
    _CYCLIC_MUTATIONS[mutation](document)
