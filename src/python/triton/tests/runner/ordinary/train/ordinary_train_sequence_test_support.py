"""Connected ordinary train fixtures using existing native host receipts, never substitute math."""

import json
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_canonical.runner.protocol.report_records import EngineReport
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._producer_identity import ProducerFacts
from kamerton_triton.runner.training import ordinary_train
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import (
    install_continuation_boundary,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document


def synthetic_producer_facts() -> ProducerFacts:
    """The producer facts that the training-sequence fixtures publish with."""
    return ProducerFacts({"host_continuation_receipts_only": True}, synthetic_producer_versions())


def train_sequence_document(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    dtype: NumericDataType = NumericDataType.FP32,
    variant: OptimizerVariant = OptimizerVariant.ADAMW32,
) -> tuple[dict[str, Any], dict[str, Any]]:
    install_continuation_boundary(monkeypatch)
    monkeypatch.setattr(ordinary_train, "producer_facts", synthetic_producer_facts)
    single = cast(dict[str, Any], training_document(directory, dtype=dtype, variant=variant))
    return sequence_from_step(single), single


def sequence_from_step(single: dict[str, Any], *, count: int = 3) -> dict[str, Any]:
    document = json.loads(json.dumps(single))
    sources = {item["name"]: item for item in document["inputs"]}
    document["inputs"] = [
        item for item in document["inputs"] if item["name"] not in ("input", "target")
    ]
    document["inputs"].extend(
        dict(sources[role], name=f"step_{ordinal:08d}_{role}")
        for ordinal in range(count)
        for role in ("input", "target")
    )
    document.update(verb="train", request_id="ordinary-train-sequence", output_directory="sequence")
    document["expected_outputs"] = [
        dict(item, path="sequence/" + Path(item["path"]).name)
        for item in document["expected_outputs"]
        if item["name"].startswith("next_")
    ]
    return cast(dict[str, Any], document)


def distinguish_train_pairs(directory: Path, document: dict[str, Any]) -> None:
    """Give all three inputs and MSE targets distinct values that survive BF16 conversion."""

    references = {item["name"]: item for item in document["inputs"]}
    for ordinal in range(3):
        for role, value in (("input", 0.25 * (ordinal + 1)), ("target", 0.5 + 0.25 * ordinal)):
            reference = references[f"step_{ordinal:08d}_{role}"]
            records = read_tensor_pack(
                (directory / reference["path"]).read_bytes(),
                reference["sha256"],
                FORWARD_RESOURCE_BUDGET,
            ).records
            source_record = records[0]
            changed = replace(
                source_record, payload=struct.pack("<f", value) + source_record.payload[4:]
            )
            reference["path"] = f"step-{ordinal}-{role}.tpk"
            replace_payload(
                directory, reference, encode((changed, *records[1:]), FORWARD_RESOURCE_BUDGET)
            )
    for role in ("input", "target"):
        assert (
            len({references[f"step_{ordinal:08d}_{role}"]["sha256"] for ordinal in range(3)}) == 3
        )


def assert_train_transitions(
    directory: Path, provenance: dict[str, Any], transitions: list[dict[str, Any]]
) -> None:
    """Join every inline row and the outer transaction to the actual repeated-step reports."""

    assert len(provenance["train_steps"]) == len(transitions)
    initial = transitions[0]["provenance"]
    final = transitions[-1]["provenance"]
    assert provenance["update_evidence"]["before"] == initial["update_evidence"]["before"]
    assert provenance["update_evidence"]["after"] == final["update_evidence"]["after"]
    assert (
        provenance["update_evidence"]["freeze_selection_artifact_identity"]
        == initial["update_evidence"]["freeze_selection_artifact_identity"]
    )
    assert (
        provenance["source_state_configuration_sha256"]
        == initial["source_state_configuration_sha256"]
    )
    for ordinal, step in enumerate(provenance["train_steps"]):
        transition = transitions[ordinal]
        update = transition["provenance"]["update_evidence"]
        assert (
            step["incoming_parameter_generation_id"] == update["before"]["parameter_generation_id"]
        )
        assert (
            step["outgoing_parameter_generation_id"] == update["after"]["parameter_generation_id"]
        )
        assert step["step_ordinal"] == f"{ordinal:08d}"
        for role in ("input", "target"):
            source = next(item for item in transition["inputs"] if item["name"] == role)
            identity = {key: value for key, value in source.items() if key != "path"}
            identity["name"] = f"step_{ordinal:08d}_{role}"
            assert step[role + "_artifact_identity"] == identity
        output = next(item for item in transition["outputs"] if item["name"] == "backward_output")
        records = read_tensor_pack(
            (directory / output["path"]).read_bytes(), output["sha256"], FORWARD_RESOURCE_BUDGET
        )
        assert step["loss"] == struct.unpack("<f", records.find("loss").payload)[0]


def forbid_train_execution(*_arguments: object, **_keywords: object) -> None:
    pytest.fail("invalid train inputs reached native execution")


def execute_train_document(directory: Path, document: dict[str, Any]) -> EngineReport:
    output = directory / document["output_directory"]
    return ordinary_train.execute_ordinary_train(
        json.dumps(document).encode(), directory, output / "report.json"
    )


def assert_failed_train(
    directory: Path, document: dict[str, Any], report: EngineReport, exit_code: int
) -> None:
    output = directory / document["output_directory"]
    assert report.exit_code == exit_code, report.error
    assert report.outputs == ()
    assert [item.name for item in output.iterdir()] == ["report.json"]
    provenance = json.loads((output / "report.json").read_bytes())["provenance"]
    assert provenance["train_steps"] == provenance["snapshots"] == []
    assert provenance["update_evidence"] is None
