"""Train grammar and complete source authentication precede any private numerical transaction."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import rfc8785

from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.training import ordinary_train
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import (
    assert_failed_train,
    execute_train_document,
    forbid_train_execution,
    train_sequence_document,
)


class WhenTrainValidatesAllDeclaredSources:
    @pytest.mark.parametrize(
        "mutation", ("contract", "media", "collision"), ids=("contract", "media", "collision")
    )
    def should_refuse_incompatible_final_output_declarations_before_execution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: a complete train with one invalid final publication declaration.
        document, _ = train_sequence_document(tmp_path, monkeypatch)
        outputs = document["expected_outputs"]
        if mutation == "collision":
            outputs[1]["path"] = outputs[0]["path"]
        else:
            outputs[0]["contract_id" if mutation == "contract" else "media_type"] = "wrong"
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", forbid_train_execution)
        # When: output admission precedes state authentication and numerical work.
        result = execute_train_document(tmp_path, document)
        # Then: no artifact is published and the exact output-contract refusal is retained.
        assert_failed_train(tmp_path, document, result, 2)
        assert result.error is not None
        assert result.error.message == (
            "train final output destinations must be distinct"
            if mutation == "collision"
            else "train final output contract or media type differs"
        )

    @pytest.mark.parametrize(
        "mutation",
        (
            "empty",
            "duplicate",
            "output",
            "gap",
            "short",
            "long",
            "unicode",
            "missing-target",
            "unknown",
            "old-input",
            "diagnostic",
        ),
        ids=(
            "empty",
            "duplicate",
            "step-output",
            "gap",
            "short",
            "long",
            "unicode",
            "missing-target",
            "unknown",
            "old-input",
            "diagnostic",
        ),
    )
    def should_reject_noncontiguous_or_unknown_roles_before_artifact_reads(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: one defect in the closed step-role grammar and an unreadable parameter artifact.
        document, _ = train_sequence_document(tmp_path, monkeypatch)
        inputs = document["inputs"]
        reference = next(item for item in inputs if item["name"] == "step_00000002_target")
        if mutation == "empty":
            document["inputs"] = [item for item in inputs if not item["name"].startswith("step_")]
        elif mutation == "duplicate":
            inputs.append(dict(reference))
        elif mutation == "output":
            document["expected_outputs"][0]["name"] = "step_00000000_input"
        elif mutation == "missing-target":
            inputs.remove(reference)
        else:
            reference["name"] = {
                "gap": "step_00000003_target",
                "short": "step_0000002_target",
                "long": "step_000000002_target",
                "unicode": "step_0000000٢_target",
                "unknown": "step_00000002_extra",
                "old-input": "input",
                "diagnostic": "diagnostic_capture",
            }[mutation]
        next(item for item in inputs if item["name"] == "parameters")["path"] = "missing.tpk"
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", forbid_train_execution)
        # When: grammar admission runs before all filesystem authentication.
        result = execute_train_document(tmp_path, document)
        # Then: invalid role structure, not the later unreadable file, produces exit two only.
        assert_failed_train(tmp_path, document, result, 2)
        assert result.error is not None
        assert result.error.message == (
            "train requires its shared state, at least one input/target pair and four final outputs"
            if mutation in ("empty", "output")
            else "train artifact roles must be unique"
            if mutation == "duplicate"
            else "train input/target ordinals must be paired and contiguous from zero"
            if mutation == "gap"
            else "train step roles must be exact eight-digit input/target pairs"
        )

    @pytest.mark.parametrize(
        "mutation",
        ("checksum", "shape", "format", "loss", "optimizer"),
        ids=(
            "last-pair-checksum",
            "last-pair-shape",
            "last-pair-format",
            "null-loss",
            "no-optimizer",
        ),
    )
    def should_authenticate_every_pair_before_any_native_step(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: an otherwise valid train has a defect only in the final pair or required config.
        document, _ = train_sequence_document(tmp_path, monkeypatch)
        reference = next(
            item for item in document["inputs"] if item["name"] == "step_00000002_target"
        )
        if mutation == "checksum":
            reference["sha256"] = "a" * 64
        elif mutation == "format":
            reference["contract_id"] = "wrong-format"
        elif mutation == "shape":
            records = read_tensor_pack(
                (tmp_path / reference["path"]).read_bytes(),
                reference["sha256"],
                FORWARD_RESOURCE_BUDGET,
            ).records
            reference["path"] = "last-target.tpk"
            replace_payload(
                tmp_path,
                reference,
                encode(
                    (replace(records[0], shape=(records[0].element_count,)),),
                    FORWARD_RESOURCE_BUDGET,
                ),
            )
        elif mutation == "loss":
            document["configuration"]["workload_configuration"]["loss_identity"] = None
        else:
            document["configuration"]["optimizer_configuration"] = None
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", forbid_train_execution)
        # When: complete input authentication precedes the first optimizer transaction.
        result = execute_train_document(tmp_path, document)
        # Then: no private earlier step can hide the last pair's invalid declared material.
        assert_failed_train(tmp_path, document, result, 4 if mutation == "checksum" else 2)
        assert result.error is not None
        assert (
            result.error.message
            == {
                "checksum": "input artifact length or digest mismatch",
                "shape": "forward source name, shape or dtype differs from its configured role",
                "format": "input artifact declaration is invalid",
                "loss": "operation requires an explicit workload and selected loss",
                "optimizer": "train requires an explicit optimizer configuration",
            }[mutation]
        )

    def should_refuse_malformed_reset_event_without_discarding_history(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a persisted nonempty ledger and its explicitly supplied last-reset artifact.
        document, _ = train_sequence_document(tmp_path, monkeypatch)
        references = {item["name"]: item for item in document["inputs"]}
        ledger = references["neuron_reset_ledger"]
        record = json.loads((tmp_path / ledger["path"]).read_bytes())
        record["neuron_reset_generation_entries"] = [
            {"block_number": "0", "intermediate_index": "0", "neuron_reset_generation": 1}
        ]
        replace_payload(tmp_path, ledger, rfc8785.dumps(record))
        state = references["optimizer_state"]
        descriptor = json.loads((tmp_path / state["path"]).read_bytes())
        descriptor["neuron_reset_generation_ledger"] = {
            key: ledger[key] for key in ("byte_count", "sha256")
        }
        replace_payload(tmp_path, state, rfc8785.dumps(descriptor))
        event = dict(
            references["freeze_selection"], name="last_reset_event", path="last-reset.json"
        )
        replace_payload(tmp_path, event, b"{}")
        document["inputs"].append(event)
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", forbid_train_execution)
        # When: state admission authenticates the declared historical event.
        result = execute_train_document(tmp_path, document)
        # Then: the closed codec refuses malformed bytes before any state is adopted.
        assert_failed_train(tmp_path, document, result, 4)
        assert result.error is not None
        assert result.error.message == "neuron reset event fields are incomplete or unknown"
        report = json.loads((tmp_path / "sequence/report.json").read_bytes())
        assert "reached_route" not in report["error"]
