"""Train consumes real later state and supplies ordinary state authority to its next consumer."""

import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.training import ordinary_train
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import advance_document
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import (
    assert_failed_train,
    execute_train_document,
    forbid_train_execution,
    sequence_from_step,
    train_sequence_document,
)


class WhenTrainConsumesAndProducesLaterState:
    @pytest.mark.parametrize(
        "compatible", (False, True), ids=("same-config", "compatible-learning-rate")
    )
    def should_continue_a_real_step_and_authorize_the_following_step(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        compatible: bool,
    ) -> None:
        # Given: a real preceding train-step supplies complete authenticated later state.
        _, single = train_sequence_document(tmp_path, monkeypatch)
        preceding = execute_ordinary_train_step(
            json.dumps(single).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        assert preceding.status == "success", preceding.error
        later = advance_document(tmp_path, single, preceding, "later")
        if compatible:
            later["configuration"]["optimizer_configuration"]["learning_rate"] = 0.03125
        sequence = sequence_from_step(later, count=2)
        # When: a two-step train consumes the producer and its own report feeds another train-step.
        report = ordinary_train.execute_ordinary_train(
            json.dumps(sequence).encode(), tmp_path, tmp_path / "sequence/report.json"
        )
        assert report.status == "success", report.error
        adopted = advance_document(tmp_path, sequence, report, "last")
        source = {item["name"]: item for item in adopted["inputs"]}
        final = dict(
            later,
            output_directory="last",
            inputs=[source.get(item["name"], item) for item in later["inputs"]],
            expected_outputs=[
                dict(item, path="last/" + Path(item["path"]).name)
                for item in later["expected_outputs"]
            ],
        )
        last = execute_ordinary_train_step(
            json.dumps(final).encode(), tmp_path, tmp_path / "last/report.json"
        )
        # Then: the actual counter advances 1 -> 3 -> 4 and source configuration remains historical.
        assert last.status == "success", last.error
        provenance = json.loads(serialize_report(report))["provenance"]
        assert provenance["update_evidence"]["before"]["update_count"] == "1"
        assert provenance["update_evidence"]["after"]["update_count"] == "3"
        assert (
            json.loads(serialize_report(last))["provenance"]["update_evidence"]["after"][
                "update_count"
            ]
            == "4"
        )
        descriptor = next(item for item in sequence["inputs"] if item["name"] == "optimizer_state")
        assert (
            provenance["source_state_configuration_sha256"]
            == json.loads((tmp_path / descriptor["path"]).read_bytes())["configuration_sha256"]
        )

    @pytest.mark.parametrize(
        "mutation",
        (
            "missing",
            "noncanonical",
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
            "initialization_record",
            "reset-producer",
        ),
        ids=(
            "missing-report",
            "noncanonical-report",
            "parameters",
            "descriptor",
            "state-pack",
            "ledger",
            "initialization",
            "reset-producer",
        ),
    )
    def should_never_fall_back_from_invalid_later_authority(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: actual later state with a missing or self-consistently altered producer authority.
        _, single = train_sequence_document(tmp_path, monkeypatch)
        preceding = execute_ordinary_train_step(
            json.dumps(single).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        assert preceding.status == "success", preceding.error
        sequence = sequence_from_step(advance_document(tmp_path, single, preceding, "later"))
        reference = next(
            item for item in sequence["inputs"] if item["name"] == "parameter_state_report"
        )
        producer = json.loads((tmp_path / reference["path"]).read_bytes())
        if mutation == "missing":
            sequence["inputs"].remove(reference)
        elif mutation == "noncanonical":
            replace_payload(tmp_path, reference, rfc8785.dumps(producer) + b" ")
        elif mutation == "reset-producer":
            producer["verb"] = "reset-neurons"
            replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        else:
            if mutation == "initialization_record":
                next(item for item in producer["inputs"] if item["name"] == mutation)["sha256"] = (
                    "a" * 64
                )
            else:
                next(item for item in producer["outputs"] if item["name"] == "next_" + mutation)[
                    "sha256"
                ] = "a" * 64
                producer["provenance"]["update_evidence"]["after"][mutation]["sha256"] = "a" * 64
            replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", forbid_train_execution)
        # When: all four current-state outputs and initialization lineage join before execution.
        result = execute_train_document(tmp_path, sequence)
        # Then: failure remains report-only, never graph-only adoption or a partial train.
        assert_failed_train(tmp_path, sequence, result, 4 if mutation == "noncanonical" else 2)
        assert result.error is not None
        assert result.error.message == (
            "later training state requires parameter_state_report"
            if mutation == "missing"
            else "persisted report must contain exact canonical JSON"
            if mutation == "noncanonical"
            else "reset producer requires last_reset_event"
            if mutation == "reset-producer"
            else "producer counter or initialization lineage differs from current state"
            if mutation == "initialization_record"
            else "optimizer update producer changed reset lineage"
            if mutation == "neuron_reset_ledger"
            else "producer next-state output differs from supplied current artifact"
        )

    def should_refuse_sequence_overflow_after_valid_single_update_admission(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: later-state receipt bytes adjusted consistently to two slots below UINT64_MAX.
        # This negative counter-bound fixture does not claim the historical updates were executed.
        _, single = train_sequence_document(tmp_path, monkeypatch)
        preceding = execute_ordinary_train_step(
            json.dumps(single).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        assert preceding.status == "success", preceding.error
        sequence = sequence_from_step(advance_document(tmp_path, single, preceding, "later"))
        sources = {item["name"]: item for item in sequence["inputs"]}
        count = (1 << 64) - 3
        state = sources["optimizer_state_tensorpack"]
        records = read_tensor_pack(
            (tmp_path / state["path"]).read_bytes(), state["sha256"], FORWARD_RESOURCE_BUDGET
        ).records
        replace_payload(
            tmp_path,
            state,
            encode(
                tuple(
                    replace(item, payload=struct.pack("<Q", count))
                    if item.name == "optimizer_state.update_count"
                    else item
                    for item in records
                ),
                FORWARD_RESOURCE_BUDGET,
            ),
        )
        descriptor = sources["optimizer_state"]
        value = json.loads((tmp_path / descriptor["path"]).read_bytes())
        value["state_tensorpack"] = {key: state[key] for key in ("byte_count", "sha256")}
        replace_payload(tmp_path, descriptor, rfc8785.dumps(value))
        reference = sources["parameter_state_report"]
        producer = json.loads((tmp_path / reference["path"]).read_bytes())
        update = producer["provenance"]["update_evidence"]
        update["before"]["update_count"] = str(count - 1)
        update["after"]["update_count"] = str(count)
        for role in ("optimizer_state_tensorpack", "optimizer_state"):
            producer["outputs"] = [
                dict(sources[role], name="next_" + role) if item["name"] == "next_" + role else item
                for item in producer["outputs"]
            ]
            update["after"][role] = {
                key: value for key, value in sources[role].items() if key != "path"
            }
            update["after"][role]["name"] = "next_" + role
        replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", forbid_train_execution)
        # When: three requested steps would overflow although a single next update fits.
        result = execute_train_document(tmp_path, sequence)
        # Then: the sequence-specific bound refuses before the first private step.
        assert_failed_train(tmp_path, sequence, result, 2)
        assert result.error is not None
        assert result.error.message == "update sequence would overflow UINT64 update_count"


class WhenTrainProducerTransitionsAreClosed:
    @pytest.mark.parametrize(
        "case",
        (
            ("row-type", 4, "producer inline transition fields differ"),
            ("row-unknown", 4, "producer inline transition fields differ"),
            ("row-missing", 4, "producer inline transition fields differ"),
            ("ordinal-type", 4, "producer inline transition scalar types differ"),
            ("loss-type", 4, "producer inline transition scalar types differ"),
            ("loss-inexact", 2, "producer loss must be exactly representable as finite binary32"),
            ("loss-overflow", 2, "producer loss must be exactly representable as finite binary32"),
            ("input-missing", 4, "producer artifact roles do not match its verb and steps"),
            ("input-extra", 4, "producer artifact roles do not match its verb and steps"),
            ("step-missing", 4, "producer artifact roles do not match its verb and steps"),
            ("output-extra", 4, "producer artifact roles do not match its verb and steps"),
        ),
        ids=(
            "row-type",
            "row-unknown",
            "row-missing",
            "ordinal-type",
            "loss-type",
            "loss-inexact",
            "loss-overflow",
            "input-missing",
            "input-extra",
            "step-missing",
            "output-extra",
        ),
    )
    def should_reject_malformed_inline_evidence_and_non_binary32_losses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[str, int, str]
    ) -> None:
        # Given: a real three-step producer report with exactly one rehashed evidence defect.
        document, _ = train_sequence_document(tmp_path, monkeypatch)
        produced = execute_train_document(tmp_path, document)
        assert produced.status == "success", produced.error
        later = advance_document(tmp_path, document, produced, "later")
        reference = next(
            item for item in later["inputs"] if item["name"] == "parameter_state_report"
        )
        producer = json.loads((tmp_path / reference["path"]).read_bytes())
        rows = producer["provenance"]["train_steps"]
        mutation, code, message = case
        if mutation == "row-type":
            rows[0] = None
        elif mutation == "row-unknown":
            rows[0]["unknown"] = None
        elif mutation == "row-missing":
            del rows[0]["loss"]
        elif mutation == "ordinal-type":
            rows[0]["step_ordinal"] = 0
        elif mutation.startswith("loss-"):
            rows[0]["loss"] = {"loss-type": "0", "loss-inexact": 0.1, "loss-overflow": 1e308}[
                mutation
            ]
        elif mutation == "input-missing":
            producer["inputs"] = [
                item for item in producer["inputs"] if item["name"] != "step_00000002_target"
            ]
        elif mutation == "step-missing":
            rows.pop()
        else:
            role = "outputs" if mutation == "output-extra" else "inputs"
            producer[role].append(dict(producer[role][0], name="unknown"))
        replace_payload(tmp_path, reference, rfc8785.dumps(producer))
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", forbid_train_execution)
        # When: train adopts persisted state through the producer's inline transition authority.
        result = execute_train_document(tmp_path, later)
        # Then: no malformed shape or inexact loss can become update authority.
        assert_failed_train(tmp_path, later, result, code)
        assert result.error is not None and result.error.message == message
