"""Connected optimizer updates authorize a first reset, without decoding held reset history."""

import json
import struct
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.graph import ordinary_forward
from kamerton_triton.runner.reset import reset_neurons
from kamerton_triton.runner.training import ordinary_apply_optimizer
from kamerton_triton.runner.training.ordinary_train import execute_ordinary_train
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.tensorpack import read_tensor_pack
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import (
    advance_document,
    apply_from_backward,
    graph_document,
)
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import train_sequence_document
from tests.runner.reset.reset_neurons_test_support import (
    install_structural_reset_boundary,
    reset_from_state,
)


def _later_reset(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    producer: str,
    dtype: NumericDataType,
    variant: OptimizerVariant,
) -> dict[str, Any]:
    sequence, single = train_sequence_document(directory, monkeypatch, dtype=dtype, variant=variant)
    document = sequence if producer == "train" else single
    execute = execute_ordinary_train if producer == "train" else execute_ordinary_train_step
    if producer == "apply-optimizer":
        graph = graph_document(single, verb="backward", authority=False)
        gradient = ordinary_forward.execute_ordinary_backward(
            json.dumps(graph).encode(), directory, directory / "graph/report.json"
        )
        assert gradient.status == "success", gradient.error
        document = apply_from_backward(directory, single, gradient)
        execute = ordinary_apply_optimizer.execute_ordinary_apply_optimizer
    report = execute(
        json.dumps(document).encode(),
        directory,
        directory / document["output_directory"] / "report.json",
    )
    assert report.status == "success", report.error
    install_structural_reset_boundary(monkeypatch)
    return reset_from_state(directory, advance_document(directory, document, report, "later"))


class WhenTheFirstResetFollowsAnOptimizerUpdate:
    @pytest.mark.parametrize(
        "producer", ("train-step", "train", "apply-optimizer"), ids=("step", "train", "apply")
    )
    @pytest.mark.parametrize(
        "route",
        (
            (NumericDataType.FP32, OptimizerVariant.ADAMW32),
            (NumericDataType.FP32, OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT),
            (NumericDataType.BF16, OptimizerVariant.ADAMW32),
            (NumericDataType.BF16, OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT),
        ),
        ids=("fp32-adamw", "fp32-hybrid", "bf16-adamw", "bf16-hybrid"),
    )
    @pytest.mark.parametrize(
        "compatible", (False, True), ids=("same-optimizer", "new-learning-rate")
    )
    def should_preserve_the_counter_and_join_all_five_outputs_to_real_later_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        producer: str,
        route: tuple[NumericDataType, OptimizerVariant],
        compatible: bool,
    ) -> None:
        # Given: real connected host transactions and no prior reset history.
        document = _later_reset(tmp_path, monkeypatch, producer, *route)
        if compatible:
            document["configuration"]["optimizer_configuration"]["learning_rate"] = 0.03125
        sources = {item["name"]: item for item in document["inputs"]}
        descriptor = json.loads((tmp_path / sources["optimizer_state"]["path"]).read_bytes())
        original = {
            item["path"]: (tmp_path / item["path"]).read_bytes() for item in document["inputs"]
        }
        # When: the existing native reset owner resets the selected cohort.
        report = reset_neurons.execute_reset_neurons(
            json.dumps(document).encode(), tmp_path, tmp_path / "reset/report.json"
        )
        # Then: the event binds the adopted generation and reset does not increment the counter.
        assert report.status == "success", report.error
        outputs = {item.name: item for item in report.outputs}
        assert set(outputs) == {
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
            "neuron_reset_event",
        }
        event = json.loads((tmp_path / outputs["neuron_reset_event"].path).read_bytes())
        next_descriptor = json.loads((tmp_path / outputs["next_optimizer_state"].path).read_bytes())
        reference = outputs["next_optimizer_state_tensorpack"]
        records = read_tensor_pack(
            (tmp_path / reference.path).read_bytes(), reference.sha256, FORWARD_RESOURCE_BUDGET
        )
        assert struct.unpack("<Q", records.find("optimizer_state.update_count").payload)[0] == (
            3 if producer == "train" else 1
        )
        assert event["pre_parameter_generation_id"] == descriptor["parameter_generation_id"]
        assert event["post_parameter_generation_id"] == next_descriptor["parameter_generation_id"]
        assert event["post_parameter_generation_id"] != event["pre_parameter_generation_id"]
        assert (
            event["pre_neuron_reset_generation_ledger_sha256"]
            == sources["neuron_reset_ledger"]["sha256"]
        )
        assert (
            event["post_neuron_reset_generation_ledger_sha256"]
            == outputs["next_neuron_reset_ledger"].sha256
        )
        assert (
            json.loads(serialize_report(report))["provenance"]["source_state_configuration_sha256"]
            == descriptor["configuration_sha256"]
        )
        assert all((tmp_path / path).read_bytes() == payload for path, payload in original.items())

    @pytest.mark.parametrize(
        "mutation,message",
        (
            ("missing", "later training state requires parameter_state_report"),
            ("generation", "producer generation differs from the later optimizer state"),
            ("parameters", "producer next-state output differs from supplied current artifact"),
        ),
        ids=("missing-authority", "wrong-generation", "wrong-output"),
    )
    def should_refuse_failed_later_state_joins_without_reset_publication(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, message: str
    ) -> None:
        # Given: real later state with one independently rehashed authority mismatch.
        document = _later_reset(
            tmp_path, monkeypatch, "train-step", NumericDataType.FP32, OptimizerVariant.ADAMW32
        )
        references = {item["name"]: item for item in document["inputs"]}
        reference = references["parameter_state_report"]
        if mutation == "missing":
            document["inputs"].remove(reference)
        elif mutation == "generation":
            reference = references["optimizer_state"]
            descriptor = json.loads((tmp_path / reference["path"]).read_bytes())
            descriptor["parameter_generation_id"] = "a" * 64
            replace_payload(tmp_path, reference, rfc8785.dumps(descriptor))
            producer_reference = references["parameter_state_report"]
            producer = json.loads((tmp_path / producer_reference["path"]).read_bytes())
            next(
                item for item in producer["outputs"] if item["name"] == "next_optimizer_state"
            ).update(byte_count=reference["byte_count"], sha256=reference["sha256"])
            producer["provenance"]["update_evidence"]["after"]["optimizer_state"].update(
                byte_count=reference["byte_count"], sha256=reference["sha256"]
            )
            replace_payload(tmp_path, producer_reference, rfc8785.dumps(producer))
        else:
            producer = json.loads((tmp_path / reference["path"]).read_bytes())
            next(item for item in producer["outputs"] if item["name"] == "next_parameters")[
                "sha256"
            ] = "a" * 64
            producer["provenance"]["update_evidence"]["after"]["parameters"]["sha256"] = "a" * 64
            replace_payload(tmp_path, reference, rfc8785.dumps(producer))

        def forbidden(*_args: object) -> None:
            pytest.fail("invalid later reset reached numerical work")

        monkeypatch.setattr(reset_neurons, "execute_native_reset", forbidden)
        # When: all four state identities and generation authority are joined.
        report = reset_neurons.execute_reset_neurons(
            json.dumps(document).encode(), tmp_path, tmp_path / "reset/report.json"
        )
        # Then: the exact usage refusal leaves only a failure report and no next-state artifacts.
        assert report.exit_code == 2 and report.outputs == (), report.error
        assert report.error is not None and report.error.message == message
        assert list((tmp_path / "reset").iterdir()) == [tmp_path / "reset/report.json"]

    @pytest.mark.parametrize("event_present", (False, True), ids=("missing-event", "valid-history"))
    def should_require_and_authenticate_the_first_resets_history(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event_present: bool
    ) -> None:
        # Given: a real first reset now supplies nonempty history to a second reset request.
        document = _later_reset(
            tmp_path, monkeypatch, "train-step", NumericDataType.FP32, OptimizerVariant.ADAMW32
        )
        initial = reset_neurons.execute_reset_neurons(
            json.dumps(document).encode(), tmp_path, tmp_path / "reset/report.json"
        )
        assert initial.status == "success", initial.error
        repeated = advance_document(tmp_path, document, initial, "second-reset")
        if event_present:
            event = next(
                item
                for item in json.loads(serialize_report(initial))["outputs"]
                if item["name"] == "neuron_reset_event"
            )
            repeated["inputs"].append(dict(event, name="last_reset_event"))

        def forbidden(*_args: object) -> None:
            pytest.fail("held reset history reached numerical work")

        if not event_present:
            monkeypatch.setattr(reset_neurons, "execute_native_reset", forbidden)
        # When: lineage admission sees actual prior reset history.
        report = reset_neurons.execute_reset_neurons(
            json.dumps(repeated).encode(), tmp_path, tmp_path / "second-reset/report.json"
        )
        # Then: missing event is invalid usage; authenticated history permits another reset.
        if event_present:
            assert report.status == "success" and len(report.outputs) == 5, report.error
            return
        assert report.exit_code == 2 and report.outputs == (), report.error
        assert report.error is not None
        assert (
            report.error.message
            == "last_reset_event is required exactly when reset history is nonempty"
        )
        assert list((tmp_path / "second-reset").iterdir()) == [
            tmp_path / "second-reset/report.json"
        ]
