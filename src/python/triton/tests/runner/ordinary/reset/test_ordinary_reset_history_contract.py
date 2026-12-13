"""Connected reset-history lifecycle with immutable event evidence and native host receipts."""

import json
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner.graph.ordinary_forward import (
    execute_ordinary_backward,
    execute_ordinary_forward,
)
from kamerton_triton.runner.reset.reset_neurons import execute_reset_neurons
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from kamerton_triton.runner.training.ordinary_train import execute_ordinary_train
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import (
    advance_document,
    apply_from_backward,
    cached_backward,
    graph_document,
)
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import sequence_from_step
from tests.runner.reset.reset_history_test_support import (
    adopt_reset_training_document,
    assert_canonical_event_material,
    relocate_outputs,
    reset_training_document,
)
from tests.runner.reset.reset_neurons_test_support import reset_from_state


class WhenOrdinaryConsumersReceiveAnActualResetPublication:
    def should_consume_reset_generation_through_existing_cache_and_gradient_reports(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a real reset and a compatible target optimizer configuration.
        document, _ = reset_training_document(tmp_path, monkeypatch)
        document["configuration"]["optimizer_configuration"]["learning_rate"] = 0.03125
        # When: forward cache feeds backward, whose snapshot is apply's sole generation authority.
        backward = cached_backward(tmp_path, document, reset_authority=True)
        applied = apply_from_backward(tmp_path, document, backward)
        report = execute_ordinary_apply_optimizer(
            json.dumps(applied).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: no second producer report or ambient historical artifact is needed by apply.
        assert report.status == "success", report.error
        assert "parameter_state_report" not in {item["name"] for item in applied["inputs"]}

    @pytest.mark.parametrize(
        "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
    )
    @pytest.mark.parametrize("variant", tuple(OptimizerVariant), ids=("adamw", "hybrid"))
    @pytest.mark.parametrize(
        "verb",
        ("train-step", "train", "apply-optimizer", "forward", "backward", "reset-neurons"),
        ids=("train-step", "train", "apply-optimizer", "forward", "backward", "reset-neurons"),
    )
    def should_authenticate_the_event_before_consuming_real_post_reset_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: NumericDataType,
        variant: OptimizerVariant,
        verb: str,
    ) -> None:
        # Given: real reset output and event bytes, including reset at update_count zero.
        document, reset_report = reset_training_document(
            tmp_path, monkeypatch, dtype=dtype, variant=variant
        )
        event_reference = next(
            item for item in document["inputs"] if item["name"] == "last_reset_event"
        )
        event_bytes = (tmp_path / event_reference["path"]).read_bytes()
        event = json.loads(event_bytes)
        assert_canonical_event_material(document, event)
        if verb in ("forward", "backward", "apply-optimizer"):
            graph = graph_document(document, verb="backward" if verb == "apply-optimizer" else verb)
            graph["inputs"].append(event_reference)
            execute = execute_ordinary_forward if verb == "forward" else execute_ordinary_backward
            report = execute(json.dumps(graph).encode(), tmp_path, tmp_path / "graph/report.json")
            assert report.status == "success", report.error
            snapshots = json.loads(serialize_report(report))["provenance"]["snapshots"]
            assert all(
                item["parameter_generation_id"] == event["post_parameter_generation_id"]
                for item in snapshots
            )
            if verb == "apply-optimizer":
                applied = apply_from_backward(tmp_path, document, report)
                report = execute_ordinary_apply_optimizer(
                    json.dumps(applied).encode(), tmp_path, tmp_path / "applied/report.json"
                )
        elif verb == "reset-neurons":
            repeated = relocate_outputs(reset_from_state(tmp_path, document), "second-reset")
            report = execute_reset_neurons(
                json.dumps(repeated).encode(), tmp_path, tmp_path / "second-reset/report.json"
            )
        else:
            execute = (
                execute_ordinary_train_step if verb == "train-step" else execute_ordinary_train
            )
            request = document if verb == "train-step" else sequence_from_step(document)
            report = execute(
                json.dumps(request).encode(),
                tmp_path,
                tmp_path / request["output_directory"] / "report.json",
            )
        # When: the selected ordinary consumer joins its existing report/state authority.
        # Then: execution succeeds without modifying historical event bytes or replaying a reset.
        assert report.status == "success", report.error
        assert (tmp_path / event_reference["path"]).read_bytes() == event_bytes
        assert reset_report.status == "success"
        provenance = json.loads(serialize_report(report))["provenance"]
        if verb in ("train-step", "train", "apply-optimizer"):
            update = provenance["update_evidence"]
            assert (
                update["before"]["parameter_generation_id"] == event["post_parameter_generation_id"]
            )
            assert (
                update["after"]["parameter_generation_id"] != event["post_parameter_generation_id"]
            )
            assert (
                update["before"]["neuron_reset_ledger"]["sha256"]
                == update["after"]["neuron_reset_ledger"]["sha256"]
            )

    @pytest.mark.parametrize(
        "same_coordinate", (True, False), ids=("same-coordinate", "new-coordinate")
    )
    def should_keep_the_historical_event_through_multiple_updates_and_a_second_reset(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        same_coordinate: bool,
    ) -> None:
        # Given: one authentic reset followed by two ordinary optimizer updates.
        document, _ = reset_training_document(tmp_path, monkeypatch)
        event_reference = next(
            item for item in document["inputs"] if item["name"] == "last_reset_event"
        )
        old_event = (tmp_path / event_reference["path"]).read_bytes()
        for ordinal in range(2):
            report = execute_ordinary_train_step(
                json.dumps(document).encode(),
                tmp_path,
                tmp_path / document["output_directory"] / "report.json",
            )
            assert report.status == "success", report.error
            document = advance_document(tmp_path, document, report, f"later-{ordinal}")
        # When: a second reset consumes the later update report, not the old reset generation.
        repeated = relocate_outputs(reset_from_state(tmp_path, document), "second-reset")
        if not same_coordinate:
            selection = next(
                item for item in repeated["inputs"] if item["name"] == "reset_selection"
            )
            selection["path"] = "second-selection.json"
            replace_payload(
                tmp_path,
                selection,
                rfc8785.dumps(
                    {"selected_coordinates": [{"block_number": "0", "intermediate_index": "0"}]}
                ),
            )
        report = execute_reset_neurons(
            json.dumps(repeated).encode(), tmp_path, tmp_path / "second-reset/report.json"
        )
        # Then: the selected generation advances exactly once; the old evidence stays immutable.
        assert report.status == "success", report.error
        output = next(item for item in report.outputs if item.name == "neuron_reset_event")
        event = json.loads((tmp_path / output.path).read_bytes())
        assert_canonical_event_material(document, event)
        assert event["selected_slices"][0]["neuron_reset_generation"] == (
            2 if same_coordinate else 1
        )
        assert (
            event["pre_parameter_generation_id"]
            != json.loads(old_event)["post_parameter_generation_id"]
        )
        assert (tmp_path / event_reference["path"]).read_bytes() == old_event
        current = adopt_reset_training_document(
            tmp_path, document, report, "second-reset", "after-second-reset"
        )
        result = execute_ordinary_train_step(
            json.dumps(current).encode(), tmp_path, tmp_path / "after-second-reset/report.json"
        )
        assert result.status == "success", result.error
