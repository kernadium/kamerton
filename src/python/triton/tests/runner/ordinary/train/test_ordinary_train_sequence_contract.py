"""Ordinary train composes exactly the same native transactions as repeated train-step."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton import engine, optimizer
from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.optimizer.program_ports import AdvanceCohortProductsRequest
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.training import _train_sequence_execution, optimizer_step
from kamerton_triton.runner.training._train_execution import execute_resident_training
from kamerton_triton.runner.training.ordinary_train import execute_ordinary_train
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.tensorpack import read_tensor_pack
from tests.optimizer.state.optimizer_state_test_support import FixedOptimizerProgramOperations
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import advance_document
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import (
    assert_train_transitions,
    distinguish_train_pairs,
    sequence_from_step,
    train_sequence_document,
)
from tests.runner.reset.reset_history_test_support import reset_training_document


def _prepared_training_documents(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: tuple[NumericDataType, OptimizerVariant],
    frozen: bool,
    history: bool,
) -> tuple[dict[str, Any], dict[str, Any], FixedOptimizerProgramOperations]:
    dtype, variant = route
    if history:
        single, _ = reset_training_document(directory, monkeypatch, dtype=dtype, variant=variant)
        document = sequence_from_step(single)
    else:
        document, single = train_sequence_document(
            directory, monkeypatch, dtype=dtype, variant=variant
        )
    distinguish_train_pairs(directory, document)
    programs = FixedOptimizerProgramOperations()
    monkeypatch.setattr(optimizer_step, "TorchOptimizerStepDeviceOperations", lambda: programs)
    if frozen:
        state = next(
            item for item in document["inputs"] if item["name"] == "optimizer_state_tensorpack"
        )
        records = read_tensor_pack(
            (directory / state["path"]).read_bytes(), state["sha256"], FORWARD_RESOURCE_BUDGET
        )
        count = records.find("optimizer_state.first_beta_product").element_count
        freeze = next(item for item in document["inputs"] if item["name"] == "freeze_selection")
        replace_payload(
            directory,
            freeze,
            rfc8785.dumps({"frozen_cohort_ordinals": [str(index) for index in range(count)]}),
        )
        next(item for item in single["inputs"] if item["name"] == "freeze_selection").update(freeze)
    document["inputs"].reverse()
    return document, single, programs


@pytest.mark.parametrize(
    "route",
    tuple(
        (dtype, variant)
        for dtype in (NumericDataType.FP32, NumericDataType.BF16)
        for variant in OptimizerVariant
    ),
    ids=("fp32-adamw", "fp32-hybrid", "bf16-adamw", "bf16-hybrid"),
)
@pytest.mark.parametrize("frozen", (False, True), ids=("active", "all-frozen"))
@pytest.mark.parametrize("history", (False, True), ids=("initial", "after-reset"))
class WhenOrdinaryTrainRepeatsNativeSteps:
    def should_publish_the_identical_final_state_and_exact_inline_transition(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        route: tuple[NumericDataType, OptimizerVariant],
        frozen: bool,
        history: bool,
    ) -> None:
        # Given: distinct step input bytes, with deliberately reversed physical role order.
        document, single, programs = _prepared_training_documents(
            tmp_path, monkeypatch, route, frozen, history
        )
        # When: train runs privately and train-step publishes the same transactions separately.
        with (
            patch.object(engine, "load_state", wraps=engine.load_state) as parameter_upload,
            patch.object(
                optimizer,
                "load_state",
                wraps=optimizer.load_state,
            ) as state_upload,
            patch.object(
                engine,
                "capture_state",
                wraps=engine.capture_state,
            ) as parameter_capture,
            patch.object(
                optimizer,
                "dump_state",
                wraps=optimizer.dump_state,
            ) as state_capture,
            patch.object(
                _train_sequence_execution,
                "execute_resident_training",
                wraps=execute_resident_training,
            ) as resident_step,
        ):
            train = execute_ordinary_train(
                json.dumps(document).encode(), tmp_path, tmp_path / "sequence/report.json"
            )
        assert train.status == "success", train.error
        assert parameter_upload.call_count == state_upload.call_count == 1
        assert parameter_capture.call_count == state_capture.call_count == 1
        assert resident_step.call_count == 3
        residents = [call.args[2] for call in resident_step.call_args_list]
        assert all(resident.device is residents[0].device for resident in residents)
        assert [
            resident.state.optimizer_state.cohort_ages.update_count for resident in residents
        ] == [0, 1, 2]
        transitions = []
        source = {item["name"]: item for item in document["inputs"]}
        for ordinal in range(3):
            single["inputs"] = [
                dict(source[f"step_{ordinal:08d}_{item['name']}"], name=item["name"])
                if item["name"] in ("input", "target")
                else item
                for item in single["inputs"]
            ]
            report = execute_ordinary_train_step(
                json.dumps(single).encode(),
                tmp_path,
                tmp_path / single["output_directory"] / "report.json",
            )
            assert report.status == "success", report.error
            transitions.append(json.loads(serialize_report(report)))
            single = advance_document(tmp_path, single, report, f"step-{ordinal + 1}")
        # Then: all four final artifacts and actual stored losses agree, including all-frozen ages.
        final_outputs = {item["name"]: item for item in transitions[-1]["outputs"]}
        for reference in train.outputs:
            assert (tmp_path / reference.path).read_bytes() == (
                tmp_path / final_outputs[reference.name]["path"]
            ).read_bytes()
        provenance = json.loads(serialize_report(train))["provenance"]
        assert provenance["snapshots"] == []
        assert provenance["update_evidence"]["after"]["update_count"] == "3"
        assert_train_transitions(tmp_path, provenance, transitions)
        ages = [item for item in programs.requests if type(item) is AdvanceCohortProductsRequest]
        assert len(ages) == 6
        assert all(
            all(value == int(not frozen) for value in item.cohort_activity.bits) for item in ages
        )
