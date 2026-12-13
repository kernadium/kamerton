"""Prepared physical train-versus-repeated-step parity; no host numerical substitute."""

import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.training.ordinary_train import execute_ordinary_train
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.tensorpack import read_tensor_pack
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import advance_document
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import (
    assert_train_transitions,
    distinguish_train_pairs,
    sequence_from_step,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document

pytestmark = pytest.mark.rocm


@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
@pytest.mark.parametrize("variant", tuple(OptimizerVariant), ids=("adamw32", "hybrid"))
@pytest.mark.parametrize("frozen", (False, True), ids=("active", "all-frozen"))
class WhenPhysicalTrainComposesOrdinarySteps:
    def should_preserve_exact_state_and_frozen_bits_across_three_transactions(
        self,
        tmp_path: Path,
        dtype: NumericDataType,
        variant: OptimizerVariant,
        frozen: bool,
    ) -> None:
        # Given: real device execution and distinct per-step inputs/targets surviving BF16 rounding.
        require_gpu_anchor()
        single = cast(dict[str, Any], training_document(tmp_path, dtype=dtype, variant=variant))
        source = {item["name"]: item for item in single["inputs"]}
        reference = source["optimizer_state_tensorpack"]
        initial = read_tensor_pack(
            (tmp_path / reference["path"]).read_bytes(),
            reference["sha256"],
            FORWARD_RESOURCE_BUDGET,
        )
        if frozen:
            count = initial.find("optimizer_state.first_beta_product").element_count
            replace_payload(
                tmp_path,
                source["freeze_selection"],
                rfc8785.dumps({"frozen_cohort_ordinals": [str(index) for index in range(count)]}),
            )
        sequence = sequence_from_step(single)
        distinguish_train_pairs(tmp_path, sequence)
        pairs = {item["name"]: item for item in sequence["inputs"]}
        # When: one private train and three ordinary train-step calls use the real native owners.
        actual = execute_ordinary_train(
            json.dumps(sequence).encode(), tmp_path, tmp_path / "sequence/report.json"
        )
        assert actual.status == "success", actual.error
        transitions = []
        for ordinal in range(3):
            single["inputs"] = [
                dict(pairs[f"step_{ordinal:08d}_{item['name']}"], name=item["name"])
                if item["name"] in ("input", "target")
                else item
                for item in single["inputs"]
            ]
            expected = execute_ordinary_train_step(
                json.dumps(single).encode(),
                tmp_path,
                tmp_path / single["output_directory"] / "report.json",
            )
            assert expected.status == "success", expected.error
            transitions.append(json.loads(serialize_report(expected)))
            single = advance_document(tmp_path, single, expected, f"step-{ordinal + 1}")
        # Then: final payloads agree; all-frozen arithmetic changes only the diagnostic count.
        assert_train_transitions(
            tmp_path, json.loads(serialize_report(actual))["provenance"], transitions
        )
        outputs = {item.name: item for item in expected.outputs}
        for item in actual.outputs:
            assert (tmp_path / item.path).read_bytes() == (
                tmp_path / outputs[item.name].path
            ).read_bytes()
        if frozen:
            assert (tmp_path / outputs["next_parameters"].path).read_bytes() == (
                tmp_path / source["parameters"]["path"]
            ).read_bytes()
            final_reference = outputs["next_optimizer_state_tensorpack"]
            final = read_tensor_pack(
                (tmp_path / final_reference.path).read_bytes(),
                final_reference.sha256,
                FORWARD_RESOURCE_BUDGET,
            )
            for record in initial.records:
                if record.name != "optimizer_state.update_count":
                    assert final.find(record.name).payload == record.payload
