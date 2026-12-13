"""Bounded physical reset/update/cache/optimizer/train lifecycle on the actual Triton device."""

import json
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.configuration import LossIdentity, NumericDataType, OptimizerVariant
from kamerton_triton.runner.reset.reset_neurons import execute_reset_neurons
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from kamerton_triton.runner.training.ordinary_train import execute_ordinary_train
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import (
    advance_document,
    apply_from_backward,
    cached_backward,
)
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import (
    assert_train_transitions,
    distinguish_train_pairs,
    sequence_from_step,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import complete_training_document
from tests.runner.reset.reset_history_test_support import (
    adopt_reset_training_document,
    assert_canonical_event_material,
    relocate_outputs,
)
from tests.runner.reset.reset_neurons_test_support import Q8_SCALE_WIDTH, reset_from_state

pytestmark = pytest.mark.rocm


def _trained_then_reset_document(
    tmp_path: Path, dtype: NumericDataType, variant: OptimizerVariant
) -> dict[str, Any]:
    """Produce actual device state after one training step and one reset."""

    require_gpu_anchor()
    prepared = complete_training_document(
        tmp_path,
        request_document(
            tmp_path, loss=LossIdentity.MEAN_SQUARED_ERROR, dtype=dtype, width=Q8_SCALE_WIDTH
        ),
        variant,
    )
    single = cast(dict[str, Any], prepared)
    initial = execute_ordinary_train_step(
        json.dumps(single).encode(), tmp_path, tmp_path / "outputs/report.json"
    )
    assert initial.status == "success", initial.error
    single = advance_document(tmp_path, single, initial, "updated")
    reset = reset_from_state(tmp_path, single)
    first = execute_reset_neurons(
        json.dumps(reset).encode(), tmp_path, tmp_path / "reset/report.json"
    )
    assert first.status == "success", first.error
    return adopt_reset_training_document(tmp_path, single, first, "reset", "after-reset")


@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
@pytest.mark.parametrize("variant", tuple(OptimizerVariant), ids=("adamw32", "hybrid-q8"))
def should_preserve_real_reset_history_across_the_complete_training_lifecycle(
    tmp_path: Path,
    dtype: NumericDataType,
    variant: OptimizerVariant,
) -> None:
    # Given: actual GPU training at q8 scale, followed by an authenticated first reset.
    single = _trained_then_reset_document(tmp_path, dtype, variant)
    event_reference = next(item for item in single["inputs"] if item["name"] == "last_reset_event")
    original_event = (tmp_path / event_reference["path"]).read_bytes()
    assert_canonical_event_material(single, json.loads(original_event))
    # When: cache-backed gradients authorize apply; its later state feeds train and repeated steps.
    backward = cached_backward(tmp_path, single, reset_authority=True)
    applied = apply_from_backward(tmp_path, single, backward)
    update = execute_ordinary_apply_optimizer(
        json.dumps(applied).encode(), tmp_path, tmp_path / "applied/report.json"
    )
    assert update.status == "success", update.error
    single = advance_document(
        tmp_path, dict(single, output_directory="applied"), update, "after-apply"
    )
    sequence = sequence_from_step(single)
    distinguish_train_pairs(tmp_path, sequence)
    train = execute_ordinary_train(
        json.dumps(sequence).encode(), tmp_path, tmp_path / "sequence/report.json"
    )
    assert train.status == "success", train.error
    sources = {item["name"]: item for item in sequence["inputs"]}
    transitions = []
    for ordinal in range(3):
        single["inputs"] = [
            dict(sources[f"step_{ordinal:08d}_{item['name']}"], name=item["name"])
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
        single = advance_document(tmp_path, single, report, f"continued-{ordinal}")
    # Then: all four final artifacts, all losses and generations match, without rewriting history.
    final_outputs = {item["name"]: item for item in transitions[-1]["outputs"]}
    for reference in train.outputs:
        assert (tmp_path / reference.path).read_bytes() == (
            tmp_path / final_outputs[reference.name]["path"]
        ).read_bytes()
    provenance = json.loads(serialize_report(train))["provenance"]
    assert_train_transitions(tmp_path, provenance, transitions)
    assert provenance["update_evidence"]["after"]["update_count"] == "5"
    assert (tmp_path / event_reference["path"]).read_bytes() == original_event
    repeated = relocate_outputs(reset_from_state(tmp_path, single), "second-reset")
    second = execute_reset_neurons(
        json.dumps(repeated).encode(), tmp_path, tmp_path / "second-reset/report.json"
    )
    assert second.status == "success", second.error
    event_reference = next(item for item in second.outputs if item.name == "neuron_reset_event")
    event = json.loads((tmp_path / event_reference.path).read_bytes())
    assert_canonical_event_material(single, event)
    assert event["selected_slices"][0]["neuron_reset_generation"] == 2
    assert (
        event["pre_parameter_generation_id"]
        == provenance["update_evidence"]["after"]["parameter_generation_id"]
    )
