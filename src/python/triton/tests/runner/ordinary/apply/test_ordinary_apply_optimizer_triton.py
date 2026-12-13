"""Physical apply/backward versus whole-step parity, prepared without host numerical stand-ins."""

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.graph.ordinary_forward import execute_ordinary_backward
from kamerton_triton.runner.training._apply_admission import APPLY_OUTPUT_FORMATS
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.tensorpack import read_tensor_pack
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document

pytestmark = pytest.mark.rocm


def _assert_publication(
    directory: Path,
    document: dict[str, Any],
    actual: EngineReport,
    expected: EngineReport,
    *,
    frozen: bool,
) -> None:
    assert actual.status == "success", actual.error
    assert expected.status == "success", expected.error
    assert actual.exit_code == expected.exit_code == 0
    assert actual.error == expected.error is None
    assert actual.refusal == expected.refusal is None
    assert actual.requested_execution == expected.requested_execution
    assert actual.resolved_execution == expected.resolved_execution
    actual_outputs = {item.name: item for item in actual.outputs}
    expected_outputs = {item.name: item for item in expected.outputs}
    for name in APPLY_OUTPUT_FORMATS:
        assert (directory / actual_outputs[name].path).read_bytes() == (
            directory / expected_outputs[name].path
        ).read_bytes()
    actual_provenance = json.loads(serialize_report(actual))["provenance"]
    expected_provenance = json.loads(serialize_report(expected))["provenance"]
    for field in ("update_evidence", "source_state_configuration_sha256"):
        assert actual_provenance[field] == expected_provenance[field]
    if frozen:
        source = {item["name"]: item for item in document["inputs"]}
        assert (directory / actual_outputs["next_parameters"].path).read_bytes() == (
            directory / source["parameters"]["path"]
        ).read_bytes()
        original = source["optimizer_state_tensorpack"]
        state_records = read_tensor_pack(
            (directory / original["path"]).read_bytes(), original["sha256"], FORWARD_RESOURCE_BUDGET
        )
        reference = actual_outputs["next_optimizer_state_tensorpack"]
        records = read_tensor_pack(
            (directory / reference.path).read_bytes(), reference.sha256, FORWARD_RESOURCE_BUDGET
        )
        for item in state_records.records:
            if item.name != "optimizer_state.update_count":
                assert records.find(item.name).payload == item.payload


@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=("fp32", "bf16")
)
@pytest.mark.parametrize("variant", list(OptimizerVariant), ids=("adamw32", "hybrid"))
@pytest.mark.parametrize("frozen", [False, True], ids=["active", "all-frozen"])
class WhenPhysicalApplyConsumesBackwardGradients:
    def should_match_whole_step_bytes_and_preserve_all_frozen_state(
        self,
        tmp_path: Path,
        dtype: NumericDataType,
        variant: OptimizerVariant,
        frozen: bool,
    ) -> None:
        # Given: identical complete initial state, and a real physical ordinary backward producer
        require_gpu_anchor()
        document = cast(dict[str, Any], training_document(tmp_path, dtype=dtype, variant=variant))
        source = {item["name"]: item for item in document["inputs"]}
        state_payload = (tmp_path / source["optimizer_state_tensorpack"]["path"]).read_bytes()
        state_records = read_tensor_pack(
            state_payload, source["optimizer_state_tensorpack"]["sha256"], FORWARD_RESOURCE_BUDGET
        )
        if frozen:
            count = state_records.find("optimizer_state.first_beta_product").element_count
            replace_payload(
                tmp_path,
                source["freeze_selection"],
                rfc8785.dumps({"frozen_cohort_ordinals": [str(index) for index in range(count)]}),
            )
        backward = dict(
            document,
            verb="backward",
            output_directory="backward",
            inputs=[source[name] for name in ("parameters", "input", "target")],
            expected_outputs=[
                dict(item, path=item["path"].replace("outputs/", "backward/"))
                for item in document["expected_outputs"]
                if item["name"] in ("backward_output", "gradient_snapshot")
            ],
        )
        producer = execute_ordinary_backward(
            json.dumps(backward).encode(), tmp_path, tmp_path / "backward/report.json"
        )
        assert producer.status == "success", producer.error
        body = json.loads(serialize_report(producer))
        gradient = next(item for item in body["outputs"] if item["name"] == "gradient_snapshot")
        report_payload = (tmp_path / "backward/report.json").read_bytes()
        report_reference = {
            "name": "gradient_snapshot_report",
            "path": "backward/report.json",
            "contract_id": producer.contract_id,
            "media_type": "application/json",
            "byte_count": str(len(report_payload)),
            "sha256": hashlib.sha256(report_payload).hexdigest(),
        }
        apply = dict(
            document,
            verb="apply-optimizer",
            output_directory="applied",
            inputs=[item for item in document["inputs"] if item["name"] not in ("input", "target")]
            + [gradient, report_reference],
            expected_outputs=[
                {
                    "name": name,
                    "contract_id": contract,
                    "media_type": media,
                    "path": f"applied/{name}." + ("tpk" if "tensorpack" in contract else "json"),
                }
                for name, (contract, media) in APPLY_OUTPUT_FORMATS.items()
            ],
        )
        # When: isolated apply and whole-step independently execute their native optimizer path
        actual = execute_ordinary_apply_optimizer(
            json.dumps(apply).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        expected = execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: final state, transaction generation and projected report evidence agree.
        _assert_publication(tmp_path, document, actual, expected, frozen=frozen)
