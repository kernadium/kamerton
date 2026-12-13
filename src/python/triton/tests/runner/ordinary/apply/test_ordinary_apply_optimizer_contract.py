"""Authenticated reset-free apply uses resident optimizer owners, never graph recomputation."""

import json
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.report_records import deserialize_report, serialize_report

from kamerton_triton import engine
from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.optimizer.program_ports import AdvanceCohortProductsRequest
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.training import optimizer_step
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from kamerton_triton.tensorpack import read_tensor_pack
from tests.optimizer.state.optimizer_state_test_support import FixedOptimizerProgramOperations
from tests.runner.ordinary.apply.ordinary_apply_test_support import (
    apply_document,
    later_document,
    replace_payload,
)


class WhenApplyingAuthenticatedGradients:
    @pytest.mark.parametrize(
        "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=("fp32", "bf16")
    )
    @pytest.mark.parametrize("variant", list(OptimizerVariant), ids=("adamw32", "hybrid"))
    def should_publish_one_native_update(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: NumericDataType,
        variant: OptimizerVariant,
    ) -> None:
        # Given: a complete initial state and real producer report with structural program receipts
        document = apply_document(tmp_path, monkeypatch, dtype=dtype, variant=variant)

        def forbidden_graph(*_args: object, **_kwargs: object) -> object:
            pytest.fail("isolated apply must not regenerate gradients or run the graph")

        for name in ("forward", "backward", "predict"):
            monkeypatch.setattr(engine, name, forbidden_graph)
        # When: the ordinary route loads the native owners and invokes the resident optimizer
        report = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: all four next-state artifacts and exactly one transition are published
        assert report.status == "success", report.error
        body = json.loads(serialize_report(report))
        update = body["provenance"]["update_evidence"]
        assert update["before"]["update_count"] == "0"
        assert update["after"]["update_count"] == "1"
        assert (
            update["before"]["parameter_generation_id"]
            != update["after"]["parameter_generation_id"]
        )
        assert len(report.outputs) == 4
        assert body["provenance"]["snapshots"] == []
        expected = deserialize_report((tmp_path / "outputs/report.json").read_bytes())
        expected_outputs = {item.name: item for item in expected.outputs}
        for reference in report.outputs:
            assert (tmp_path / reference.path).read_bytes() == (
                tmp_path / expected_outputs[reference.name].path
            ).read_bytes()
        expected_provenance = json.loads(serialize_report(expected))["provenance"]
        assert update == expected_provenance["update_evidence"]
        assert (report.exit_code, report.error, report.refusal) == (0, None, None)

    @pytest.mark.parametrize("variant", list(OptimizerVariant), ids=("adamw32", "hybrid"))
    @pytest.mark.parametrize(
        "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=("fp32", "bf16")
    )
    @pytest.mark.parametrize(
        "selection", ["active", "partial", "all"], ids=("active", "partial", "all")
    )
    def should_resume_later_generation_and_bind_freeze_to_age_program(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        variant: OptimizerVariant,
        dtype: NumericDataType,
        selection: str,
    ) -> None:
        # Given: an initial update with actual native state ownership and selected cohorts
        document = apply_document(tmp_path, monkeypatch, variant=variant, dtype=dtype)
        state = next(
            item for item in document["inputs"] if item["name"] == "optimizer_state_tensorpack"
        )
        records = read_tensor_pack(
            (tmp_path / state["path"]).read_bytes(), state["sha256"], FORWARD_RESOURCE_BUDGET
        )
        count = records.find("optimizer_state.first_beta_product").element_count
        frozen = (
            [] if selection == "active" else [0] if selection == "partial" else list(range(count))
        )
        programs = FixedOptimizerProgramOperations()
        monkeypatch.setattr(optimizer_step, "TorchOptimizerStepDeviceOperations", lambda: programs)
        freeze = next(item for item in document["inputs"] if item["name"] == "freeze_selection")
        replace_payload(
            tmp_path,
            freeze,
            rfc8785.dumps({"frozen_cohort_ordinals": [str(item) for item in frozen]}),
        )
        preceding = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        assert preceding.status == "success", preceding.error
        before = json.loads(serialize_report(preceding))
        # When: a structurally authenticated later gradient targets the emitted state generation
        document = later_document(tmp_path, document, before)
        second = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "continued/report.json"
        )
        # Then: the counter advances from its persisted value, not the initial-only constant
        assert second.status == "success", second.error
        after = json.loads(serialize_report(second))
        update = after["provenance"]["update_evidence"]
        assert update["before"]["update_count"] == "1"
        assert update["after"]["update_count"] == "2"
        assert (
            update["after"]["parameter_generation_id"]
            != update["before"]["parameter_generation_id"]
        )
        assert (
            update["before"]["parameter_generation_id"]
            == before["provenance"]["update_evidence"]["after"]["parameter_generation_id"]
        )
        age_updates = [
            item for item in programs.requests if type(item) is AdvanceCohortProductsRequest
        ]
        assert len(age_updates) == 2
        assert all(
            item.cohort_activity.bits == bytes(int(index not in frozen) for index in range(count))
            for item in age_updates
        )
