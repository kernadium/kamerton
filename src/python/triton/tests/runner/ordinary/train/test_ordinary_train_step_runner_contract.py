"""Host-only report identity, typed native capture and seven-artifact atomicity evidence."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.configuration import LossIdentity, NumericDataType
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.tensorpack import read_tensor_pack
from tests.runner.ordinary.train.ordinary_train_native_test_support import (
    install_structural_boundary,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document


@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("loss", list(LossIdentity), ids=["mse", "ce"])
class WhenOrdinaryTrainingPublishesOneInitialTransaction:
    def should_capture_all_seven_artifacts_and_original_snapshot_authority(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: NumericDataType,
        loss: LossIdentity,
    ) -> None:
        # Given: current authenticated artifacts and explicit metadata-only execution/facts doubles
        document = training_document(tmp_path, dtype=dtype, loss=loss)
        install_structural_boundary(monkeypatch)

        # When: real capture, strict TensorPack read, report projection and publication execute
        report = execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: all bytes authenticate and the snapshot retains its incoming generation
        assert report.status == "success", report.error
        encoded = (tmp_path / "outputs/report.json").read_bytes()
        assert encoded == serialize_report(report)
        body = json.loads(encoded)
        assert len(body["outputs"]) == 7 and body["inputs"] == document["inputs"]
        source = {item["name"]: item for item in body["inputs"]}
        provenance = body["provenance"]
        snapshot = provenance["snapshots"][0]
        assert snapshot["target_artifact_identity"] == {
            key: value for key, value in source["target"].items() if key != "path"
        }
        before, after = (
            provenance["update_evidence"]["before"],
            provenance["update_evidence"]["after"],
        )
        assert before["update_count"] == "0" and after["update_count"] == "1"
        assert before["parameter_generation_id"] != after["parameter_generation_id"]
        assert (
            snapshot["parameter_generation_id"]
            == snapshot["parameter_fingerprint_sha256"]
            == before["parameter_generation_id"]
        )
        assert snapshot["optimizer_state_identity"] is None and snapshot["prng_identity"] is None
        for reference in body["outputs"]:
            payload = (tmp_path / reference["path"]).read_bytes()
            assert str(len(payload)) == reference["byte_count"]
            assert hashlib.sha256(payload).hexdigest() == reference["sha256"]
            if reference["name"] == "backward_output":
                records = read_tensor_pack(payload, reference["sha256"], FORWARD_RESOURCE_BUDGET)
                assert records.find("loss").element_data_type is ElementDataType.FP32
                assert records.find("input_gradient").element_data_type is ElementDataType(
                    dtype.value
                )
            if reference["name"] == "gradient_snapshot":
                records = read_tensor_pack(payload, reference["sha256"], FORWARD_RESOURCE_BUDGET)
                extents = snapshot["payload_inventory_identity"]["records"]
                assert len(extents) == len(records.records)
                for record, extent in zip(records.records, extents, strict=True):
                    start, count = (
                        int(extent["payload_offset_bytes"]),
                        int(extent["payload_byte_count"]),
                    )
                    assert payload[start : start + count] == record.payload


class WhenTrainingPublicationFails:
    @pytest.mark.parametrize(
        "link_number",
        range(1, 9),
        ids=["output1", "output2", "output3", "output4", "output5", "output6", "output7", "report"],
    )
    def should_rollback_every_owned_output_and_publish_only_failure_report(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        link_number: int,
    ) -> None:
        # Given: failure on any of seven output links or the final report link
        document = training_document(tmp_path)
        install_structural_boundary(monkeypatch)
        original = os.link
        calls = 0

        def fail_link(source: object, destination: object, **kwargs: object) -> None:
            nonlocal calls
            calls += 1
            if calls == link_number:
                raise OSError("injected create-once link failure")
            original(cast(str, source), cast(str, destination), **cast(dict[str, Any], kwargs))

        monkeypatch.setattr(os, "link", fail_link)
        # When: the selected create-once publication link fails
        report = execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: only the failure report remains, with no claimed successful update
        assert report.status == "io_or_format_error" and report.outputs == ()
        assert list((tmp_path / "outputs").iterdir()) == [tmp_path / "outputs/report.json"]
        assert json.loads(serialize_report(report))["provenance"]["update_evidence"] is None
