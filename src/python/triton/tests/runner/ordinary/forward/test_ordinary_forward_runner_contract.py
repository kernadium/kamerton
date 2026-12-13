"""Host-only ordinary-forward authentication and create-once publication tests."""

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference

from kamerton_triton.configuration import LossIdentity, NumericDataType
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._transaction_identity import source_transaction_identity
from kamerton_triton.runner.graph.ordinary_forward import execute_ordinary_forward
from kamerton_triton.tensorpack import TensorRecord, read_tensor_pack
from tests.runner.ordinary.forward.ordinary_forward_test_support import (
    backward_document,
    backward_report,
    install_backward_boundary,
    install_native_boundary,
    put_artifact,
    request_document,
)


def _execute(document: dict[str, object], directory: Path) -> object:
    return execute_ordinary_forward(
        json.dumps(document).encode(), directory, directory / "outputs/report.json"
    )


@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize(
    "loss",
    [None, LossIdentity.MEAN_SQUARED_ERROR, LossIdentity.SOFTMAX_CROSS_ENTROPY],
    ids=["output_only", "mse", "softmax"],
)
class WhenOrdinaryForwardPublishesAuthenticatedNativeValues:
    def should_commit_only_output_optional_loss_and_a_matching_report(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: NumericDataType,
        loss: LossIdentity | None,
    ) -> None:
        # Given: real current request artifacts and an explicitly structural native boundary double
        document = request_document(tmp_path, loss=loss, dtype=dtype)
        calls = install_native_boundary(monkeypatch)

        # When: the ordinary route authenticates input bytes and publishes native values
        _execute(document, tmp_path)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())

        # Then: input identities survive, output packs authenticate, and optional roles stay absent
        assert report["status"] == "success" and report["exit_code"] == 0
        assert report["inputs"] == document["inputs"]
        assert report["requested_execution"] == report["resolved_execution"]
        assert report["provenance"] == {
            "snapshots": [],
            "train_steps": [],
            "selftest": None,
            "update_evidence": None,
            "source_state_configuration_sha256": None,
        }
        assert len(calls) == 1
        assert (
            calls[0].parameter_artifact.parameter_generation_id
            == calls[0].parameter_artifact.parameter_fingerprint
        )
        expected_names = {"output"} if loss is None else {"output", "loss"}
        assert {reference["name"] for reference in report["outputs"]} == expected_names
        for reference in report["outputs"]:
            payload = (tmp_path / reference["path"]).read_bytes()
            assert str(len(payload)) == reference["byte_count"]
            assert hashlib.sha256(payload).hexdigest() == reference["sha256"]
            records = read_tensor_pack(
                payload, reference["sha256"], FORWARD_RESOURCE_BUDGET
            ).records
            assert len(records) == 1 and records[0].name == reference["name"]
            expected_dtype = (
                ElementDataType.FP32
                if reference["name"] == "loss"
                else ElementDataType(dtype.value)
            )
            assert records[0].element_data_type is expected_dtype
        assert {path.name for path in (tmp_path / "outputs").iterdir()} == {
            "report.json",
            *(name + ".tpk" for name in expected_names),
        }


@pytest.mark.parametrize(
    "mutation",
    [
        "digest",
        "byte_count",
        "unbounded_byte_count",
        "input_dtype",
        "input_shape",
        "nonfinite",
        "class_range",
        "parameter_shape",
    ],
    ids=[
        "digest",
        "byte_count",
        "unbounded_byte_count",
        "input_dtype",
        "input_shape",
        "nonfinite",
        "class_range",
        "parameter_shape",
    ],
)
class WhenOrdinaryForwardAuthenticatesEveryArtifactBeforeDeviceWork:
    def should_refuse_bad_artifacts_without_reaching_native_execution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: one corrupted declaration or independently well-formed but invalid tensor inventory
        document = request_document(tmp_path, loss=LossIdentity.SOFTMAX_CROSS_ENTROPY)
        references = cast(list[dict[str, str]], document["inputs"])
        input_reference = references[1]
        expected_status = _mutate_artifact(tmp_path, references, mutation)
        assert input_reference["name"] == "input"
        calls = install_native_boundary(monkeypatch)

        # When: request artifact and semantic preflight run before device allocation
        _execute(document, tmp_path)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())

        # Then: the correct existing failure class is retained and no output or native call exists
        assert report["status"] == expected_status
        assert report["outputs"] == []
        assert calls == []
        assert {path.name for path in (tmp_path / "outputs").iterdir()} == {"report.json"}


def _mutate_artifact(directory: Path, references: list[dict[str, str]], mutation: str) -> str:
    if mutation == "unbounded_byte_count":
        references[1]["byte_count"] = "9" * 5000
        return "usage_or_configuration_error"
    if mutation in {"digest", "byte_count"}:
        references[1][mutation if mutation == "byte_count" else "sha256"] = (
            "1" if mutation == "byte_count" else "0" * 64
        )
        return "io_or_format_error"
    if mutation == "class_range":
        references[2] = put_artifact(
            directory,
            "target",
            (TensorRecord("target", ElementDataType.UINT32, (2,), struct.pack("<II", 0, 2)),),
        )
        return "usage_or_configuration_error"
    if mutation == "parameter_shape":
        payload = (directory / references[0]["path"]).read_bytes()
        records = list(
            read_tensor_pack(payload, references[0]["sha256"], FORWARD_RESOURCE_BUDGET).records
        )
        selected = next(index for index, record in enumerate(records) if len(record.shape) == 2)
        record = records[selected]
        records[selected] = TensorRecord(
            record.name, record.element_data_type, tuple(reversed(record.shape)), record.payload
        )
        references[0] = put_artifact(directory, "parameters", tuple(records))
        return "usage_or_configuration_error"
    dtype = ElementDataType.UINT32 if mutation == "input_dtype" else ElementDataType.FP32
    shape = (3, 2) if mutation == "input_shape" else (2, 3)
    value = float("nan") if mutation == "nonfinite" else 0.25
    references[1] = put_artifact(
        directory, "input", (TensorRecord("input", dtype, shape, struct.pack("<f", value) * 6),)
    )
    return "non_finite" if mutation == "nonfinite" else "usage_or_configuration_error"


@pytest.mark.parametrize(
    "role",
    ["diagnostic_capture_selection"],
    ids=["diagnostic"],
)
class WhenOrdinaryForwardReachesAnUnactivatedVariant:
    def should_report_operation_not_implemented_without_inventing_capability_evidence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
    ) -> None:
        # Given: an explicitly selected optional role outside the activated no-cache route
        document = request_document(tmp_path)
        key = "expected_outputs" if role == "activation_cache" else "inputs"
        entries = cast(list[dict[str, str]], document[key])
        selected = dict(entries[0], name=role, path=f"outputs/{role}")
        entries.append(selected)
        calls = install_native_boundary(monkeypatch)

        # When: ordinary request admission reaches that known unimplemented branch
        _execute(document, tmp_path)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())

        # Then: the failure is not success, caller-error or fabricated false capability evidence
        assert report["status"] == "failed" and report["exit_code"] == 1
        assert report["error"]["reason_code"] == "operation_not_implemented"
        assert report["error"]["reached_route"].startswith("forward.")
        assert report["refusal"] is None and report["outputs"] == []
        assert calls == []


class WhenOrdinaryForwardPublishesCreateOnce:
    def should_preserve_a_racing_destination_and_roll_back_only_its_own_link(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a second artifact destination appears after the first link is committed
        document = request_document(tmp_path, loss=LossIdentity.MEAN_SQUARED_ERROR)
        install_native_boundary(monkeypatch)
        original = os.link
        collided = False

        def link(source: Path, destination: str, *, dst_dir_fd: int, follow_symlinks: bool) -> None:
            nonlocal collided
            if destination == "loss.tpk" and not collided:
                collided = True
                (tmp_path / "outputs/loss.tpk").write_bytes(b"other owner")
                raise FileExistsError("synthetic create-once race")
            original(source, destination, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(os, "link", link)

        # When: publication refuses the collision and then commits a failure report
        _execute(document, tmp_path)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())

        # Then: the other owner's bytes survive and the private partial output is removed
        assert report["status"] == "io_or_format_error" and report["outputs"] == []
        assert (tmp_path / "outputs/loss.tpk").read_bytes() == b"other owner"
        assert not (tmp_path / "outputs/output.tpk").exists()
        assert sorted(path.name for path in (tmp_path / "outputs").iterdir()) == [
            "loss.tpk",
            "report.json",
        ]

    def should_reject_a_symlink_parent_without_writing_outside_the_output_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a declared nested output parent is a symlink to a distinct directory
        document = request_document(tmp_path)
        install_native_boundary(monkeypatch)
        external = tmp_path / "external"
        external.mkdir()
        (tmp_path / "outputs").mkdir()
        (tmp_path / "outputs/nested").symlink_to(external, target_is_directory=True)
        cast(list[dict[str, str]], document["expected_outputs"])[0]["path"] = (
            "outputs/nested/output.tpk"
        )

        # When: directory-handle publication rejects the symlink before any final artifact link
        _execute(document, tmp_path)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())

        # Then: no bytes escape the root and the report carries the I/O failure
        assert report["status"] == "io_or_format_error"
        assert list(external.iterdir()) == []

    def should_exercise_the_real_process_boundary_without_initializing_a_gpu_on_bad_input(
        self, tmp_path: Path
    ) -> None:
        # Given: a valid request envelope with a deliberately false input artifact digest
        document = request_document(tmp_path)
        cast(list[dict[str, str]], document["inputs"])[1]["sha256"] = "0" * 64
        request = tmp_path / "request.json"
        request.write_text(json.dumps(document))
        report = tmp_path / "outputs/report.json"

        # When: the actual module entry point authenticates before selecting a device
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "kamerton_triton.runner",
                "forward",
                "--request",
                str(request),
                "--report",
                str(report),
            ],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            capture_output=True,
            timeout=45,
            check=False,
        )

        # Then: exit, closed error report and silent stdout agree without a numerical substitute
        assert result.returncode == 4 and result.stdout == b""
        assert json.loads(report.read_bytes())["status"] == "io_or_format_error"


@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize(
    "loss",
    [LossIdentity.MEAN_SQUARED_ERROR, LossIdentity.SOFTMAX_CROSS_ENTROPY],
    ids=["mse", "softmax"],
)
class WhenOrdinaryBackwardPublishesAuthenticatedNativeValues:
    def should_commit_backward_records_and_a_graph_only_gradient_snapshot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: NumericDataType,
        loss: LossIdentity,
    ) -> None:
        # Given: real current backward request artifacts and a structural native boundary double
        document = backward_document(tmp_path, loss=loss, dtype=dtype)
        calls = install_backward_boundary(monkeypatch)

        # When: the ordinary route authenticates its inputs and publishes the native values
        report = backward_report(document, tmp_path)

        # Then: the source transaction and graph-only parameters bind one backward snapshot
        assert (report["status"], report["exit_code"]) == ("success", 0)
        references = {item["name"]: item for item in cast(list[dict[str, str]], report["outputs"])}
        sources = {item["name"]: item for item in cast(list[dict[str, str]], document["inputs"])}
        inputs, batch = calls[0]
        artifact = inputs.parameter_artifact
        assert (
            len(calls) == 1 and artifact.parameter_generation_id == artifact.parameter_fingerprint
        )
        assert batch == source_transaction_identity(
            RequestArtifactReference(**sources["input"]),
            RequestArtifactReference(**sources["target"]),
        )
        payload = (tmp_path / references["backward_output"]["path"]).read_bytes()
        records = read_tensor_pack(
            payload, references["backward_output"]["sha256"], FORWARD_RESOURCE_BUDGET
        )
        assert {record.name: record.element_data_type for record in records.records} == {
            "loss": ElementDataType.FP32,
            "input_gradient": ElementDataType(dtype.value),
        }
        provenance = cast(dict[str, object], report["provenance"])
        snapshot = cast(list[dict[str, object]], provenance.pop("snapshots"))[0]
        assert provenance == {
            "train_steps": [],
            "selftest": None,
            "update_evidence": None,
            "source_state_configuration_sha256": None,
        }
        assert snapshot["snapshot_identity"] == {
            "producer_verb": "backward",
            "phase": "backward",
            "type": "gradient_snapshot_v1",
            "payload_artifact_name": "gradient_snapshot",
        }
        assert snapshot["parameter_generation_id"] == artifact.parameter_fingerprint
        inventory = cast(dict[str, dict[str, str]], snapshot["payload_inventory_identity"])
        assert inventory["artifact"]["sha256"] == references["gradient_snapshot"]["sha256"]
