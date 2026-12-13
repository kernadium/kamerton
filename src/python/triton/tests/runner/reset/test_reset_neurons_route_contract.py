"""Given/When/Then contract for the live python_triton ``reset-neurons`` route on CPU.

Only device selection and device programs are structural CPU doubles
(``install_structural_reset_boundary``); admission, artifact and lineage authentication, the Triton
reset material, authentication, ledger advance, event and generation, the transaction checks and
create-once publication are the real route. Canonical is imported only as a test oracle for the
ledger bytes and the reset material digests.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Final, cast

import numpy as np
import pytest
import torch
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    advance_neuron_reset_generation_ledger,
    decode_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import reset_slice_sha256
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
)
from kamerton_canonical.runner.protocol.report_records import serialize_report
from kamerton_canonical.runner.protocol.request_records import parse_request

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.optimizer.ports import UploadedStateViewReceipt, UploadStateViewRequest
from kamerton_triton.runner.reset import (
    _reset_execution,
    _reset_inputs,
    optimizer_reset,
    reset_neurons,
)
from kamerton_triton.runner.reset.optimizer_reset_material import (
    ResetAuthorityFields,
    optimizer_reset_material_provider,
)
from kamerton_triton.runner.reset.reset_neurons import execute_reset_neurons
from tests.optimizer.reset.optimizer_reset_material_test_support import canonical_plan
from tests.optimizer.reset.optimizer_reset_test_support import FixedResetOperations
from tests.runner.ordinary.train.ordinary_train_step_test_support import configuration_for
from tests.runner.reset.reset_material_parity_test_support import (
    NONFINITE_BINARY32,
    first_row_bytes,
    with_served_bytes,
    with_tensor,
)
from tests.runner.reset.reset_neurons_test_support import (
    encoded,
    install_structural_reset_boundary,
    reset_document,
)

_OUTPUTS: Final = {
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
    "neuron_reset_event",
}
_TWO_SELECTIONS: Final = (
    b'{"selected_coordinates":[{"block_number":"0","intermediate_index":"0"},'
    b'{"block_number":"0","intermediate_index":"2"}]}'
)
_STRUCTURAL_PROCESS: Final = """
import sys
import pytest
from tests.runner.reset.reset_neurons_test_support import install_structural_reset_boundary
from kamerton_triton.runner.__main__ import main
install_structural_reset_boundary(pytest.MonkeyPatch())
raise SystemExit(main(sys.argv[1:]))
"""

type _Document = dict[str, object]


def _inputs(document: _Document, directory: Path) -> dict[str, bytes]:
    return {
        item["name"]: (directory / item["path"]).read_bytes()
        for item in cast(list[dict[str, str]], document["inputs"])
    }


def _published(directory: Path) -> tuple[_Document, dict[str, bytes]]:
    report = cast(_Document, json.loads((directory / "outputs/report.json").read_bytes()))
    outputs = {
        item["name"]: (directory / item["path"]).read_bytes()
        for item in cast(list[dict[str, str]], report["outputs"])
    }
    return report, outputs


class WhenAnInitialStateResetRunsThroughTheStructuralBoundary:
    @pytest.mark.parametrize(
        "variant",
        [
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid_q8"),
        ],
    )
    def should_publish_five_bound_artifacts_with_an_event_joined_to_both_states(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: OptimizerVariant
    ) -> None:
        # Given: one authenticated initial state and two request-local selections
        document = reset_document(tmp_path, variant=variant, selection=_TWO_SELECTIONS)
        install_structural_reset_boundary(monkeypatch)

        # When: the native reset-neurons route answers it
        report = execute_reset_neurons(
            encoded(document), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: success publishes exactly five outputs whose event joins request, inputs and outputs
        body, outputs = _published(tmp_path)
        inputs = _inputs(document, tmp_path)
        event = json.loads(outputs["neuron_reset_event"])
        next_state = json.loads(outputs["next_optimizer_state"])
        prior_state = json.loads(inputs["optimizer_state"])
        assert (report.status, report.exit_code, report.error) == ("success", 0, None)
        provenance = cast(_Document, body["provenance"])
        assert set(outputs) == _OUTPUTS and provenance["update_evidence"] is None
        assert (
            provenance["source_state_configuration_sha256"] == (prior_state["configuration_sha256"])
        )
        assert event["action_identity_sha256"] == parse_request(encoded(document)).request_sha256
        assert event["pre_parameter_generation_id"] == prior_state["parameter_generation_id"]
        assert event["post_parameter_generation_id"] == next_state["parameter_generation_id"]
        assert event["pre_neuron_reset_generation_ledger_sha256"] == (
            hashlib.sha256(inputs["neuron_reset_ledger"]).hexdigest()
        )
        assert event["post_neuron_reset_generation_ledger_sha256"] == (
            hashlib.sha256(outputs["next_neuron_reset_ledger"]).hexdigest()
        )
        assert event["policy_identity_sha256"] is None
        assert [
            (value["block_number"], value["intermediate_index"])
            for value in event["selected_slices"]
        ] == [("0", "0"), ("0", "2")]

    def should_equal_the_oracle_ledger_and_reset_material_digests(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one initial-state reset of two neurons published through the live route
        document = reset_document(tmp_path, selection=_TWO_SELECTIONS)
        install_structural_reset_boundary(monkeypatch)
        uploads: list[bytes] = []
        original = FixedResetOperations.upload_authenticated_state_view

        def recording(
            operations: FixedResetOperations, request: UploadStateViewRequest
        ) -> UploadedStateViewReceipt:
            uploads.append(request.payload)
            return original(operations, request)

        monkeypatch.setattr(FixedResetOperations, "upload_authenticated_state_view", recording)

        # When: the route runs and the canonical oracles derive the same ledger and digests
        execute_reset_neurons(encoded(document), tmp_path, tmp_path / "outputs/report.json")
        _body, outputs = _published(tmp_path)
        plan = canonical_plan(configuration_for(document))
        prior = decode_neuron_reset_generation_ledger(
            plan, _inputs(document, tmp_path)["neuron_reset_ledger"]
        )
        expected_ledger = encode_neuron_reset_generation_ledger(
            plan, advance_neuron_reset_generation_ledger(plan, prior, ((0, 0), (0, 2)))
        )
        event = json.loads(outputs["neuron_reset_event"])

        # Then: the published ledger equals the oracle and every slice digest binds its upload
        assert outputs["next_neuron_reset_ledger"] == expected_ledger
        names = [
            f"blocks.00000000.{role}.weight"
            for role in ("up_projection", "gate_projection", "down_projection")
        ]
        oracle_digests = [
            reset_slice_sha256(name, np.frombuffer(payload, dtype="<f4"))
            for payload, name in zip(uploads, names * 2, strict=True)
        ]
        assert [
            value["reset_slice_sha256"][role]
            for value in event["selected_slices"]
            for role in ("up_projection_row", "gate_projection_row", "down_projection_column")
        ] == oracle_digests


class WhenTheProcessEntryAnswersTheSameReset:
    def should_publish_byte_identical_reports_through_process_and_native_entries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: byte-identical request directories and the same structural device boundary
        process_directory, native_directory = tmp_path / "process", tmp_path / "native"
        process_directory.mkdir()
        native_directory.mkdir()
        document = reset_document(process_directory)
        assert reset_document(native_directory) == document
        (process_directory / "request.json").write_bytes(encoded(document))

        # When: one runs through the process entry, one through the language-native route
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                _STRUCTURAL_PROCESS,
                "reset-neurons",
                "--request",
                str(process_directory / "request.json"),
                "--report",
                str(process_directory / "outputs/report.json"),
            ],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            capture_output=True,
            timeout=120,
            check=False,
        )
        install_structural_reset_boundary(monkeypatch)
        native = execute_reset_neurons(
            encoded(document), native_directory, native_directory / "outputs/report.json"
        )

        # Then: exit 0 with silent streams and identical report and artifact bytes
        assert (completed.returncode, completed.stdout, completed.stderr) == (0, b"", b"")
        process_report, process_outputs = _published(process_directory)
        native_report, native_outputs = _published(native_directory)
        assert serialize_report(native) == (process_directory / "outputs/report.json").read_bytes()
        assert process_outputs == native_outputs and process_report == native_report

    def should_publish_only_the_failed_report_when_no_device_is_visible(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid reset and a process that sees no device, plus a native runtime without HIP
        process_directory, native_directory = tmp_path / "process", tmp_path / "native"
        process_directory.mkdir()
        native_directory.mkdir()
        document = reset_document(process_directory)
        assert reset_document(native_directory) == document
        (process_directory / "request.json").write_bytes(encoded(document))
        hidden = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
        monkeypatch.setattr(torch.version, "hip", None)

        # When: both entries answer after complete authentication reaches device selection
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "kamerton_triton.runner",
                "reset-neurons",
                "--request",
                str(process_directory / "request.json"),
                "--report",
                str(process_directory / "outputs/report.json"),
            ],
            env={**os.environ, **hidden, "PYTHONPATH": os.pathsep.join(sys.path)},
            capture_output=True,
            timeout=120,
            check=False,
        )
        native = execute_reset_neurons(
            encoded(document), native_directory, native_directory / "outputs/report.json"
        )

        # Then: a failed execution (exit 1) with byte-identical reports and no reset artifact
        assert (completed.returncode, completed.stdout, completed.stderr) == (1, b"", b"")
        assert (native.status, native.exit_code, native.outputs) == ("failed", 1, ())
        assert serialize_report(native) == (process_directory / "outputs/report.json").read_bytes()
        assert [path.name for path in (process_directory / "outputs").iterdir()] == ["report.json"]


class WhenADeviceProgramFailsMidReset:
    def should_publish_no_reset_artifact_and_a_failed_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the structural boundary whose third reset program fails after earlier ones ran
        document = reset_document(tmp_path, selection=_TWO_SELECTIONS)
        install_structural_reset_boundary(monkeypatch)
        monkeypatch.setattr(
            optimizer_reset,
            "TorchOptimizerResetDeviceOperations",
            lambda: FixedResetOperations(fail_on_program=3),
        )

        # When: the route runs the reset transaction
        report = execute_reset_neurons(
            encoded(document), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the failure is reported and none of the five next-state artifacts was published
        assert report.status != "success" and report.outputs == ()
        assert [path.name for path in (tmp_path / "outputs").iterdir()] == ["report.json"]

    def should_refuse_to_publish_when_the_native_event_digest_differs_from_its_bytes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a native reset whose returned event digest no longer names its event bytes
        document = reset_document(tmp_path)
        install_structural_reset_boundary(monkeypatch)
        original = _reset_execution.execute_native_reset

        def tampered(*arguments: object) -> object:
            native = original(*arguments)  # type: ignore[arg-type]  # negative control: spy
            forged = replace(native.result, event_sha256="0" * 64)
            return replace(native, result=forged)

        monkeypatch.setattr(reset_neurons, "execute_native_reset", tampered)

        # When: the route checks the native transaction before publication
        report = execute_reset_neurons(
            encoded(document), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the transaction check fails the request and no reset artifact is published
        assert (report.status, report.exit_code, report.outputs) == ("failed", 1, ())
        assert [path.name for path in (tmp_path / "outputs").iterdir()] == ["report.json"]


class WhenTheResetPrngLawDiffersFromTheMaterialConsumer:
    def should_refuse_the_semantic_mismatch_before_publishing_reset_outputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a native reset request bound to a different source-owned reset law.
        document = reset_document(tmp_path)
        install_structural_reset_boundary(monkeypatch)
        monkeypatch.setattr(
            _reset_inputs,
            "optimizer_reset_prng_semantics_id",
            lambda: "unrecognized_reset_v1",
        )

        # When: the route admits and authenticates the otherwise valid reset
        report = execute_reset_neurons(
            encoded(document), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the existing artifact class refuses the mismatch and publishes no reset outputs.
        assert report.error is not None
        assert (report.status, report.exit_code) == ("io_or_format_error", 4)
        assert "PRNG" in report.error.message
        assert report.outputs == ()


class WhenTheProviderReturnsNonFiniteMaterial:
    def should_fail_non_finite_and_publish_only_the_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an injected provider double whose first up row carries +infinity, digest matched
        document = reset_document(tmp_path)
        install_structural_reset_boundary(monkeypatch)
        genuine = optimizer_reset_material_provider

        class NonFiniteProvider:
            def __init__(self, *, authority: ResetAuthorityFields) -> None:
                self._provider = genuine(authority=authority)

            def materialize_reset_material(
                self, request: OptimizerResetMaterialRequest
            ) -> OptimizerResetMaterialResult:
                result = self._provider.materialize_reset_material(request)
                served = first_row_bytes(result)[:-4] + NONFINITE_BINARY32
                forged = with_served_bytes(result, served)
                return with_tensor(
                    forged,
                    "up_projection_row",
                    payload_sha256=hashlib.sha256(served).hexdigest(),
                )

        monkeypatch.setattr(optimizer_reset, "optimizer_reset_material_provider", NonFiniteProvider)

        # When: the live route authenticates the provider result before any placement
        report = execute_reset_neurons(
            encoded(document), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: PROTOCOL-001 exit_3 (non-finite), no refusal claim, only the report exists
        assert (report.status, report.exit_code, report.refusal) == ("non_finite", 3, None)
        assert report.outputs == ()
        assert [path.name for path in (tmp_path / "outputs").iterdir()] == ["report.json"]
