"""Ordinary initialization rejects bad envelopes, corrupted artifacts and partial state."""

import json
from pathlib import Path
from typing import cast

import pytest

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.engine import ParameterInitializationError, ParameterInitializationErrorCode
from kamerton_triton.runner import __main__ as process_entry
from kamerton_triton.runner import ordinary_init
from kamerton_triton.runner.ordinary_init import execute_ordinary_init
from tests.runner.ordinary.init.ordinary_init_test_support import (
    init_document,
    install_init_host_boundary,
)


class WhenInitDoesNotAdmitTheRequest:
    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("workload", id="workload-forbidden"),
            pytest.param("input_role", id="golden-not-authority"),
            pytest.param("output_role", id="missing-output"),
            pytest.param("duplicate_output", id="duplicate-output"),
            pytest.param("output_alias", id="aliased-output"),
            pytest.param("output_escape", id="escaping-output"),
            pytest.param("output_format", id="wrong-output-format"),
        ],
    )
    def should_refuse_before_device_selection(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: a malformed init declaration and a device selector that must not run
        document = init_document(tmp_path)
        configuration = cast(dict[str, object], document["configuration"])
        inputs = cast(list[dict[str, str]], document["inputs"])
        outputs = cast(list[dict[str, str]], document["expected_outputs"])
        if mutation == "workload":
            configuration["workload_configuration"] = {"batch_size": 1, "loss_identity": None}
        elif mutation == "input_role":
            inputs[0]["name"] = "case_manifest"
        elif mutation == "output_role":
            outputs.pop()
        elif mutation == "duplicate_output":
            outputs[1] = dict(outputs[0])
        elif mutation == "output_alias":
            outputs[1]["path"] = outputs[0]["path"]
        elif mutation == "output_escape":
            outputs[0]["path"] = "outside.bin"
        else:
            outputs[0]["media_type"] = "application/json"
        calls: list[bool] = []
        monkeypatch.setattr(
            "kamerton_triton.runner._init_execution.forward_runtime.create_device_anchor",
            lambda: calls.append(True),
        )

        # When: the current ordinary init route admits the request
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: caller errors never reach native allocation or publish partial output
        assert report.exit_code == 2 and not report.outputs and not calls

    def should_route_init_to_its_native_decoder_from_the_process_entry(
        self,
        tmp_path: Path,
    ) -> None:
        # Given: a malformed seed leaf and an otherwise valid ordinary init envelope
        document = init_document(tmp_path, seed_payload=b"{}")
        request_path = tmp_path / "request.json"
        request_path.write_bytes(json.dumps(document).encode())

        # When: the process entry dispatches init
        status = process_entry.main(
            [
                "init",
                "--request",
                str(request_path),
                "--report",
                str(tmp_path / "outputs/report.json"),
            ]
        )

        # Then: init's format refusal replaces the former unimplemented-verb response
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())
        assert status == 4 and report["status"] == "io_or_format_error"
        assert report["error"]["reason_code"] != "operation_not_implemented"


class WhenInitArtifactOrStorageFails:
    def should_classify_nonfinite_initializer_failure_without_publishing_parameters(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an admitted request whose native initializer signals a nonfinite result
        document = init_document(tmp_path)

        def nonfinite(*_arguments: object) -> dict[str, bytes]:
            raise ParameterInitializationError(
                ParameterInitializationErrorCode.NONFINITE_VALUE, "injected nonfinite initializer"
            )

        monkeypatch.setattr(ordinary_init, "execute_native_initialization", nonfinite)

        # When: ordinary init classifies the native failure
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: nonfinite remains exit three and has no successful artifacts
        assert report.exit_code == 3 and not report.outputs

    def should_reject_corrupt_seed_bytes_before_allocating(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a seed artifact changed after its request identity was bound
        document = init_document(tmp_path)
        (tmp_path / "seed.json").write_bytes(b'{"parameter_seed":"0x0000000000000001"}')
        operations = install_init_host_boundary(monkeypatch)

        # When: init authenticates its input
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: corruption is exit four, with no allocations or output claims
        assert report.exit_code == 4 and not report.outputs and not operations.requests

    def should_preserve_existing_output_when_create_once_collides(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an existing user-owned output at a declared destination
        document = init_document(tmp_path)
        install_init_host_boundary(monkeypatch)
        (tmp_path / "outputs").mkdir()
        existing = tmp_path / "outputs/initial_parameters.bin"
        existing.write_bytes(b"preserve me")

        # When: successful private initialization reaches create-once publication
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the existing bytes survive and no other initialized artifact is published
        assert report.exit_code == 4 and not report.outputs
        assert existing.read_bytes() == b"preserve me"
        assert {item.name for item in existing.parent.iterdir()} == {existing.name, "report.json"}

    def should_publish_no_partial_state_when_optimizer_allocation_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a native optimizer allocation failing after parameter construction
        document = init_document(tmp_path, variant=OptimizerVariant.ADAMW32)
        operations = install_init_host_boundary(monkeypatch)
        operations.fail_on_call = 2

        # When: init constructs the training branch
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: failure remains a failure, with no initialized artifacts published
        assert report.exit_code == 1 and not report.outputs
        assert len(operations.requests) == 2
        assert {item.name for item in (tmp_path / "outputs").iterdir()} == {"report.json"}
