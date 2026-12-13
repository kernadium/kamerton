"""Adversarial request and terminal publication checks for the bounded forward adapter."""

import json
import os
from pathlib import Path
from typing import cast

import pytest

from kamerton_triton.configuration import LossIdentity, OptimizerVariant
from kamerton_triton.runner import _ordinary_execution
from kamerton_triton.runner.graph.ordinary_forward import execute_ordinary_forward
from tests.optimizer.state.optimizer_state_test_support import optimizer_configuration
from tests.runner.ordinary.forward.ordinary_forward_test_support import (
    backward_document,
    backward_report,
    install_backward_boundary,
    install_native_boundary,
    request_document,
)


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate_input",
        "unknown_input",
        "unexpected_loss",
        "execution_mismatch",
        "mode_mismatch",
        "old_seed",
        "escape",
        "report_alias",
        "wrong_contract",
    ],
    ids=[
        "duplicate_input",
        "unknown_input",
        "unexpected_loss",
        "execution_mismatch",
        "mode_mismatch",
        "old_seed",
        "escape",
        "report_alias",
        "wrong_contract",
    ],
)
class WhenOrdinaryForwardRejectsNonCurrentRequests:
    def should_report_usage_without_reaching_device_work(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: a current request has one invalid schema, identity, role or output path
        document = request_document(tmp_path)
        _mutate(document, mutation)
        calls = install_native_boundary(monkeypatch)

        # When: the normal process composition admits its explicit request and declarations
        report = execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the current report names a caller error and no artifact or native result exists
        assert report.status == "usage_or_configuration_error" and report.exit_code == 2
        assert report.outputs == () and calls == []
        assert {path.name for path in (tmp_path / "outputs").iterdir()} == {"report.json"}


def _mutate(document: dict[str, object], mutation: str) -> None:
    inputs = cast(list[dict[str, str]], document["inputs"])
    outputs = cast(list[dict[str, str]], document["expected_outputs"])
    if mutation == "duplicate_input":
        inputs.append(dict(inputs[0]))
    elif mutation == "unknown_input":
        inputs[1]["name"] = "unknown"
    elif mutation == "unexpected_loss":
        outputs.append(dict(outputs[0], name="loss", path="outputs/loss.tpk"))
    elif mutation == "execution_mismatch":
        cast(dict[str, str], document["requested_execution"])["configuration_id"] = "different"
    elif mutation == "mode_mismatch":
        configuration = cast(dict[str, object], document["configuration"])
        cast(dict[str, object], configuration["execution_configuration"])["execution_mode"] = (
            "performance"
        )
    elif mutation == "old_seed":
        configuration = cast(dict[str, object], document["configuration"])
        cast(dict[str, object], configuration["model_configuration"])["parameter_seed"] = "123"
    elif mutation == "escape":
        outputs[0]["path"] = "outputs/../outside.tpk"
    elif mutation == "report_alias":
        outputs[0]["path"] = "outputs/report.json"
    else:
        inputs[0]["contract_id"] = "kamerton:tensorpack:9.0"


class WhenOrdinaryForwardFailsAtReportCommit:
    def should_remove_a_link_when_the_next_stage_identity_read_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a filesystem identity failure after the first final artifact link succeeds
        document = request_document(tmp_path, loss=LossIdentity.MEAN_SQUARED_ERROR)
        install_native_boundary(monkeypatch)
        original_link, original_stat = os.link, Path.stat
        first_linked = False
        failed = False

        def link(source: Path, destination: str, *, dst_dir_fd: int, follow_symlinks: bool) -> None:
            nonlocal first_linked
            original_link(
                source, destination, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks
            )
            if destination == "output.tpk":
                first_linked = True

        def stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            nonlocal failed
            if first_linked and not failed and path.parent.name.startswith(".forward-"):
                failed = True
                raise OSError("synthetic staged identity failure after first link")
            return original_stat(path, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(os, "link", link)
        monkeypatch.setattr(Path, "stat", stat)

        # When: report-last publication encounters the identity-read failure and rolls back
        report = execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the successful first link was already owned and no partial artifact survives
        assert first_linked and failed and report.status == "io_or_format_error"
        assert report.outputs == ()
        assert {path.name for path in (tmp_path / "outputs").iterdir()} == {"report.json"}

    def should_roll_back_all_private_artifacts_and_publish_only_the_failure_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the first report link fails after both verified artifact links succeeded
        document = request_document(tmp_path, loss=LossIdentity.MEAN_SQUARED_ERROR)
        install_native_boundary(monkeypatch)
        original = os.link
        failed = False
        order: list[str] = []

        def link(source: Path, destination: str, *, dst_dir_fd: int, follow_symlinks: bool) -> None:
            nonlocal failed
            order.append(destination)
            if destination == "report.json" and not failed:
                failed = True
                assert (tmp_path / "outputs/output.tpk").is_file()
                assert (tmp_path / "outputs/loss.tpk").is_file()
                raise OSError("synthetic report commit failure")
            original(source, destination, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(os, "link", link)

        # When: create-once report-last publication fails and its failure report is committed
        report = execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: success artifacts were never adopted and no private or final partial pack survives
        assert report.status == "io_or_format_error" and report.outputs == ()
        assert order == ["output.tpk", "loss.tpk", "report.json", "report.json"]
        assert {path.name for path in (tmp_path / "outputs").iterdir()} == {"report.json"}

    def should_never_replace_an_existing_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a caller's report destination already contains unrelated evidence
        document = request_document(tmp_path)
        install_native_boundary(monkeypatch)
        report_path = tmp_path / "outputs/report.json"
        report_path.parent.mkdir()
        report_path.write_bytes(b"existing report")

        # When: both the success and failure report would collide with those immutable bytes
        with pytest.raises(FileExistsError):
            execute_ordinary_forward(json.dumps(document).encode(), tmp_path, report_path)

        # Then: the prior report is untouched and no new success artifact is published
        assert report_path.read_bytes() == b"existing report"
        assert not (tmp_path / "outputs/output.tpk").exists()


class WhenOrdinaryForwardCarriesAnUnusedOptimizerSection:
    def should_validate_it_without_requiring_optimizer_artifacts_or_execution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a current forward configuration retains a valid optional optimizer section
        document = request_document(tmp_path)
        training = json.loads(optimizer_configuration(OptimizerVariant.ADAMW32).serialize())
        configuration = cast(dict[str, object], document["configuration"])
        configuration["optimizer_configuration"] = training["optimizer_configuration"]
        calls = install_native_boundary(monkeypatch)

        # When: ordinary forward authenticates only its own declared artifacts and native output
        report = execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: the unused section does not invent optimizer state, execution or provenance
        assert report.status == "success" and len(calls) == 1
        assert {reference.name for reference in report.outputs} == {"output"}
        persisted = json.loads((tmp_path / "outputs/report.json").read_bytes())
        assert persisted["provenance"]["source_state_configuration_sha256"] is None


@pytest.mark.parametrize("extent", ["parameters", "graph"], ids=["parameters", "graph"])
class WhenOrdinaryForwardExceedsImplementationBounds:
    def should_reject_the_plan_before_artifact_reads_or_device_work(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extent: str
    ) -> None:
        # Given: an excessive record count or a workload inconsistent with its tiny sources
        document = request_document(tmp_path)
        configuration = cast(dict[str, object], document["configuration"])
        if extent == "parameters":
            cast(dict[str, object], configuration["model_configuration"])["block_count"] = (
                100_000_000
            )
        else:
            cast(dict[str, object], configuration["workload_configuration"])["batch_size"] = 1 << 24
        calls = install_native_boundary(monkeypatch)

        def unexpected_read(*_args: object) -> bytes:
            raise AssertionError("oversized plan reached an artifact read")

        monkeypatch.setattr(_ordinary_execution, "read_artifact", unexpected_read)

        # When: admission bounds descriptors and graph tensors before reading input artifacts
        report = execute_ordinary_forward(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: no descriptor expansion, native allocation or output publication occurs
        expected_status = (
            "usage_or_configuration_error" if extent == "parameters" else "io_or_format_error"
        )
        assert report.status == expected_status and report.outputs == ()
        assert "resource budget" in str(report.error) and calls == []


@pytest.mark.parametrize(
    ("role", "route"),
    [
        pytest.param(
            "diagnostic_capture_selection",
            "backward.diagnostic_capture",
            id="diagnostic_capture_selection",
        ),
        pytest.param("diagnostic_capture", "backward.diagnostic_capture", id="diagnostic_capture"),
    ],
)
class WhenOrdinaryBackwardReachesAnUnactivatedRole:
    def should_report_operation_not_implemented_naming_the_backward_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, route: str
    ) -> None:
        # Given: a graph-only backward request that also names one unactivated optional role
        document = backward_document(tmp_path)
        key = "expected_outputs" if role == "diagnostic_capture" else "inputs"
        entries = cast(list[dict[str, str]], document[key])
        entries.append(dict(entries[0], name=role, path=f"outputs/{role}"))
        calls = install_backward_boundary(monkeypatch)

        # When: backward admission reaches that known but unactivated sub-route
        report = backward_report(document, tmp_path)

        # Then: a failed operation_not_implemented report naming the route, and no native work
        error = cast(dict[str, str], report["error"])
        assert (report["status"], report["exit_code"]) == ("failed", 1)
        assert (error["reason_code"], error["reached_route"]) == (
            "operation_not_implemented",
            route,
        )
        assert report["outputs"] == [] and calls == []


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing_target", id="missing_target"),
        pytest.param("missing_gradient_snapshot", id="missing_gradient_snapshot"),
        pytest.param("extra_output", id="extra_output"),
        pytest.param("no_configured_loss", id="no_configured_loss"),
    ],
)
class WhenOrdinaryBackwardRejectsItsClosedRoles:
    def should_report_usage_without_reaching_native_backward(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: a backward request whose roles or configured loss break the closed role set
        document = backward_document(tmp_path)
        inputs = cast(list[dict[str, str]], document["inputs"])
        outputs = cast(list[dict[str, str]], document["expected_outputs"])
        configuration = cast(dict[str, dict[str, object]], document["configuration"])
        if mutation == "missing_target":
            inputs.pop()
        elif mutation == "missing_gradient_snapshot":
            outputs.pop()
        elif mutation == "extra_output":
            outputs.append(dict(outputs[0], name="output", path="outputs/output.tpk"))
        else:
            configuration["workload_configuration"]["loss_identity"] = None
        calls = install_backward_boundary(monkeypatch)

        # When: backward admission checks its roles before any artifact read
        report = backward_report(document, tmp_path)

        # Then: a caller error with no artifact and no native execution
        assert (report["status"], report["exit_code"]) == ("usage_or_configuration_error", 2)
        assert report["outputs"] == [] and calls == []
