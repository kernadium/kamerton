"""Given/When/Then contract for the capabilities route behind its device boundary.

Only the device boundary (route-device selection, target-identity observation and the physical
snapshot query) and the producer runtime metadata (which needs the ROCm Torch provider package
this CPU host lacks) are replaced by structural doubles returning the synthetic engine snapshot
and a fixed producer; this is not device evidence. Admission, projection, create-once evidence
publication and the report are the real route.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Final, cast

import pytest
import rfc8785
import torch

from kamerton_triton._internal import capability_runtime, torch_backend
from kamerton_triton.runner._selftest_roster import build_selftest_roster_sha256
from kamerton_triton.runner.capabilities import ordinary_capabilities as capabilities_route
from tests.runner.capabilities.capability_test_support import (
    STRUCTURAL_PRODUCER,
    capabilities_request,
    install_capability_device_boundary,
    resolve_pointer,
)

_EVIDENCE_PATH: Final = "outputs/capability_evidence.json"
_REQUEST_FILE: Final = "capabilities-request.json"
_PRODUCER_ARGV: Final = [
    "kamerton-engine-python_triton",
    "capabilities",
    "--request",
    _REQUEST_FILE,
    "--report",
    "outputs/report.json",
]

type _Document = dict[str, object]


def _answer(directory: Path) -> tuple[object, _Document]:
    report = capabilities_route.execute_capabilities(
        json.dumps(capabilities_request(directory)).encode(),
        directory,
        directory / "outputs/report.json",
        request_file_name=_REQUEST_FILE,
    )
    return report, cast(_Document, json.loads((directory / "outputs/report.json").read_bytes()))


class WhenTheRouteDeviceTargetIdentityIsObserved:
    def should_publish_the_evidence_artifact_and_bind_every_row_to_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an admissible request and a device boundary that observes the synthetic device
        producers = install_capability_device_boundary(monkeypatch)

        # When: the native capabilities route answers under a distinct request file name
        _report, report = _answer(tmp_path)

        # Then: the create-once artifact backs the output reference and every evidence reference
        published = (tmp_path / _EVIDENCE_PATH).read_bytes()
        evidence = cast(_Document, json.loads(published))
        identity = (_EVIDENCE_PATH, str(len(published)), hashlib.sha256(published).hexdigest())
        assert (report["status"], report["exit_code"], report["refusal"]) == ("success", 0, None)
        (output,) = cast(list[_Document], report["outputs"])
        assert (output["path"], output["byte_count"], output["sha256"]) == identity
        result = cast(_Document, report["capabilities"])
        assert result["resident_forward_sequence"] == evidence["resident_forward_sequence"]
        assert result["selftest_fixture_roster_sha256"] == build_selftest_roster_sha256()
        rows = cast(list[_Document], result["predicate_rows"])
        proven_rows = [row for row in rows if row["predicate_value"] != "not_claimed"]
        references = [cast(_Document, row["evidence_reference"]) for row in proven_rows]
        assert {
            (item["evidence_path"], item["evidence_byte_count"], item["evidence_sha256"])
            for item in references
        } == {identity}
        assert all(item["producer_argv"] == _PRODUCER_ARGV for item in references)
        producer_identity = hashlib.sha256(rfc8785.dumps(STRUCTURAL_PRODUCER)).hexdigest()
        assert producers == [producer_identity] == [evidence["producer_identity_sha256"]]
        assert {item["producer_identity_sha256"] for item in references} == {producer_identity}
        assert [
            resolve_pointer(evidence, str(item["evidence_json_pointer"])) for item in references
        ] == [row["predicate_value"] for row in proven_rows]
        missing = [row for row in rows if row["predicate_value"] == "not_claimed"]
        assert len(missing) == 4
        assert all(row["evidence_reference"] is None and row["missing_proof"] for row in missing)


class WhenTheDeviceBoundaryFails:
    @pytest.mark.parametrize(
        "boundary",
        [
            pytest.param("select", id="anchor-allocation"),
            pytest.param("observe", id="runtime-properties"),
        ],
    )
    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(RuntimeError("TEST_ONLY:driver failure"), id="driver"),
            pytest.param(torch.OutOfMemoryError("TEST_ONLY:device OOM"), id="torch-oom"),
            pytest.param(MemoryError("TEST_ONLY:host OOM"), id="host-oom"),
            pytest.param(OSError("TEST_ONLY:runtime I/O"), id="runtime-io"),
        ],
    )
    def should_report_failure_when_the_actual_runtime_boundary_fails_unexpectedly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, failure: Exception
    ) -> None:
        # Given: The actual selection/observation function, not a substituted resident-row probe.
        select = capability_runtime.select_route_device_anchor
        observe = capability_runtime.observe_capability_runtime_device
        install_capability_device_boundary(monkeypatch)

        def fail(*_args: object, **_kwargs: object) -> object:
            raise failure

        if boundary == "select":
            monkeypatch.setattr(capability_runtime, "select_route_device_anchor", select)
            monkeypatch.setattr(torch.version, "hip", "TEST_ONLY:hip")
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            monkeypatch.setattr(torch, "empty", fail)
        else:
            monkeypatch.setattr(capability_runtime, "observe_capability_runtime_device", observe)
            monkeypatch.setattr(torch_backend, "reauthenticate_view", lambda _view: None)
            monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
            monkeypatch.setattr(
                torch_backend, "logical_tensor", lambda _view: SimpleNamespace(device="TEST_ONLY")
            )
            monkeypatch.setattr(torch.cuda, "get_device_properties", fail)
        # When: The ordinary report boundary executes the real former broad-catch sites.
        _report, report = _answer(tmp_path)
        # Then: Unexpected runtime/OOM/I/O failures are failed/1 with their cause, never refusal5.
        assert (report["status"], report["exit_code"], report["refusal"]) == ("failed", 1, None)
        assert cast(_Document, report["error"])["message"] == str(failure)
        assert cast(_Document, report["error"])["reason_code"] == (
            "allocation_failed"
            if isinstance(failure, (MemoryError, torch.OutOfMemoryError))
            else "device_probe_failed"
        )
        assert report["capabilities"] is None and report["outputs"] == []

    def should_refuse_when_the_actual_runtime_reports_no_rocm_provider(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: The actual runtime selection branch explicitly observes no HIP provider.
        select = capability_runtime.select_route_device_anchor
        install_capability_device_boundary(monkeypatch)
        monkeypatch.setattr(capability_runtime, "select_route_device_anchor", select)
        monkeypatch.setattr(torch.version, "hip", None)
        # When: The same route boundary handles this typed unavailable observation.
        _report, report = _answer(tmp_path)
        # Then: Genuine absence remains the existing target-identity refusal, not a failed probe.
        assert (report["status"], report["exit_code"], report["error"]) == (
            "capability_refused",
            5,
            None,
        )

    @pytest.mark.parametrize(
        "failure",
        (
            pytest.param(RuntimeError("resident device execution failed"), id="device-error"),
            pytest.param(MemoryError("resident allocation failed"), id="allocation-error"),
            pytest.param(ValueError("resident probe bug"), id="probe-bug"),
        ),
    )
    def should_preserve_probe_failure_when_the_route_device_was_already_observed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
    ) -> None:
        # Given: An observed device, then an unexpected failure at its resident execution probe.
        install_capability_device_boundary(monkeypatch)

        def fail(_anchor: object) -> list[dict[str, object]]:
            raise failure

        monkeypatch.setattr(capabilities_route, "resident_forward_sequence_rows", fail)
        # When: The ordinary capabilities report boundary handles the actual exception.
        _report, report = _answer(tmp_path)
        # Then: It preserves the cause as failed/1, not an unsupported/not_started property.
        assert (report["status"], report["exit_code"], report["refusal"]) == ("failed", 1, None)
        assert cast(_Document, report["error"])["message"] == str(failure)
        assert report["capabilities"] is None and report["outputs"] == []

    @pytest.mark.parametrize(
        "boundary",
        [
            pytest.param("device_selection", id="device_selection"),
            pytest.param("target_identity_observation", id="target_identity_observation"),
        ],
    )
    def should_refuse_under_the_target_identity_predicate_when_nothing_is_observed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
    ) -> None:
        # Given: a device boundary that cannot select the device or observe its target identity
        producers = install_capability_device_boundary(monkeypatch, failing_boundary=boundary)

        # When: the native capabilities route answers
        _report, report = _answer(tmp_path)

        # Then: exit 5 names the false target-identity predicate; nothing was queried or published
        refusal = cast(_Document, report["refusal"])
        assert (report["status"], report["exit_code"]) == ("capability_refused", 5)
        assert refusal["reason_code"] == "target_identity_not_observed"
        assert producers == [] and not (tmp_path / _EVIDENCE_PATH).exists()

    def should_fail_without_refusing_or_publishing_when_the_observed_query_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an observed device whose physical capability query then fails
        install_capability_device_boundary(monkeypatch, failing_boundary="snapshot_query")

        # When: the native capabilities route answers
        _report, report = _answer(tmp_path)

        # Then: a failed execution (exit 1), never a capability refusal, with no evidence artifact
        assert (report["status"], report["exit_code"], report["refusal"]) == ("failed", 1, None)
        assert report["capabilities"] is None and report["outputs"] == []
        assert not (tmp_path / _EVIDENCE_PATH).exists()
