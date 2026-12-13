"""Shared SessionFailurePolicy classification and malformed-open refusal controls."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ProtocolError,
    ReportExitCode,
    ReportStatus,
    freeze_protocol_json_object,
)
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, RequestedExecution
from kamerton_python_shared.runner import ordinary_session as family_session
from kamerton_python_shared.runner.ordinary_session import SessionFailurePolicy
from kamerton_python_shared.runner.session_wire import SessionError, SessionOpen

from tests.runner.ordinary.session_test_support import REQUEST, SESSION_ID

_EXECUTION = RequestedExecution(
    engine_id="python_triton",
    backend_id="cpu",
    provider_id="test",
    configuration_id="default",
    target_id="cpu",
    device_id="cpu",
    master_dtype="fp32",
    compute_dtype="fp32",
    accumulation_dtype="fp32",
    storage_dtype="fp32",
    materialization_permission="none",
)


def _failure_report(
    request: ParsedRequest, failure: tuple[ReportExitCode, ReportStatus, str]
) -> EngineReport:
    code, status, message = failure
    return EngineReport(
        contract_id="kamerton:engine_protocol:1.0",
        request_id=request.request_id,
        request_sha256=request.request_sha256,
        verb=request.verb,
        status=status,
        exit_code=code,
        requested_execution=request.requested_execution,
        resolved_execution=request.requested_execution,
        inputs=(),
        outputs=(),
        refusal=None,
        error=ProtocolError(reason_code=status, message=message),
        capabilities=None,
        provenance=freeze_protocol_json_object(
            {
                "snapshots": [],
                "train_steps": [],
                "selftest": None,
                "update_evidence": None,
                "source_state_configuration_sha256": None,
            }
        ),
    )


class WhenSessionFailurePolicyPublishes:
    @pytest.mark.parametrize(
        ("error", "expected"),
        (
            pytest.param(
                SessionError("bad control", 2),
                (2, "usage_or_configuration_error", "admission:bad control"),
                id="session-admission",
            ),
            pytest.param(
                SessionError("pipe closed", 4),
                (4, "io_or_format_error", "format:pipe closed"),
                id="session-format",
            ),
            pytest.param(
                RuntimeError("native boom"),
                (1, "failed", "native:forward:native boom"),
                id="native-exception",
            ),
        ),
    )
    def should_classify_and_publish_report_when_opening_request_parses(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        error: Exception,
        expected: tuple[ReportExitCode, ReportStatus, str],
    ) -> None:
        # Given: A parsed ordinary request and a SessionFailurePolicy binding engine callbacks.
        expected_code, expected_status, expected_tag = expected
        parsed = Mock(
            spec=ParsedRequest,
            output_directory="outputs",
            verb="forward",
            request_id="req-1",
            request_sha256="a" * 64,
            requested_execution=_EXECUTION,
            inputs=(),
        )
        monkeypatch.setattr(family_session, "parse_request", lambda _raw: parsed)
        published: list[tuple[dict[Path, bytes], bytes]] = []
        publication = Mock()
        publication.publish.side_effect = lambda artifacts, report: published.append(
            (dict(artifacts), report)
        )
        open_publication = Mock(return_value=publication)
        policy = SessionFailurePolicy[tuple[ReportExitCode, ReportStatus, str]](
            open_publication,
            lambda message: (2, "usage_or_configuration_error", f"admission:{message}"),
            lambda message: (4, "io_or_format_error", f"format:{message}"),
            lambda request, exc: (1, "failed", f"native:{request.verb}:{exc}"),
            _failure_report,
        )
        report_path = tmp_path / "outputs/report.json"
        # When: The policy publishes the session refusal.
        code = policy.publish(SessionOpen(REQUEST, SESSION_ID, 1), tmp_path, report_path, error)
        # Then: Publication opens once with empty artifacts and exact serialized failure report.
        assert code == expected_code
        open_publication.assert_called_once_with("outputs", tmp_path, report_path)
        assert len(published) == 1 and published[0][0] == {}
        document = json.loads(published[0][1])
        assert document["status"] == expected_status and document["exit_code"] == expected_code
        assert document["error"]["message"] == expected_tag and document["outputs"] == []

    @pytest.mark.parametrize(
        ("payload", "expected_code"),
        (
            pytest.param(b"{not-json", 4, id="malformed-json"),
            pytest.param(b"{}", 2, id="missing-required-fields"),
        ),
    )
    def should_return_parse_exit_code_without_opening_publication_when_open_request_is_invalid(
        self, tmp_path: Path, payload: bytes, expected_code: int
    ) -> None:
        # Given: Malformed or incomplete request bytes in OPEN and a strict policy.
        open_publication = Mock()
        policy = SessionFailurePolicy[str](
            open_publication,
            lambda message: message,
            lambda message: message,
            lambda _request, exc: str(exc),
            Mock(),
        )
        # When: Failure publication parses the original request bytes.
        code = policy.publish(
            SessionOpen(payload, SESSION_ID, 1),
            tmp_path,
            tmp_path / "outputs/report.json",
            SessionError("ignored"),
        )
        # Then: RequestParseError exit code is returned and no publication is opened.
        assert code == expected_code
        open_publication.assert_not_called()
