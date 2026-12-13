"""Representation refusals translated at each engine's report-admission boundary."""

from .report_records import ReportExitCode, ReportStatus


class RecordAdmissionError(ValueError):
    """Keep the saved report-local status/code without binding an engine exception class."""

    def __init__(self, status: ReportStatus, code: ReportExitCode, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.exit_code = code


def invalid(message: str) -> RecordAdmissionError:
    """Retain the saved semantic content-join refusal, not an execution-route decision."""
    return RecordAdmissionError("usage_or_configuration_error", 2, message)


__all__ = ["RecordAdmissionError"]
