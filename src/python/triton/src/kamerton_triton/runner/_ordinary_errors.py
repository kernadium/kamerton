"""Existing protocol failure classes for the bounded ordinary-forward adapter."""

from kamerton_canonical.runner.protocol.report_records import ReportExitCode, ReportStatus
from kamerton_python_shared.runner.request_transport import RunnerRequestError


class ForwardRequestError(RunnerRequestError):
    """Carry a protocol class without inventing a capability predicate."""

    def __init__(
        self,
        status: ReportStatus,
        exit_code: ReportExitCode,
        message: str,
        reached_route: str | None = None,
        *,
        reason_code: str | None = None,
    ) -> None:
        super().__init__(status, exit_code, message, reached_route)
        self.reason_code = reason_code


def invalid(message: str) -> ForwardRequestError:
    """Refuse an invalid request value or semantic tensor inventory."""

    return ForwardRequestError("usage_or_configuration_error", 2, message)


def unsupported(route: str) -> ForwardRequestError:
    """Refuse one known but unactivated route as a failed operation."""

    return ForwardRequestError("failed", 1, f"route is not activated: {route}", route)
