"""One Python-family session loop; preparation, mathematics and publication stay engine-owned."""

import hashlib
import json
import sys
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from typing import BinaryIO, Protocol

import rfc8785
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestParseError,
    parse_request,
)

from ..graph.forward_sequence import MAXIMUM_SESSION_FORWARD_COUNT
from ..source_identity import authenticate_session_source
from ..training.train_sequence import MAXIMUM_SESSION_TRAIN_STEPS, has_train_sequence_control
from .artifact_formats import PROTOCOL_CONTRACT
from .report_projection import _ReportPublication
from .request_transport import BoundedFileRefusals, read_bounded_regular_file
from .session_channels import capture_session_channels
from .session_wire import SessionCommand, SessionError, SessionOpen, read_frame, write_frame

_ADMISSION_ERROR_EXIT_CODE = 2
_SESSION_COMMAND_ARGUMENT_COUNT = 4


def parse_session_request(
    opening: SessionOpen, verb: str, invalid_request: Callable[[str], Exception]
) -> ParsedRequest:
    """Parse the actual received ordinary request, then join its admitted session verb."""
    request = parse_request(opening.request_bytes)
    if request.verb != verb or verb not in ("forward", "train"):
        raise invalid_request("session command differs from the ordinary request verb")
    if verb == "forward" and not 1 <= opening.work_limit <= MAXIMUM_SESSION_FORWARD_COUNT:
        raise invalid_request("forward session maximum exceeds its safety bound")
    if (
        verb == "train"
        and has_train_sequence_control(request)
        and not 1 <= opening.work_limit <= MAXIMUM_SESSION_TRAIN_STEPS
    ):
        raise invalid_request("train session maximum exceeds its safety bound")
    return request


def authenticated_session_source(
    repository_root: Callable[[], Path], engine: str, roots: tuple[str, ...], directory: Path
) -> dict[str, object]:
    """Retain full source-carrier authentication and its existing transport error taxonomy."""
    try:
        return authenticate_session_source(repository_root(), engine, roots, directory)
    except (OSError, ValueError, RuntimeError) as error:
        raise SessionError(str(error), 4) from error


class PreparedSession(Protocol):
    """An ordinary loaded operation; RUN never reloads or republishes its state."""

    @property
    def allow_partial_finish(self) -> bool: ...

    @property
    def work_limit(self) -> int: ...

    @property
    def completed_work(self) -> int: ...

    @property
    def source_binding(self) -> dict[str, object]: ...

    def run(self, count: int) -> None: ...

    def finish(self) -> dict[str, object]: ...

    def close(self) -> None: ...


class NativePrepared[Output](Protocol):
    @property
    def work_limit(self) -> int: ...

    @property
    def completed_work(self) -> int: ...

    def run(self, count: int) -> None: ...

    def finish(self) -> Output: ...

    def close(self) -> None: ...


class NativePreparedSession[Output](NativePrepared[Output], Protocol):
    """An explicitly admitted forward or cyclic train session supporting positive-prefix FINISH."""

    def finish_session(self) -> Output: ...


@dataclass(frozen=True, slots=True)
class SessionContext:
    """Bind authenticated session source and report paths once across forward and train."""

    source_binding: dict[str, object]
    source: Callable[[], dict[str, object]]
    _: KW_ONLY
    report_path: Path
    directory: Path

    def bind[Output](
        self,
        operation: NativePrepared[Output],
        publish: Callable[[Output], object],
        *,
        finalize: Callable[[], Output] | None,
        allow_partial_finish: bool,
    ) -> BoundSession[Output]:
        return BoundSession(
            operation,
            self.source_binding,
            self.source,
            publish,
            self.report_path,
            self.directory,
            finalize=finalize,
            allow_partial_finish=allow_partial_finish,
        )

    def bind_forward[Output](
        self,
        operation: NativePreparedSession[Output],
        publish: Callable[[Output], object],
    ) -> BoundSession[Output]:
        return self.bind(
            operation,
            publish,
            finalize=operation.finish_session,
            allow_partial_finish=True,
        )

    def bind_training[Output](
        self,
        operation: NativePreparedSession[Output],
        publish: Callable[[Output], object],
        *,
        cyclic: bool,
    ) -> BoundSession[Output]:
        return self.bind(
            operation,
            publish,
            finalize=operation.finish_session if cyclic else None,
            allow_partial_finish=cyclic,
        )


@dataclass(frozen=True, slots=True)
class BoundSession[Output]:
    """Bind an engine's ordinary prepared owner to its own source and final publisher."""

    operation: NativePrepared[Output]
    source_binding: dict[str, object]
    source: Callable[[], dict[str, object]]
    publish: Callable[[Output], object]
    report_path: Path
    directory: Path
    finalize: Callable[[], Output] | None = None
    allow_partial_finish: bool = False

    @property
    def work_limit(self) -> int:
        return self.operation.work_limit

    @property
    def completed_work(self) -> int:
        return self.operation.completed_work

    def run(self, count: int) -> None:
        self.operation.run(count)

    def finish(self) -> dict[str, object]:
        output = self.operation.finish() if self.finalize is None else self.finalize()
        if self.source() != self.source_binding:
            raise SessionError("session source changed before final publication", 4)
        self.publish(output)
        return committed_report_reference(self.report_path, self.directory)

    def close(self) -> None:
        self.operation.close()


class SessionControl:
    """One nonce, ordered prefix and poisoned outstanding work after any failed execution."""

    def __init__(self, opening: SessionOpen, *, allow_partial_finish: bool = False) -> None:
        self._opening = opening
        self._allow_partial_finish = allow_partial_finish
        self._sequence = 0
        self._completed = 0
        self._outstanding = 0
        self._terminal = False

    def response(self, kind: str, fields: dict[str, object]) -> dict[str, object]:
        return {
            **fields,
            "kind": kind,
            "sequence": self._sequence,
            "session_id": self._opening.session_id,
        }

    def accept(self, command: SessionCommand) -> None:
        if self._terminal or self._outstanding or command.sequence != self._sequence + 1:
            raise SessionError("session is terminal, has outstanding work or received a replay")
        if command.kind == "run":
            if not 1 <= command.count <= self._opening.work_limit - self._completed:
                raise SessionError("RUN exceeds the remaining authenticated work")
            self._outstanding = command.count
        elif command.kind == "finish":
            minimum = 1 if self._allow_partial_finish else self._opening.work_limit
            if not minimum <= self._completed <= self._opening.work_limit:
                message = (
                    "FINISH requires a positive completed prefix within the session limit"
                    if self._allow_partial_finish
                    else "FINISH requires the complete authenticated prefix"
                )
                raise SessionError(message)
            self._terminal = True
        self._sequence = command.sequence

    def completed(self, actual: int) -> dict[str, object]:
        if (
            not self._outstanding
            or type(actual) is not int
            or actual != self._completed + self._outstanding
        ):
            raise SessionError("engine completion differs from the requested prefix", 4)
        count = self._outstanding
        self._completed = actual
        self._outstanding = 0
        return self.response("completed", {"completed_work": count, "completed_total_work": actual})


def _ready(opening: SessionOpen, prepared: PreparedSession, outgoing: BinaryIO) -> SessionControl:
    if (
        type(prepared.work_limit) is not int
        or type(prepared.completed_work) is not int
        or prepared.work_limit != opening.work_limit
        or prepared.completed_work != 0
    ):
        raise SessionError("prepared operation differs from OPEN work")
    control = SessionControl(opening, allow_partial_finish=prepared.allow_partial_finish)
    write_frame(
        outgoing,
        control.response(
            "ready",
            {
                "initial_request_sha256": hashlib.sha256(opening.request_bytes).hexdigest(),
                "source_binding": prepared.source_binding,
                "session_work_limit": opening.work_limit,
            },
        ),
    )
    return control


def serve_session(
    incoming: BinaryIO,
    outgoing: BinaryIO,
    prepare: Callable[[SessionOpen], PreparedSession],
    failure: Callable[[SessionOpen, Exception], int] | None = None,
) -> int:
    """Serve one ordinary request; device completion precedes ACK, report commit precedes FINISHED.

    The native preparer authenticates the source binding, verb, configuration and ordinary
    work limit before returning. Its failure publisher retains the ordinary report taxonomy.
    No control can replace inputs, weights, route or source within this loaded lifetime.
    """
    opening = SessionOpen.parse(read_frame(incoming))
    prepared: PreparedSession | None = None
    committed = False
    try:
        prepared = prepare(opening)
        control = _ready(opening, prepared, outgoing)
        while True:
            command = SessionCommand.parse(read_frame(incoming))
            control.accept(command)
            if command.kind == "run":
                prepared.run(command.count)
                response = control.completed(prepared.completed_work)
            elif command.kind == "empty":
                response = control.response("empty", {})
            else:
                if incoming.read(1):
                    raise SessionError("session input continues after FINISH")
                report = prepared.finish()
                committed = True
                write_frame(
                    outgoing,
                    control.response(
                        "finished",
                        {"completed_total_work": prepared.completed_work, "report": report},
                    ),
                )
                return 0
            write_frame(outgoing, response)
    except Exception as error:
        if failure is not None and not committed:
            return failure(opening, error)
        raise
    finally:
        if prepared is not None:
            prepared.close()


@dataclass(frozen=True, slots=True)
class SessionFailurePolicy[Failure]:
    """Bind one engine's ordinary publication, session-error mapping, classifier and report."""

    open_publication: Callable[[str, Path, Path], _ReportPublication]
    admission_error: Callable[[str], Failure]
    format_error: Callable[[str], Failure]
    classify_error: Callable[[ParsedRequest, Exception], Failure]
    build_report: Callable[[ParsedRequest, Failure], EngineReport]

    def publish(
        self, opening: SessionOpen, directory: Path, report_path: Path, error: Exception
    ) -> int:
        try:
            request = parse_request(opening.request_bytes)
        except RequestParseError as malformed:
            return 4 if malformed.failure_class == "io_or_format_error" else 2
        publication = self.open_publication(request.output_directory, directory, report_path)
        if isinstance(error, SessionError):
            failure = (
                self.admission_error(str(error))
                if error.exit_code == _ADMISSION_ERROR_EXIT_CODE
                else self.format_error(str(error))
            )
        else:
            failure = self.classify_error(request, error)
        report = self.build_report(request, failure)
        publication.publish({}, serialize_report(report))
        return report.exit_code


def is_session_command(arguments: list[str]) -> bool:
    return len(arguments) == _SESSION_COMMAND_ARGUMENT_COUNT and arguments[1:3] == [
        "--session",
        "--report",
    ]


def run_session_command(
    arguments: list[str],
    prepare: Callable[[SessionOpen, Path, Path], PreparedSession],
    failure: Callable[[SessionOpen, Path, Path, Exception], int],
) -> int:
    """Capture pipes before engine preparation; engines retain verb/route and report policy."""
    if not is_session_command(arguments):
        return 2
    directory, report_path = Path.cwd(), Path(arguments[3]).absolute()
    try:
        with capture_session_channels() as (incoming, outgoing):
            return serve_session(
                incoming,
                outgoing,
                lambda opening: prepare(opening, directory, report_path),
                lambda opening, error: failure(opening, directory, report_path, error),
            )
    except SessionError as error:
        sys.stderr.write(str(error) + "\n")
        return error.exit_code
    except (OSError, ValueError) as error:
        sys.stderr.write(str(error) + "\n")
        return 4


def committed_report_reference(report_path: Path, directory: Path) -> dict[str, object]:
    """Authenticate the actual report-last commit, not a reference to intended output bytes."""
    path = report_path.absolute()
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise SessionError("session report has a linked path", 4)
    relative = path.relative_to(directory.absolute())
    if any(part in (".", "..") for part in relative.parts):
        raise SessionError("session report path is not request-relative", 4)
    # Contract: ordinary protocol report/request byte ceiling.
    payload = read_bounded_regular_file(
        path,
        16 * 1024 * 1024,
        refusals=BoundedFileRefusals(
            not_regular=lambda: SessionError("session report is not a regular file", 4),
            stat_too_large=lambda: SessionError(
                "session requires its actual canonical success report", 4
            ),
            read_too_large=lambda: SessionError(
                "session requires its actual canonical success report", 4
            ),
        ),
    )
    document = json.loads(payload)
    if (
        type(document) is not dict
        or document.get("status") != "success"
        or rfc8785.dumps(document) != payload
    ):
        raise SessionError("session requires its actual canonical success report", 4)
    return {
        "name": "report",
        "contract_id": PROTOCOL_CONTRACT,
        "media_type": "application/json",
        "path": relative.as_posix(),
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
