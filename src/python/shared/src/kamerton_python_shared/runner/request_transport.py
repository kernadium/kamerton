"""Ordinary request transport and error fields; native engines retain parsing/dispatch authority."""

import os
import stat
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from kamerton_canonical.runner.protocol.protocol_records import capture_engine_streams
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ReportExitCode,
    ReportStatus,
)
from kamerton_canonical.runner.protocol.request_records import RequestParseError, parse_request

_ORDINARY_ARGUMENT_COUNT = 5  # Contract: VERB --request REQUEST --report REPORT.


def _bounded_decimal_coordinate(
    value: object,
    bound: int,
    *,
    invalid_encoding: Callable[[], Exception],
    outside_model: Callable[[], Exception],
) -> int:
    """Parse a bounded canonical coordinate; callers retain both refusal stages."""

    if (
        type(value) is not str
        or not value.isascii()
        or not value.isdecimal()
        or (len(value) > 1 and value[0] == "0")
    ):
        raise invalid_encoding()
    if len(value) > len(str(bound)):
        raise outside_model()
    coordinate = int(value)
    if coordinate >= bound:
        raise outside_model()
    return coordinate


def decode_bounded_reset_coordinates(
    values: Sequence[tuple[str, str]],
    *,
    block_count: int,
    intermediate_width: int,
    usage_error: Callable[[str], Exception],
) -> tuple[tuple[int, int], ...]:
    """Parse, bound-check, and order-check decoded PROTOCOL-001 reset coordinates once."""

    coordinates = tuple(
        (
            _bounded_decimal_coordinate(
                block,
                block_count,
                invalid_encoding=lambda: usage_error(
                    "reset coordinate must be a canonical unsigned decimal string"
                ),
                outside_model=lambda: usage_error(
                    "reset coordinate is outside the authenticated model"
                ),
            ),
            _bounded_decimal_coordinate(
                index,
                intermediate_width,
                invalid_encoding=lambda: usage_error(
                    "reset coordinate must be a canonical unsigned decimal string"
                ),
                outside_model=lambda: usage_error(
                    "reset coordinate is outside the authenticated model"
                ),
            ),
        )
        for block, index in values
    )
    if list(coordinates) != sorted(set(coordinates)):
        raise usage_error("reset coordinates must be ascending and unique")
    return coordinates


@dataclass(frozen=True, slots=True)
class OrdinaryCommandPolicy[Error: Exception]:
    usage: str
    native_error_type: type[Error]
    native_error_exit: Callable[[Error], int]
    verb_mismatch_refusal: Callable[[str], Exception] | None


def run_ordinary_command[Error: Exception](
    arguments: list[str],
    admitted_command: Callable[[list[str]], bool],
    operations: tuple[
        Callable[[Path], bytes],
        Callable[[str, bytes, Path, Path], EngineReport],
    ],
    policy: OrdinaryCommandPolicy[Error],
) -> int:
    """Preserve exact argv/file/verb ordering and native report-first process classifications."""

    if not admitted_command(arguments):
        sys.stderr.write(policy.usage)
        return 2
    read_request, execute = operations
    try:
        source = Path(arguments[2]).absolute()
        payload = read_request(source)
        if parse_request(payload).verb != arguments[0]:
            message = "request verb differs from the command"
            if policy.verb_mismatch_refusal is not None:
                raise policy.verb_mismatch_refusal(message)
            sys.stderr.write(message + "\n")
            return 2
        with capture_engine_streams():
            report = execute(arguments[0], payload, source, Path(arguments[4]).absolute())
        return report.exit_code
    except RequestParseError as error:
        sys.stderr.write(str(error) + "\n")
        return 4 if error.failure_class == "io_or_format_error" else 2
    except policy.native_error_type as error:
        sys.stderr.write(str(error) + "\n")
        return policy.native_error_exit(error)
    except (OSError, ValueError) as error:
        sys.stderr.write(str(error) + "\n")
        return 4


def is_ordinary_command(arguments: list[str], known_verbs: frozenset[str]) -> bool:
    """Recognize the one protocol argv grammar without admitting a verb or reading a file."""

    return (
        len(arguments) == _ORDINARY_ARGUMENT_COUNT
        and arguments[0] in known_verbs
        and arguments[1] == "--request"
        and arguments[3] == "--report"
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class BoundedFileRefusals:
    """Distinct refusals for non-regular, stat-oversize, and read-oversize regular files."""

    not_regular: Callable[[], Exception]
    stat_too_large: Callable[[], Exception]
    read_too_large: Callable[[], Exception]


def read_bounded_regular_file(
    source: Path,
    maximum_byte_count: int,
    *,
    refusals: BoundedFileRefusals,
) -> bytes:
    """Open without following symlinks and require one bounded regular file."""

    descriptor = os.open(source, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise refusals.not_regular()
        if metadata.st_size > maximum_byte_count:
            raise refusals.stat_too_large()
        payload = stream.read(maximum_byte_count + 1)
    if len(payload) > maximum_byte_count:
        raise refusals.read_too_large()
    return payload


def read_regular_request(source: Path, maximum_byte_count: int) -> bytes:
    """Open without following symlinks and require one bounded regular request file."""

    return read_bounded_regular_file(
        source,
        maximum_byte_count,
        refusals=BoundedFileRefusals(
            not_regular=lambda: OSError("request is not a bounded regular file"),
            stat_too_large=lambda: OSError("request is not a bounded regular file"),
            read_too_large=lambda: OSError("request exceeds the implementation byte ceiling"),
        ),
    )


class RunnerRequestError(ValueError):
    """Common protocol error fields; engines retain exact exception classes and factories."""

    def __init__(
        self,
        status: ReportStatus,
        code: ReportExitCode,
        message: str,
        reached_route: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.exit_code = code
        self.reached_route = reached_route
