"""Read one `--json` command envelope; this client accepts exactly envelope version 1."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .fields import Fields, HarnessProtocolError

ENVELOPE_SCHEMA = "kamerton.benchmark-command-envelope/v1"


@dataclass(frozen=True)
class CommandOutput:
    """What one finished harness process returned."""

    exit_status: int
    standard_output: bytes
    standard_error: bytes


class HarnessCommandError(Exception):
    """The harness refused a command with its own error envelope, e.g. BENCH_QUEUE_REVISION."""

    def __init__(self, command: str, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.command = command
        self.code = code
        self.message = message


def read_envelope(output: CommandOutput, command: str) -> Fields:
    """Return the `data` object of a success envelope for `command`, or raise.

    Error envelopes raise HarnessCommandError with the harness's own code and message. Anything
    else (no JSON, another envelope version, another command, a missing field) raises
    HarnessProtocolError naming what was wrong, together with the process's error output.
    """

    try:
        document = json.loads(output.standard_output)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        detail = output.standard_error.decode(errors="replace").strip() or str(error)
        raise HarnessProtocolError(
            f"{command}: exit {output.exit_status} without a JSON envelope: {detail}"
        ) from error
    envelope = Fields(document, command)
    envelope.exact_names(frozenset({"schema", "command", "data", "status", "errors"}))
    schema = envelope.text("schema")
    if schema != ENVELOPE_SCHEMA:
        raise HarnessProtocolError(f"{command}: unsupported envelope {schema!r}")
    if envelope.text("command") != command:
        raise HarnessProtocolError(f"{command}: envelope answers {envelope.text('command')!r}")
    status = envelope.choice("status", frozenset({"success", "error"}))
    if status == "error":
        if output.exit_status == 0:
            raise HarnessProtocolError(f"{command}: error envelope with successful exit")
        first_error = next(envelope.children("errors"), None)
        if first_error is None:
            raise HarnessProtocolError(f"{command}: error envelope without an error entry")
        raise HarnessCommandError(command, first_error.text("code"), first_error.text("message"))
    if list(envelope.children("errors")):
        raise HarnessProtocolError(f"{command}: success envelope contains errors")
    if output.exit_status != 0:
        raise HarnessProtocolError(f"{command}: success envelope with exit {output.exit_status}")
    return envelope.child("data")
