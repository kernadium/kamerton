"""Independent replay verification of one smoke diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .diagnostic import (
    RULE_DIAGNOSTIC_FIELDS,
    RULE_DIAGNOSTIC_PUBLISHABLE,
    RULE_ENVIRONMENT_IDENTITY,
    RULE_INVOCATION_IDENTITY,
    RULE_OUTPUT_IDENTITY,
    collect_observed_files,
    sha256_json,
)
from .envelope import (
    RULE_FILE_BYTE_COUNT,
    RULE_FILE_SHA256,
    ExpectedFile,
    JsonObject,
    JsonValue,
    SmokeFailure,
    load_envelope,
    parse_json_object,
    resolve_working_directory,
)
from .process import (
    RULE_CHILD_EXIT,
    RULE_CHILD_LAUNCH,
    RULE_CHILD_TIMEOUT,
    RULE_OUTPUT_COMPLETE,
    controlled_environment,
)
from .retained_streams import read_retained_stream

RULE_FILE_REGULAR = "SMOKE_FILE_REGULAR"
RULE_FILE_SET = "SMOKE_FILE_SET"
RULE_COMPARISON_NONEMPTY = "SMOKE_COMPARISON_NONEMPTY"

VERIFIER_RULE_IDS = frozenset(
    {
        RULE_FILE_REGULAR,
        RULE_FILE_SET,
        RULE_COMPARISON_NONEMPTY,
    }
)

_TOP_FIELDS = frozenset(
    {"publishable", "envelope", "invocation", "process", "files", "inventory_issues"}
)
_ENVELOPE_IDENTITY_FIELDS = frozenset({"byte_count", "sha256"})
_INVOCATION_FIELDS = frozenset(
    {"argv", "argv_sha256", "environment", "environment_sha256", "working_directory"}
)
_PROCESS_FIELDS = frozenset(
    {
        "process_id",
        "exit_code",
        "launch_error",
        "timed_out",
        "termination_stage",
        "monotonic_duration_nanoseconds",
        "output_complete",
        "stdout",
        "stderr",
    }
)
_STREAM_FIELDS = frozenset(
    {
        "retained_path",
        "retained_sha256",
        "decoded_text",
        "retained_byte_count",
        "total_byte_count",
        "sha256",
        "truncated",
    }
)
_FILE_FIELDS = frozenset({"path", "byte_count", "sha256"})


@dataclass(frozen=True, slots=True)
class VerificationReceipt:
    """Minimal non-contract result returned by the independent verifier."""

    compared_file_count: int
    stdout_byte_count: int
    stderr_byte_count: int


def verify_smoke(
    repository_root: Path,
    envelope_path: Path,
    diagnostic_path: Path,
) -> VerificationReceipt:
    """Rehash invocation, output, and the exact nonempty file set."""

    loaded = load_envelope(envelope_path)
    working_directory = resolve_working_directory(
        repository_root, loaded.envelope.working_directory
    )
    document = _load_diagnostic(diagnostic_path)
    _exact_fields(document, _TOP_FIELDS, "diagnostic")
    if document["publishable"] is not False:
        raise SmokeFailure(
            RULE_DIAGNOSTIC_PUBLISHABLE,
            "diagnostic publishable must remain the Boolean false",
        )
    _verify_envelope_identity(document["envelope"], loaded.byte_count, loaded.sha256)
    _verify_invocation(
        document["invocation"], loaded.envelope.argv, loaded.envelope.working_directory
    )
    stdout_count, stderr_count = _verify_process(
        document["process"],
        loaded.envelope.maximum_output_bytes,
        diagnostic_path.parent,
    )
    compared_count = _verify_files(
        document["files"],
        document["inventory_issues"],
        working_directory,
        loaded.envelope.files,
    )
    return VerificationReceipt(compared_count, stdout_count, stderr_count)


def _load_diagnostic(path: Path) -> JsonObject:
    try:
        serialized = path.read_bytes()
    except OSError as caught_error:
        raise SmokeFailure(
            RULE_DIAGNOSTIC_FIELDS, f"cannot read smoke diagnostic: {path}"
        ) from caught_error
    try:
        return parse_json_object(serialized, "smoke diagnostic")
    except SmokeFailure as caught_error:
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, str(caught_error)) from caught_error


def _verify_envelope_identity(value: JsonValue, byte_count: int, sha256: str) -> None:
    document = _object(value, "envelope identity")
    _exact_fields(document, _ENVELOPE_IDENTITY_FIELDS, "envelope identity")
    if _integer(document["byte_count"], "envelope byte_count") != byte_count:
        raise SmokeFailure(RULE_INVOCATION_IDENTITY, "diagnostic envelope byte count differs")
    if _string(document["sha256"], "envelope sha256") != sha256:
        raise SmokeFailure(RULE_INVOCATION_IDENTITY, "diagnostic envelope digest differs")


def _verify_invocation(value: JsonValue, argv: tuple[str, ...], working_directory: str) -> None:
    document = _object(value, "invocation")
    _exact_fields(document, _INVOCATION_FIELDS, "invocation")
    _verify_argv(document, argv, working_directory)
    _verify_environment(document, argv)


def _verify_argv(document: JsonObject, argv: tuple[str, ...], working_directory: str) -> None:
    diagnostic_argv_value = document["argv"]
    if not isinstance(diagnostic_argv_value, list):
        raise SmokeFailure(RULE_INVOCATION_IDENTITY, "diagnostic argv is not a string array")
    diagnostic_argv: list[str] = []
    for argument in diagnostic_argv_value:
        if not isinstance(argument, str):
            raise SmokeFailure(RULE_INVOCATION_IDENTITY, "diagnostic argv is not a string array")
        diagnostic_argv.append(argument)
    if tuple(diagnostic_argv) != argv:
        raise SmokeFailure(RULE_INVOCATION_IDENTITY, "diagnostic argv differs from the envelope")
    if _string(document["argv_sha256"], "argv_sha256") != sha256_json(
        cast(list[JsonValue], diagnostic_argv)
    ):
        raise SmokeFailure(RULE_INVOCATION_IDENTITY, "diagnostic argv digest differs")
    if _string(document["working_directory"], "working_directory") != working_directory:
        raise SmokeFailure(RULE_INVOCATION_IDENTITY, "diagnostic working directory differs")


def _verify_environment(document: JsonObject, argv: tuple[str, ...]) -> None:
    environment_value = document["environment"]
    if not isinstance(environment_value, dict):
        raise SmokeFailure(RULE_ENVIRONMENT_IDENTITY, "diagnostic environment is not a string map")
    environment: dict[str, str] = {}
    for name, item in environment_value.items():
        if not isinstance(item, str):
            raise SmokeFailure(
                RULE_ENVIRONMENT_IDENTITY,
                "diagnostic environment is not a string map",
            )
        environment[name] = item
    expected_environment = controlled_environment(argv)
    if environment != expected_environment:
        raise SmokeFailure(RULE_ENVIRONMENT_IDENTITY, "diagnostic environment differs")
    if _string(document["environment_sha256"], "environment_sha256") != sha256_json(
        cast(JsonObject, environment)
    ):
        raise SmokeFailure(RULE_ENVIRONMENT_IDENTITY, "diagnostic environment digest differs")


def _verify_process(
    value: JsonValue,
    maximum_output_bytes: int,
    diagnostic_parent: Path,
) -> tuple[int, int]:
    document = _object(value, "process")
    _exact_fields(document, _PROCESS_FIELDS, "process")
    _verify_successful_outcome(document)
    duration = _integer(document["monotonic_duration_nanoseconds"], "monotonic duration")
    if duration <= 0:
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, "monotonic duration must be positive")
    if document["output_complete"] is not True:
        raise SmokeFailure(RULE_OUTPUT_COMPLETE, "direct-child output was not completely drained")
    stdout_count = _verify_stream(
        document["stdout"], maximum_output_bytes, diagnostic_parent, "stdout"
    )
    stderr_count = _verify_stream(
        document["stderr"], maximum_output_bytes, diagnostic_parent, "stderr"
    )
    return stdout_count, stderr_count


def _verify_successful_outcome(document: JsonObject) -> None:
    launch_error = document["launch_error"]
    if launch_error is not None:
        if not isinstance(launch_error, str):
            raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, "launch_error must be null or a string")
        raise SmokeFailure(RULE_CHILD_LAUNCH, f"direct child did not launch: {launch_error}")
    process_id = _integer(document["process_id"], "process_id")
    if process_id <= 0:
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, "successful launch lacks a positive process_id")
    timed_out = _boolean(document["timed_out"], "timed_out")
    if timed_out:
        raise SmokeFailure(RULE_CHILD_TIMEOUT, "direct child exceeded its monotonic deadline")
    exit_code = _signed_integer(document["exit_code"], "exit_code")
    if exit_code != 0:
        raise SmokeFailure(RULE_CHILD_EXIT, f"direct child exited nonzero: {exit_code}")
    termination_stage = _string(document["termination_stage"], "termination_stage")
    if termination_stage != "none":
        raise SmokeFailure(
            RULE_CHILD_EXIT,
            f"direct child exit/stage was {exit_code}/{termination_stage}",
        )


def _verify_stream(
    value: JsonValue,
    maximum_output_bytes: int,
    diagnostic_parent: Path,
    name: str,
) -> int:
    document = _object(value, name)
    _exact_fields(document, _STREAM_FIELDS, name)
    retained_path = _string(document["retained_path"], f"{name} retained_path")
    retained_sha256 = _string(document["retained_sha256"], f"{name} retained_sha256")
    retained = read_retained_stream(
        diagnostic_parent, retained_path, retained_sha256, maximum_output_bytes
    )
    retained_count = _integer(document["retained_byte_count"], f"{name} retained count")
    total_count = _integer(document["total_byte_count"], f"{name} total count")
    if retained_count != len(retained):
        raise SmokeFailure(RULE_OUTPUT_IDENTITY, f"{name} retained byte count differs")
    if document["truncated"] is not False or total_count != retained_count:
        raise SmokeFailure(RULE_OUTPUT_COMPLETE, f"{name} was truncated")
    if _string(document["sha256"], f"{name} sha256") != retained_sha256:
        raise SmokeFailure(RULE_OUTPUT_IDENTITY, f"{name} digest differs")
    decoded = retained.decode("utf-8", errors="replace")
    if _string(document["decoded_text"], f"{name} decoded_text") != decoded:
        raise SmokeFailure(RULE_OUTPUT_IDENTITY, f"{name} decoded text differs")
    return total_count


def _verify_files(
    value: JsonValue,
    issue_value: JsonValue,
    working_directory: Path,
    expected_files: tuple[ExpectedFile, ...],
) -> int:
    diagnostic_files = _parse_diagnostic_files(value)
    independent_files = _verify_inventory(issue_value, working_directory)
    if diagnostic_files != independent_files:
        raise SmokeFailure(RULE_FILE_SET, "diagnostic file inventory differs from independent scan")
    if not diagnostic_files:
        raise SmokeFailure(RULE_COMPARISON_NONEMPTY, "smoke verification compared zero files")
    expected = [(item.path, item.byte_count, item.sha256) for item in expected_files]
    if [item[0] for item in diagnostic_files] != [item[0] for item in expected]:
        raise SmokeFailure(RULE_FILE_SET, "observed file paths differ from the exact expected set")
    for observed_item, expected_item in zip(diagnostic_files, expected, strict=True):
        if observed_item[1] != expected_item[1]:
            raise SmokeFailure(
                RULE_FILE_BYTE_COUNT,
                f"file byte count differs for {expected_item[0]}",
            )
        if observed_item[2] != expected_item[2]:
            raise SmokeFailure(RULE_FILE_SHA256, f"file digest differs for {expected_item[0]}")
    return len(diagnostic_files)


def _parse_diagnostic_files(value: JsonValue) -> list[tuple[str, int, str]]:
    if not isinstance(value, list):
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, "diagnostic files must be an array")
    diagnostic_files: list[tuple[str, int, str]] = []
    for item in value:
        document = _object(item, "diagnostic file")
        _exact_fields(document, _FILE_FIELDS, "diagnostic file")
        diagnostic_files.append(
            (
                _string(document["path"], "diagnostic file path"),
                _integer(document["byte_count"], "diagnostic file byte_count"),
                _string(document["sha256"], "diagnostic file sha256"),
            )
        )
    return diagnostic_files


def _verify_inventory(
    issue_value: JsonValue,
    working_directory: Path,
) -> list[tuple[str, int, str]]:
    if not isinstance(issue_value, list) or not all(
        isinstance(issue, str) for issue in issue_value
    ):
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, "inventory_issues must be a string array")
    observed, independent_issues = collect_observed_files(working_directory)
    diagnostic_issues = tuple(cast(list[str], issue_value))
    if independent_issues or diagnostic_issues != independent_issues:
        raise SmokeFailure(
            RULE_FILE_REGULAR,
            f"run directory contains a symlink, special, or unreadable path: {independent_issues}",
        )
    return [(item.path, item.byte_count, item.sha256) for item in observed]


def _object(value: JsonValue, description: str) -> JsonObject:
    if not isinstance(value, dict):
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, f"{description} must be an object")
    return value


def _exact_fields(document: JsonObject, expected: frozenset[str], description: str) -> None:
    actual = frozenset(document)
    if actual != expected:
        raise SmokeFailure(
            RULE_DIAGNOSTIC_FIELDS,
            f"{description} fields differ; missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)}",
        )


def _string(value: JsonValue, description: str) -> str:
    if not isinstance(value, str):
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, f"{description} must be a string")
    return value


def _integer(value: JsonValue, description: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, f"{description} must be a nonnegative integer")
    return value


def _signed_integer(value: JsonValue, description: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, f"{description} must be an integer")
    return value


def _boolean(value: JsonValue, description: str) -> bool:
    if not isinstance(value, bool):
        raise SmokeFailure(RULE_DIAGNOSTIC_FIELDS, f"{description} must be Boolean")
    return value


__all__ = ["VERIFIER_RULE_IDS", "VerificationReceipt", "verify_smoke"]
