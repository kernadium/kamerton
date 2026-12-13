"""Strict v1 .NET coverage build receipts."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import rfc8785

V1_SCHEMA = "kamerton.coverage-dotnet-build-receipt/v1"
_BASE_FIELDS = {
    "artifacts",
    "build",
    "prebuild_input_sha256",
    "restore",
    "restore_generated_file_count",
    "restore_generated_equal",
    "runtime",
    "schema",
}
_OBSERVATION_FIELDS = {"argv", "observed_exit"}
_IDENTITY_FIELDS = {"byte_count", "path", "sha256"}
_LOCAL_FIELDS = {"dotnet_host"}
_COMMAND_COUNT = 2
_RUNTIME_FIELDS = {
    "architecture",
    "dotnet_version",
    "netcore_sdk_version",
    "operating_system",
}
_BUILD_PROFILES = ((85, 34),)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


class ReceiptError(ValueError):
    pass


@dataclass(frozen=True)
class BuildReceiptInputs:
    prebuild_sha256: str
    commands: Sequence[Mapping[str, object]]
    observed_exits: Sequence[int]
    artifacts: Sequence[Mapping[str, object]]
    restore_count: int
    runtime: Mapping[str, object]
    dotnet_host: Mapping[str, object]


@dataclass(frozen=True)
class ReceiptExpectation:
    document: Mapping[str, object]
    prebuild_sha256: str
    expected_artifacts: Sequence[Mapping[str, object]]
    expected_paths: Sequence[str]
    runtime: Mapping[str, object]


def canonical(document: object) -> bytes:
    return rfc8785.dumps(cast(Any, document))


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _valid_identity(item: object, *, absolute: bool = False) -> bool:
    if not isinstance(item, dict) or set(item) != _IDENTITY_FIELDS:
        return False
    byte_count = item.get("byte_count")
    path = item.get("path")
    digest = item.get("sha256")
    valid_path = isinstance(path, str) and bool(path) and (not absolute or path.startswith("/"))
    return (
        type(byte_count) is int
        and byte_count > 0
        and valid_path
        and isinstance(digest, str)
        and _SHA256.fullmatch(digest) is not None
    )


def _valid_observation(value: object, expected_exit: int = 0) -> bool:
    if not isinstance(value, dict) or set(value) != _OBSERVATION_FIELDS:
        return False
    argv = value.get("argv")
    exit_code = value.get("observed_exit")
    return (
        isinstance(argv, list)
        and bool(argv)
        and all(isinstance(part, str) and bool(part) for part in argv)
        and type(exit_code) is int
        and exit_code == expected_exit
    )


def _valid_runtime(
    value: object,
    expected: Mapping[str, object],
) -> bool:
    if not isinstance(value, dict):
        return False
    fields = _RUNTIME_FIELDS
    expected_fields = set(expected)
    if set(value) != fields or not expected_fields.issubset(fields):
        return False
    return all(isinstance(value.get(key), str) and bool(value.get(key)) for key in fields) and all(
        value.get(key) == expected_value for key, expected_value in expected.items()
    )


def build_v1(inputs: BuildReceiptInputs) -> Mapping[str, object]:
    if len(inputs.commands) != _COMMAND_COUNT or len(inputs.observed_exits) != _COMMAND_COUNT:
        raise ReceiptError(".NET coverage build command denominator differs")
    restore_argv = inputs.commands[0].get("argv")
    build_argv = inputs.commands[1].get("argv")
    if not isinstance(restore_argv, list) or not isinstance(build_argv, list):
        raise ReceiptError(".NET coverage build command argv is invalid")
    if not _valid_runtime(inputs.runtime, inputs.runtime):
        raise ReceiptError(".NET coverage runtime attestation is invalid")
    if not _valid_identity(inputs.dotnet_host, absolute=True):
        raise ReceiptError(".NET host identity is invalid")
    return {
        "artifacts": list(inputs.artifacts),
        "build": {"argv": list(build_argv), "observed_exit": inputs.observed_exits[1]},
        "local": {"dotnet_host": dict(inputs.dotnet_host)},
        "prebuild_input_sha256": inputs.prebuild_sha256,
        "restore": {"argv": list(restore_argv), "observed_exit": inputs.observed_exits[0]},
        "restore_generated_equal": True,
        "restore_generated_file_count": inputs.restore_count,
        "runtime": dict(inputs.runtime),
        "schema": V1_SCHEMA,
    }


def portable(document: Mapping[str, object]) -> Mapping[str, object]:
    if document.get("schema") != V1_SCHEMA:
        raise ReceiptError("normalized .NET build receipt schema differs")
    return {key: value for key, value in document.items() if key != "local"}


def full_local_attestation(
    document: Mapping[str, object], canonical_bytes: bytes
) -> Mapping[str, object]:
    local = document.get("local")
    if (
        document.get("schema") != V1_SCHEMA
        or not isinstance(local, dict)
        or set(local) != _LOCAL_FIELDS
        or not _valid_identity(local.get("dotnet_host"), absolute=True)
    ):
        raise ReceiptError("normalized .NET build receipt local host differs")
    return {
        "byte_count": len(canonical_bytes),
        "local": local,
        "sha256": sha256(canonical_bytes),
    }


def validate_report_binding(
    document: Mapping[str, object],
    canonical_bytes: bytes,
    report: Mapping[str, object],
) -> None:
    digests = report.get("input_digests")
    if not isinstance(digests, dict):
        raise ReceiptError("normalized input digests differ")
    schema = document.get("schema")
    local_valid = schema == V1_SCHEMA and report.get("local_attestations") == {
        "dotnet_build_receipt": full_local_attestation(document, canonical_bytes)
    }
    valid = (
        digests.get("dotnet_build_receipt") == portable(document)
        and digests.get("dotnet_consumed_artifacts") == document.get("artifacts")
        and digests.get("dotnet_prebuild_input_sha256") == document.get("prebuild_input_sha256")
        and local_valid
    )
    if not valid:
        raise ReceiptError("normalized report does not bind the .NET build receipt")


def validate(expectation: ReceiptExpectation) -> None:
    document = expectation.document
    schema = document.get("schema")
    fields = _BASE_FIELDS | {"local"}
    artifacts = document.get("artifacts")
    paths = (
        tuple(
            item.get("path")
            for item in artifacts
            if isinstance(item, dict) and isinstance(item.get("path"), str)
        )
        if isinstance(artifacts, list)
        else ()
    )
    observations_valid = _valid_observation(document.get("restore")) and _valid_observation(
        document.get("build")
    )
    expected_profile = next(
        (profile for profile in _BUILD_PROFILES if profile[1] == len(expectation.expected_paths)),
        None,
    )
    local = document.get("local")
    local_valid = (
        isinstance(local, dict)
        and set(local) == _LOCAL_FIELDS
        and _valid_identity(local.get("dotnet_host"), absolute=True)
    )
    valid = (
        schema == V1_SCHEMA
        and set(document) == fields
        and _SHA256.fullmatch(expectation.prebuild_sha256) is not None
        and document.get("prebuild_input_sha256") == expectation.prebuild_sha256
        and expected_profile is not None
        and document.get("restore_generated_file_count") == expected_profile[0]
        and document.get("restore_generated_equal") is True
        and _valid_runtime(document.get("runtime"), expectation.runtime)
        and observations_valid
        and isinstance(artifacts, list)
        and len(artifacts) == expected_profile[1]
        and all(_valid_identity(item) for item in artifacts)
        and paths == tuple(expectation.expected_paths)
        and artifacts == list(expectation.expected_artifacts)
        and local_valid
    )
    if not valid:
        raise ReceiptError("normalized .NET build receipt differs")


__all__ = [
    "V1_SCHEMA",
    "BuildReceiptInputs",
    "ReceiptError",
    "ReceiptExpectation",
    "build_v1",
    "canonical",
    "full_local_attestation",
    "portable",
    "sha256",
    "validate",
    "validate_report_binding",
]
