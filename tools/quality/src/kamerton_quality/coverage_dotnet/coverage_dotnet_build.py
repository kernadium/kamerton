"""Authenticated .NET build receipts, restore snapshots and command-output custody."""

from __future__ import annotations

import importlib
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from . import coverage_dotnet, coverage_dotnet_receipt
from . import coverage_dotnet_build_inputs as _inputs

BuildReceiptInputs = coverage_dotnet_receipt.BuildReceiptInputs
BUILD_ROOT = _inputs.BUILD_ROOT
BUILD_RECEIPT_PATH = _inputs.BUILD_RECEIPT_PATH
OFFLINE_FEED_ROOT = _inputs.OFFLINE_FEED_ROOT
BUILD_EVIDENCE_NAMES = _inputs.BUILD_EVIDENCE_NAMES
RUNTIME_REQUIREMENTS = _inputs.RUNTIME_REQUIREMENTS
RUNTIME_ATTESTATION_FIXTURE = _inputs.RUNTIME_ATTESTATION_FIXTURE
_RESTORE_SUFFIXES = _inputs._RESTORE_SUFFIXES
DotnetBuildError = _inputs.DotnetBuildError
DotnetBuildNondeterministicError = _inputs.DotnetBuildNondeterministicError
DotnetPostBindMutationError = _inputs.DotnetPostBindMutationError
DotnetRestoreDriftError = _inputs.DotnetRestoreDriftError
DotnetStaleRawError = _inputs.DotnetStaleRawError
DotnetToolCacheMissingError = _inputs.DotnetToolCacheMissingError
_object = _inputs._object
_canonical = _inputs._canonical
_sha256 = _inputs._sha256
_identity = _inputs._identity
project_names = _inputs.project_names
_layout = _inputs._layout
_staging_record = _inputs._staging_record
_require_exact = _inputs._require_exact
stage_coverlet = _inputs.stage_coverlet
staged_coverlet_path = _inputs.staged_coverlet_path
validate_staged_coverlet_residue = _inputs.validate_staged_coverlet_residue
_census_identity = _inputs._census_identity
static_input_fields = _inputs.static_input_fields

_COMMAND_LOG_NAMES = {
    "dotnet_build_release": ("dotnet-build.stdout", "dotnet-build.stderr"),
    "dotnet_restore_locked": ("dotnet-restore.stdout", "dotnet-restore.stderr"),
}


def restore_paths(repository_root: Path) -> tuple[Path, ...]:
    return tuple(
        repository_root
        / "build/dotnet/obj"
        / project
        / (f"{project}{suffix}" if suffix.startswith(".csproj") else suffix)
        for project in project_names()
        for suffix in _RESTORE_SUFFIXES
    )


def restore_snapshot(repository_root: Path) -> tuple[Mapping[str, object], ...]:
    return tuple(_identity(repository_root, path) for path in restore_paths(repository_root))


def require_restore_equal(
    before: Sequence[Mapping[str, object]], after: Sequence[Mapping[str, object]]
) -> None:
    if before != after:
        raise DotnetRestoreDriftError("restore-generated files changed within the round")


def require_post_bind_equal(expected: object, current: object) -> None:
    if expected != current:
        raise DotnetPostBindMutationError("coverage inputs changed after binding")


def require_raw_absent(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise DotnetStaleRawError("the Coverlet output existed before collection")


def consumed_paths(repository_root: Path) -> tuple[Path, ...]:
    paths = (
        repository_root / "build/dotnet/bin" / project / "Release/net11.0" / f"{project}{suffix}"
        for project in project_names()
        for suffix in coverage_dotnet.DOTNET_RELEASE_SUFFIXES
    )
    return tuple(sorted(paths, key=lambda path: path.as_posix()))


def consumed_identities(repository_root: Path) -> tuple[Mapping[str, object], ...]:
    paths = consumed_paths(repository_root)
    identities = tuple(_identity(repository_root, path) for path in paths)
    for path in paths:
        prefix = path.read_bytes()[:4]
        expected = b"BSJB" if path.suffix == ".pdb" else b"MZ\x90\x00"
        if prefix != expected:
            raise DotnetBuildError(f"consumed build artifact format differs: {path.name}")
    return identities


def build_receipt_document(inputs: BuildReceiptInputs) -> Mapping[str, object]:
    try:
        return coverage_dotnet_receipt.build_v1(inputs)
    except coverage_dotnet_receipt.ReceiptError as error:
        raise DotnetBuildError(str(error)) from error


def _expected_consumed_paths() -> tuple[str, ...]:
    return tuple(path.as_posix() for path in consumed_paths(Path()))


def validate_receipt(
    document: Mapping[str, object],
    prebuild_sha256: str,
    expected_artifacts: Sequence[Mapping[str, object]],
) -> None:
    validate_authenticated_receipt(
        document, prebuild_sha256, expected_artifacts, RUNTIME_REQUIREMENTS
    )


def validate_authenticated_receipt(
    document: Mapping[str, object],
    prebuild_sha256: str,
    expected_artifacts: Sequence[Mapping[str, object]],
    authenticated_runtime: Mapping[str, object],
) -> None:
    """Validate retained bytes using the runtime from their authenticated record."""

    try:
        coverage_dotnet_receipt.validate(
            coverage_dotnet_receipt.ReceiptExpectation(
                document,
                prebuild_sha256,
                expected_artifacts,
                _expected_consumed_paths(),
                authenticated_runtime,
            )
        )
    except coverage_dotnet_receipt.ReceiptError as error:
        raise DotnetBuildError(str(error)) from error


def write_build_receipt(repository_root: Path, document: Mapping[str, object]) -> None:
    path = repository_root / BUILD_RECEIPT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(document))


def load_build_receipt(repository_root: Path, prebuild_sha256: str) -> Mapping[str, object]:
    path = repository_root / BUILD_RECEIPT_PATH
    if path.is_symlink() or not path.is_file():
        raise DotnetBuildError("the normalized .NET build receipt is absent")
    try:
        document = _object(
            loads_unique_json(path.read_text(encoding="utf-8")), ".NET build receipt"
        )
    except (OSError, UnicodeError, StrictJsonError) as error:
        raise DotnetBuildError("the normalized .NET build receipt is invalid") from error
    artifacts = consumed_identities(repository_root)
    validate_receipt(document, prebuild_sha256, artifacts)
    if path.read_bytes() != _canonical(document):
        raise DotnetBuildError("the normalized .NET build receipt is not canonical")
    return document


def final_input_fields(repository_root: Path, prebuild_sha256: str) -> Mapping[str, object]:
    receipt = load_build_receipt(repository_root, prebuild_sha256)
    return {
        "dotnet_build_receipt": portable_receipt(receipt),
        "dotnet_consumed_artifacts": receipt["artifacts"],
        "dotnet_prebuild_input_sha256": prebuild_sha256,
    }


def portable_receipt(document: Mapping[str, object]) -> Mapping[str, object]:
    try:
        return coverage_dotnet_receipt.portable(document)
    except coverage_dotnet_receipt.ReceiptError as error:
        raise DotnetBuildError(str(error)) from error


def require_portable_equal(
    previous: Mapping[str, object] | None, current: Mapping[str, object]
) -> None:
    if previous is None or previous.get("prebuild_input_sha256") != current.get(
        "prebuild_input_sha256"
    ):
        return
    if portable_receipt(previous) != portable_receipt(current):
        raise DotnetBuildNondeterministicError("consecutive normalized build receipts differ")


def local_receipt_attestation(repository_root: Path, prebuild_sha256: str) -> Mapping[str, object]:
    receipt = load_build_receipt(repository_root, prebuild_sha256)
    content = (repository_root / BUILD_RECEIPT_PATH).read_bytes()
    try:
        attestation = coverage_dotnet_receipt.full_local_attestation(receipt, content)
    except coverage_dotnet_receipt.ReceiptError as error:
        raise DotnetBuildError(str(error)) from error
    if attestation is None:
        raise DotnetBuildError("current build receipt has no local attestation")
    return attestation


def capture_command(
    repository_root: Path,
    command: Mapping[str, object],
    environment: Mapping[str, str],
    process_argv: Sequence[str],
) -> int:
    command_id = command.get("id")
    if command_id not in _COMMAND_LOG_NAMES:
        raise DotnetBuildError("the captured .NET command identity differs")
    argv = command.get("argv")
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise DotnetBuildError("the captured .NET command argv is invalid")
    output, error = _COMMAND_LOG_NAMES[command_id]
    root = repository_root / BUILD_ROOT
    root.mkdir(parents=True, exist_ok=True)
    cancellation = importlib.import_module("kamerton_quality.execution_cancellation")
    integrated_gpu = importlib.import_module("kamerton_quality.integrated_gpu_authority")
    if cancellation.current_cancellation() is not None or integrated_gpu.active_plan() is not None:
        resources = importlib.import_module("kamerton_quality.execution_resources")
        with (root / output).open("wb") as stdout_file, (root / error).open("wb") as stderr_file:
            route = resources.StreamRoute(
                stdout_target=stdout_file,
                retain_stderr_line=lambda line: (stderr_file.write(line), True)[1],
            )
            return int(
                resources.run_forwarded(
                    tuple(process_argv), cwd=repository_root, env=environment, route=route
                )
            )
    result = subprocess.run(
        tuple(process_argv),
        cwd=repository_root,
        env=environment,
        check=False,
        capture_output=True,
    )
    (root / output).write_bytes(result.stdout)
    (root / error).write_bytes(result.stderr)
    return result.returncode


def evidence_payloads(repository_root: Path) -> Mapping[str, bytes]:
    root = repository_root / BUILD_ROOT
    payloads: dict[str, bytes] = {}
    for name in BUILD_EVIDENCE_NAMES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise DotnetBuildError(f"required .NET evidence is absent: {name}")
        payloads[name] = path.read_bytes()
    return payloads
