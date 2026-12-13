"""Source/runtime/context validation for existing successful coverage reuse."""

from __future__ import annotations

import importlib
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import rfc8785
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from .coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope

if TYPE_CHECKING:
    from ..coverage_core.coverage_source import CensusFile, CoverageContribution, CoverageCounts
    from ..coverage_execution.coverage_execution_dependencies import PartSelection
    from ..development.development_runtime import RuntimeIdentity

REUSE_CONTEXT_FIELDS = frozenset(
    {
        "source_commit",
        "source_tree",
        "runtime_sha256",
        "execution_environment_sha256",
        "local_environment_sha256",
    }
)


def source_environment(root: Path, runner: Mapping[str, str]) -> Mapping[str, str]:
    """Bind a child to this clean worktree, never to ambient source identity claims."""
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    return cast(Mapping[str, str], bindings.authenticated_source_environment(root, runner))


@dataclass(frozen=True, slots=True)
class CoveragePart:
    """A successful collector's original inputs, commands, artifacts and file projection."""

    part_id: str
    attempt: Mapping[str, str]
    input_digests: Mapping[str, str]
    commands: tuple[Mapping[str, object], ...]
    artifacts: Mapping[str, str]
    projection: Mapping[str, object]
    projection_sha256: str
    command_ids: tuple[str, ...]
    records: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class PartCapture:
    """Inputs and adapter outputs captured by one completed collector."""

    input_digests: Mapping[str, str]
    commands: tuple[Mapping[str, object], ...]
    artifacts: tuple[Path, ...]
    projection: Mapping[str, object]
    records: Mapping[str, Path] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PartJoinRequest:
    """The current authenticated census and policy consumed by a projection join."""

    repository_root: Path
    input_digests: Mapping[str, Mapping[str, str]]
    sources: Mapping[str, Sequence[CensusFile]]
    engine_ids: Sequence[str]
    decision: Mapping[str, object]
    refusals: Mapping[str, str] = field(default_factory=dict)


def _validate_part_replay(
    part: CoveragePart,
    root: Path,
    current_runtime: RuntimeIdentity | None,
    scope: CoverageScope,
) -> None:
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    dependencies = importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_execution_dependencies"
    )
    replay = importlib.import_module("kamerton_quality.coverage_evidence.coverage_part_replay")
    dependencies.require_part_commands(root, part.part_id, part.commands, scope=scope)
    actual_inputs = replay.validation_inputs(
        part, root, current_runtime=current_runtime, scope=scope
    )
    actual = replay.replay_part(part, root, scope=scope)
    if dict(part.input_digests) != dict(actual_inputs):
        raise bindings.CoverageArtifactError("coverage part original input closure differs")
    if rfc8785.dumps(cast(Any, actual)) != rfc8785.dumps(cast(Any, part.projection)):
        raise bindings.CoverageArtifactError("coverage part projection differs from raw replay")


def validate_part(
    part: CoveragePart,
    expected_inputs: Mapping[str, str],
    *,
    root: Path,
    current_runtime: RuntimeIdentity | None = None,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> Mapping[str, object]:
    """Refuse changed, failed, missing or tampered contributions before combining them."""
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    if bindings.sha256_bytes(rfc8785.dumps(cast(Any, part.projection))) != part.projection_sha256:
        raise bindings.CoverageArtifactError("coverage part projection differs")
    if (
        not part.part_id
        or not part.input_digests
        or dict(part.input_digests) != dict(expected_inputs)
        or set(part.attempt) != {"attempt_id", "source_commit", "source_tree", "repository_root"}
        or not part.attempt["attempt_id"]
        or any(
            re.fullmatch(r"[0-9a-f]{40}", part.attempt[key]) is None
            for key in ("source_commit", "source_tree")
        )
        or not part.commands
        or tuple(sorted(str(row.get("id")) for row in part.commands)) != part.command_ids
        or not part.artifacts
    ):
        raise bindings.CoverageArtifactError("coverage part input or source attempt differs")
    for command in part.commands:
        if (
            command.get("observed_exit") != 0
            or type(command.get("observed_exit")) is not int
            or command.get("status", "passed") != "passed"
            or not command.get("argv")
        ):
            raise bindings.CoverageArtifactError("coverage part command is not successful")
    for name, digest in part.artifacts.items():
        path = Path(name)
        if (
            not path.is_absolute()
            or path.is_symlink()
            or not path.is_file()
            or bindings.sha256_bytes(path.read_bytes()) != digest
        ):
            raise bindings.CoverageArtifactError("coverage part artifact differs")
    if part.projection.get("status") != "passed":
        raise bindings.CoverageArtifactError("coverage part projection is not successful")
    _validate_part_replay(part, root, current_runtime, scope)
    return part.projection


def select_reusable_parts(
    parts: Sequence[CoveragePart], inputs: Mapping[str, Mapping[str, str]], *, root: Path
) -> PartSelection:
    """Select every missing, unsuccessful or changed collector without repeating valid parts."""
    dependencies = importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_execution_dependencies"
    )
    return cast("PartSelection", dependencies.select_reusable_parts(parts, inputs, root=root))


def _source_git_host(root: Path) -> Path:
    """Locate the real Git host without turning its local locator into source authority."""
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    hosts = importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_environment_hosts"
    )
    try:
        host = Path(hosts.selected_test_executable(root, "git")).resolve(strict=True)
        if not host.is_file():
            raise OSError("source Git host is not regular")
        return host
    except (OSError, ValueError) as error:
        raise bindings.CoverageArtifactError("source Git host is unavailable") from error


def record_part(
    root: Path,
    part_id: str,
    attempt_id: str,
    capture: PartCapture,
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> CoveragePart:
    """Capture successful part evidence even when another collector in its attempt failed."""
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    dependencies = importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_execution_dependencies"
    )
    source, dirty = reuse_source_identity(root, _source_git_host(root))
    if dirty:
        raise bindings.CoverageArtifactError("coverage part source is not clean")
    identities: dict[str, str] = {}
    for path in (*capture.artifacts, *capture.records.values()):
        if path.is_symlink() or not path.is_file():
            raise bindings.CoverageArtifactError("coverage part artifact is not regular")
        identities[path.resolve().as_posix()] = bindings.sha256_bytes(path.read_bytes())
    part = CoveragePart(
        part_id,
        {
            "attempt_id": attempt_id,
            "source_commit": source[1],
            "source_tree": source[2],
            "repository_root": root.resolve().as_posix(),
        },
        dict(capture.input_digests),
        capture.commands,
        identities,
        dict(capture.projection),
        bindings.sha256_bytes(rfc8785.dumps(cast(Any, capture.projection))),
        (),
        {name: path.resolve().as_posix() for name, path in capture.records.items()},
    )
    replay = importlib.import_module("kamerton_quality.coverage_evidence.coverage_part_replay")
    commands = replay.authenticated_commands(part)
    command_ids = dependencies.require_part_commands(root, part_id, commands, scope=scope)
    part = replace(part, commands=commands, command_ids=command_ids)
    actual_inputs = replay.part_inputs(part, root, for_reuse=False, scope=scope)
    if capture.input_digests and dict(capture.input_digests) != dict(actual_inputs):
        raise bindings.CoverageArtifactError("captured input closure differs")
    part = replace(part, input_digests=actual_inputs)
    projection = replay.replay_part(part, root, scope=scope)
    if capture.projection and projection != capture.projection:
        raise bindings.CoverageArtifactError("captured projection differs from raw replay")
    part = replace(
        part,
        projection=projection,
        projection_sha256=bindings.sha256_bytes(rfc8785.dumps(cast(Any, projection))),
    )
    validate_part(
        part,
        part.input_digests,
        root=root,
        current_runtime=replay._source_proof(part),
        scope=scope,
    )
    return part


def _part_counts(value: object) -> CoverageCounts:
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    source = importlib.import_module("kamerton_quality.coverage_core.coverage_source")
    names = ("covered_statements", "total_statements", "covered_branches", "total_branches")
    required = source.counts_document(source.CoverageCounts(0, 0, 0, 0))
    if not isinstance(value, dict) or set(value) != set(required):
        raise bindings.CoverageArtifactError("coverage part counts are incomplete")
    numbers = tuple(value.values())
    if any(type(number) is not int or number < 0 for number in numbers):
        raise bindings.CoverageArtifactError("coverage part counts are invalid")
    counts = source.CoverageCounts(*(value[name] for name in names))
    if (
        counts.covered_statements > counts.total_statements
        or counts.covered_branches > counts.total_branches
    ):
        raise bindings.CoverageArtifactError("coverage part covered units exceed denominator")
    if value != source.counts_document(counts):
        raise bindings.CoverageArtifactError("coverage part unit totals differ")
    return cast("CoverageCounts", counts)


def _part_file(
    row: object, expected: Mapping[str, CensusFile], seen: set[str]
) -> tuple[CensusFile, CoverageCounts]:
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    if not isinstance(row, dict) or not isinstance(row.get("path"), str):
        raise bindings.CoverageArtifactError("coverage part file is invalid")
    path = row["path"]
    source = expected.get(path)
    if (
        source is None
        or path in seen
        or row.get("owner") != source.owner
        or row.get("source_sha256") != source.sha256
    ):
        raise bindings.CoverageArtifactError("coverage part source or ownership differs")
    seen.add(path)
    return source, _part_counts(row.get("counts"))


def part_contribution(
    part: CoveragePart, sources: Sequence[CensusFile], engine_ids: Sequence[str]
) -> CoverageContribution:
    """Reconstruct an adapter's file projection against the current exact source census."""
    source_api = importlib.import_module("kamerton_quality.coverage_core.coverage_source")
    return cast("CoverageContribution", source_api.part_contribution(part, sources, engine_ids))


def join_part_reports(
    parts: Sequence[CoveragePart],
    request: PartJoinRequest,
    *,
    fresh: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    """Combine independently authenticated projections; run the ordinary unchanged floor judge."""
    replay = importlib.import_module("kamerton_quality.coverage_evidence.coverage_part_replay")
    replay.authenticate_join_request(request)
    replay.require_part_policy(request.repository_root)
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")
    root, inputs, sources = request.repository_root, request.input_digests, request.sources
    engine_ids, decision = request.engine_ids, request.decision
    indexed = {part.part_id: part for part in parts}
    if (
        len(indexed) != len(parts)
        or set(indexed) != set(inputs)
        or set(sources) != set(inputs)
        or not {"python", "tooling", "integrity"} <= indexed.keys()
        or not fresh <= indexed.keys()
    ):
        raise bindings.CoverageArtifactError("coverage part census is missing or duplicated")
    for part in parts:
        validate_part(part, inputs[part.part_id], root=root)
    python_parts = importlib.import_module("kamerton_quality.coverage_part_data.python_parts")
    python = python_parts.merged_python_parts(
        root, tuple(indexed[name] for name in ("python", "tooling")), sources["python"], engine_ids
    )
    contributions = tuple(
        sorted(
            (
                part_contribution(part, sources[part.part_id], engine_ids)
                for part in parts
                if part.part_id not in {"python", "tooling", "integrity"}
            ),
            key=lambda item: item.language_id,
        )
    )
    result = gate.evaluate_raw_report(
        root,
        gate.PythonRawReports(
            python.merged, python.canonical_suite, python.judged_report, decision
        ),
        sources["python"],
        engine_ids,
        contributions,
    )
    components = importlib.import_module("kamerton_quality.coverage_core.coverage_components")
    components.verify_component_floors(root, decision, result)
    if result.get("status") != "passed":
        raise gate.CoverageError("COV001_COMPONENT_BELOW", "component coverage threshold failed")
    return {
        "schema": "kamerton.coverage-part-report/v1",
        "status": "passed",
        "result": result,
        "refusals": dict(request.refusals),
        "parts": [
            replay.part_report_record(part, fresh=part.part_id in fresh)
            for part in sorted(parts, key=lambda item: item.part_id)
        ],
    }


def _generated_julia_coverage(root: Path, record: str) -> bool:
    """Match Julia's existing regular source-adjacent PID counter convention only."""
    if not record.startswith("?? src/julia/"):
        return False
    relative = record[3:]
    if any(part in {"", ".", ".."} for part in relative.split("/")):
        return False
    matched = re.fullmatch(r"(.*\.jl)\.[0-9]+\.cov", Path(relative).name)
    if matched is None:
        return False
    output = root.resolve() / relative
    source = output.with_name(matched[1])
    return all(
        not candidate.is_symlink() and candidate.is_file() and candidate.resolve() == candidate
        for candidate in (output, source)
    )


def reuse_source_identity(root: Path, git: Path) -> tuple[list[str], tuple[str, ...]]:
    """Read this worktree's exact Git source and status, not a containing checkout's HEAD."""
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")

    result = subprocess.run(
        (git.as_posix(), "rev-parse", "--show-toplevel", "HEAD", "HEAD^{tree}"),
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    source = result.stdout.splitlines()
    if (
        result.returncode
        or len(source) != bindings._SOURCE_IDENTITY_COUNT
        or Path(source[0]).resolve() != root.resolve()
    ):
        raise bindings.CoverageArtifactError("reuse source identity is unavailable")
    dirty = subprocess.run(
        (git.as_posix(), "status", "--porcelain", "-z", "--untracked-files=all"),
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if dirty.returncode:
        raise bindings.CoverageArtifactError("reuse source is not clean")
    return source, tuple(
        record
        for record in dirty.stdout.split("\0")
        if record and not _generated_julia_coverage(root, record)
    )


def reuse_runtime_identity(
    root: Path, hosts: Mapping[str, Path], python_version: str
) -> Mapping[str, object]:
    """Bind selected host locations/bytes and runtime pins without discarding external paths."""
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")

    return {
        "python_version": python_version,
        "global_json_sha256": bindings.sha256_bytes((root / "global.json").read_bytes()),
        "hosts": {
            name: {
                "path": path.relative_to(root.resolve()).as_posix()
                if path.is_relative_to(root.resolve())
                else path.as_posix(),
                "sha256": bindings.sha256_bytes(path.read_bytes()),
            }
            for name, path in hosts.items()
        },
    }


def validate_generated_context(root: Path, directory: Path, context: Mapping[str, object]) -> None:
    """Confine an untracked publication to this invocation's census and execution context.

    Directory/checksum validation precedes this join. This does not grant test reuse:
    the existing current-generation verifier still authenticates every live input/receipt.
    """
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")

    documents: list[Mapping[str, object]] = []
    for path in (root / "build/coverage/census.json", directory / "coverage-report.json"):
        if path.is_symlink() or not path.is_file():
            raise bindings.CoverageArtifactError("generated coverage context is not regular")
        content = path.read_bytes()
        try:
            document = bindings._object(
                loads_unique_json(content.decode("utf-8")), "generated context"
            )
        except (UnicodeError, StrictJsonError) as error:
            raise bindings.CoverageArtifactError("generated coverage context is invalid") from error
        if content != rfc8785.dumps(cast(Any, document)):
            raise bindings.CoverageArtifactError("generated coverage context is not canonical")
        documents.append(document)
    census, report = documents
    digests = bindings._object(census.get("input_digests"), "invocation input digests")
    semantic = {key: value for key, value in context.items() if key != "local_environment_sha256"}
    integrity = bindings._object(report.get("integrity_receipts"), "generated integrity")
    execution = bindings._object(integrity.get("execution"), "generated execution")
    receipt = bindings._object(execution.get("document"), "generated receipt")
    if (
        directory.name != bindings.sha256_bytes(rfc8785.dumps(cast(Any, digests)))
        or census.get("coverage_input_sha256") != directory.name
        or report.get("coverage_input_sha256") != directory.name
        or report.get("input_digests") != digests
        or digests.get("test_execution_context_sha256")
        != bindings.sha256_bytes(rfc8785.dumps(cast(Any, semantic)))
        or report.get("status") != "passed"
        or execution.get("status") != "passed"
        or receipt.get("status") != "passed"
        or receipt.get("coverage_input_sha256") != directory.name
        or receipt.get("test_reuse_context") != context
        or execution.get("sha256") != bindings.sha256_bytes(rfc8785.dumps(cast(Any, receipt)))
    ):
        raise bindings.CoverageArtifactError("generated coverage invocation/context differs")
