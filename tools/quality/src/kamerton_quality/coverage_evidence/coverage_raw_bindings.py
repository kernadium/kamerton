"""Low-level raw coverage report paths and identity bindings."""

from __future__ import annotations

import hashlib
import platform
import shutil
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol, cast

import rfc8785
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from . import coverage_raw_reuse as _coverage_raw_reuse


def authenticated_source_environment(root: Path, runner: Mapping[str, str]) -> Mapping[str, str]:
    """Bind a producer child to this clean worktree rather than ambient source identity claims."""
    host = shutil.which("git", path=runner.get("PATH", ""))
    if host is None:
        raise CoverageArtifactError("source Git host is unavailable")
    source, records = _coverage_raw_reuse.reuse_source_identity(
        root, Path(host).resolve(strict=True)
    )
    if records:
        raise CoverageArtifactError("source worktree is not clean")
    values = {"KAMERTON_SOURCE_COMMIT": source[1], "KAMERTON_SOURCE_TREE": source[2]}
    for name, value in values.items():
        if name in runner and runner[name] != value:
            raise CoverageArtifactError("caller source identity differs from worktree")
    return values


PYTHON_RAW_PATH = "build/coverage/python/coverage.json"
PYTHON_CANONICAL_SUITE_RAW_PATH = "build/coverage/python/canonical-suite-coverage.json"
DOTNET_RAW_PATH = "build/coverage/dotnet/coverlet.json"
RUST_RAW_PATH = "build/coverage/rust/llvm-cov.json"
CPP_RAW_PATH = "build/coverage/cpp/llvm-cov.json"
JULIA_RAW_PATH = "build/coverage/julia/coverage.info"
JULIA_RETAINED_NAME = "julia-native-lcov.info"
JULIA_COLLECTION_COMMAND_ID = "julia_native_lcov"
JULIA_BRIDGE_RAW_PATH = "build/coverage/julia-reactant-bridge/llvm-cov.json"
JULIA_BRIDGE_RETAINED_NAME = "julia-reactant-bridge-llvm-cov.json"
JULIA_BRIDGE_COLLECTION_COMMAND_ID = "julia_reactant_bridge_llvm_cov_json"
PYTHON_CLI_INPUT = f"python={PYTHON_RAW_PATH}"
PYTHON_CANONICAL_SUITE_CLI_INPUT = f"python_canonical_suite={PYTHON_CANONICAL_SUITE_RAW_PATH}"
DOTNET_CLI_INPUT = f"dotnet={DOTNET_RAW_PATH}"
PYTHON_RETAINED_NAME = "python-coverage.json"
PYTHON_CANONICAL_SUITE_RETAINED_NAME = "python-canonical-suite-coverage.json"
DOTNET_RETAINED_NAME = "dotnet-coverlet.json"
RUST_RETAINED_NAME = "rust-llvm-cov.json"
CPP_RETAINED_NAME = "cpp-llvm-cov.json"
CPP_COLLECTION_COMMAND_ID = "cpp_llvm_cov_json"
PYTHON_COVERAGE_ADAPTER_VERSION = 1
PYTHON_CANONICAL_SUITE_COMMAND_ID = "python_canonical_suite_coverage_json"
_CANONICAL_SUITE = "python_canonical_suite"
_SOURCE_IDENTITY_COUNT = 3

_RAW_PATHS = {
    "cpp": CPP_RAW_PATH,
    "dotnet": DOTNET_RAW_PATH,
    "python": PYTHON_RAW_PATH,
    _CANONICAL_SUITE: PYTHON_CANONICAL_SUITE_RAW_PATH,
    "rust": RUST_RAW_PATH,
    "julia": JULIA_RAW_PATH,
    "julia_reactant_bridge": JULIA_BRIDGE_RAW_PATH,
}


class CoverageArtifactError(ValueError):
    rule_id = "COV001_INVALID_INPUT"


def nonreportable_source[Source](
    row: object,
    production: Mapping[str, Source],
    manifest: Path,
    error_type: type[ValueError],
) -> Source:
    """Resolve path-only compiler membership without weakening the live source census."""
    record = row if isinstance(row, dict) else {}
    raw_path = record.get("path")
    reason = record.get("reason", "compiler emits no executable mapping")
    if (
        set(record) not in ({"path"}, {"path", "reason"})
        or not isinstance(raw_path, str)
        or raw_path not in production
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise error_type(
            f"Invalid nonreportable membership row for {raw_path!r} in {manifest}. "
            "Compiler-absent membership must resolve to the current production census so "
            "executable code cannot disappear from the denominator. Fix the path or optional "
            f"short reason in {manifest} using only path/reason fields; "
            "do not add byte pins, drop production sources, or "
            "invent compiler absence. This invariant is non-waivable; membership changes "
            "require the actual compiler/export checks."
        )
    return production[raw_path]


class _PathedSource(Protocol):
    @property
    def path(self) -> str: ...


def load_nonreportable_manifest[Source: _PathedSource](
    path: Path,
    production: Mapping[str, Source],
    error_type: type[ValueError],
    *,
    trailing_newline: bool,
) -> tuple[Source, ...]:
    """Load one canonical revision-1 compiler-nonreportable manifest against the live census."""
    if path.is_symlink() or not path.is_file():
        raise error_type("nonreportable source manifest is not a regular file")
    try:
        raw_bytes = path.read_bytes()
        document = loads_unique_json(raw_bytes.decode("utf-8"))
        canonical_bytes = rfc8785.dumps(cast(Any, document))
    except (OSError, UnicodeError, StrictJsonError, rfc8785.CanonicalizationError) as error:
        raise error_type("nonreportable source manifest is invalid") from error
    expected = canonical_bytes + b"\n" if trailing_newline else canonical_bytes
    if expected != raw_bytes:
        raise error_type("nonreportable source manifest is not canonical")
    if not isinstance(document, dict) or set(document) != {"files", "revision"}:
        raise error_type("nonreportable source manifest fields differ")
    raw_files = document.get("files")
    revision = document.get("revision")
    if type(revision) is not int or revision != 1 or not isinstance(raw_files, list):
        raise error_type("nonreportable source manifest revision differs")
    rows = [nonreportable_source(raw_row, production, path, error_type) for raw_row in raw_files]
    paths = [row.path for row in rows]
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise error_type("nonreportable source rows are not unique and sorted")
    return tuple(rows)


def load_raw_json_object(
    path: Path,
    *,
    label: str,
    missing_error: type[ValueError],
    invalid_error: type[ValueError],
) -> tuple[bytes, Mapping[str, object]]:
    """Read raw UTF-8 strict JSON bytes from one regular report file as a JSON object."""
    if path.is_symlink() or not path.is_file():
        raise missing_error(f"{label} is not a regular file")
    try:
        raw_bytes = path.read_bytes()
        document = loads_unique_json(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeError, StrictJsonError) as error:
        raise invalid_error(f"{label} is not strict JSON") from error
    if not isinstance(document, dict) or not all(isinstance(key, str) for key in document):
        raise invalid_error(f"{label} must be an object")
    return raw_bytes, cast(Mapping[str, object], document)


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def reused_test_disposition(input_sha256: object, command_id: str) -> Mapping[str, object]:
    """Describe consumed evidence without fabricating a newly executed process exit."""
    return {
        "coverage_command_id": command_id,
        "coverage_input_sha256": input_sha256,
        "coverage_observed_exit": 0,
        "disposition": "reused_successful_coverage",
        "observed_exit": None,
    }


def raw_binding(repository_root: Path, language: str = "python") -> Mapping[str, object]:
    relative = _RAW_PATHS.get(language)
    if relative is None:
        raise CoverageArtifactError(f"unknown coverage language {language}")
    path = repository_root / relative
    if path.is_symlink() or not path.is_file():
        raise CoverageArtifactError(f"{language} coverage output is not regular")
    return binding_for_bytes(language, path.read_bytes())


def binding_for_bytes(language: str, content: bytes) -> Mapping[str, object]:
    relative = _RAW_PATHS.get(language)
    if relative is None:
        raise CoverageArtifactError(f"unknown coverage language {language}")
    return {"byte_count": len(content), "path": relative, "sha256": sha256_bytes(content)}


def require_canonical_suite_raw_absent(repository_root: Path) -> None:
    """Reject a prior canonical-suite report before its protected collection command."""

    raw = repository_root / PYTHON_CANONICAL_SUITE_RAW_PATH
    if raw.exists() or raw.is_symlink():
        raise CoverageArtifactError("canonical-suite coverage output already exists")


def receipt_raw_binding(
    repository_root: Path,
    dotnet_active: bool,
    rust_active: bool = False,
    canonical_suite_active: bool = False,
    extra_languages: Sequence[str] = (),
) -> Mapping[str, object]:
    if set(extra_languages) - {"cpp", "julia"}:
        raise CoverageArtifactError("unknown supplemental coverage language")
    cpp_active, julia_active = "cpp" in extra_languages, "julia" in extra_languages
    python = raw_binding(repository_root)
    if not (dotnet_active or rust_active or canonical_suite_active or cpp_active or julia_active):
        return python
    bindings: dict[str, object] = {"python": python}
    if cpp_active:
        bindings["cpp"] = raw_binding(repository_root, "cpp")
    if canonical_suite_active:
        bindings[_CANONICAL_SUITE] = raw_binding(repository_root, _CANONICAL_SUITE)
    if dotnet_active:
        bindings["dotnet"] = raw_binding(repository_root, "dotnet")
    if rust_active:
        bindings["rust"] = raw_binding(repository_root, "rust")
    if julia_active:
        bindings["julia"] = raw_binding(repository_root, "julia")
        bindings["julia_reactant_bridge"] = raw_binding(repository_root, "julia_reactant_bridge")
    return {name: bindings[name] for name in sorted(bindings)}


def _canonical_suite_binding(repository_root: Path) -> Mapping[str, object]:
    return {_CANONICAL_SUITE: raw_binding(repository_root, _CANONICAL_SUITE)}


def _bind_canonical_suite(
    repository_root: Path, current: Mapping[str, object] | None
) -> Mapping[str, object]:
    if current is not None:
        raise CoverageArtifactError("coverage output was bound before the canonical suite")
    return _canonical_suite_binding(repository_root)


def _bind_merged_python(
    repository_root: Path, current: Mapping[str, object] | None, canonical_suite_active: bool
) -> Mapping[str, object]:
    if not canonical_suite_active:
        return receipt_raw_binding(repository_root, False)
    if current != _canonical_suite_binding(repository_root):
        raise CoverageArtifactError("canonical-suite coverage changed before the merged report")
    return receipt_raw_binding(repository_root, False, canonical_suite_active=True)


def _bind_rust(
    repository_root: Path, current: Mapping[str, object] | None, canonical_suite_active: bool
) -> Mapping[str, object]:
    dotnet_active = isinstance(current, dict) and "dotnet" in current
    expected = receipt_raw_binding(
        repository_root, dotnet_active, canonical_suite_active=canonical_suite_active
    )
    if current is None or expected != current:
        raise CoverageArtifactError("prior coverage output changed before Rust")
    return receipt_raw_binding(repository_root, dotnet_active, True, canonical_suite_active)


def _bind_cpp(repository_root: Path, current: Mapping[str, object] | None) -> Mapping[str, object]:
    if current is None:
        raise CoverageArtifactError("prior coverage output is absent before C++")
    prior = frozenset(current) & {"dotnet", "rust", _CANONICAL_SUITE}
    active = ("dotnet" in prior, "rust" in prior, _CANONICAL_SUITE in prior)
    if receipt_raw_binding(repository_root, *active) != current:
        raise CoverageArtifactError("prior coverage output changed before C++")
    return receipt_raw_binding(repository_root, *active, extra_languages=("cpp",))


def _bind_julia(
    repository_root: Path, current: Mapping[str, object] | None
) -> Mapping[str, object]:
    if current is None:
        raise CoverageArtifactError("prior coverage output is absent before Julia")
    active = tuple(name in current for name in ("dotnet", "rust", _CANONICAL_SUITE, "cpp"))
    if (
        receipt_raw_binding(
            repository_root,
            active[0],
            active[1],
            active[2],
            extra_languages=("cpp",) if active[3] else (),
        )
        != current
    ):
        raise CoverageArtifactError("prior coverage output changed before Julia")
    prior = dict(current) if any(active) else {"python": current}
    return dict(sorted({**prior, "julia": raw_binding(repository_root, "julia")}.items()))


def _bind_julia_bridge(
    repository_root: Path, current: Mapping[str, object] | None
) -> Mapping[str, object]:
    if current is None or "julia" not in current:
        raise CoverageArtifactError("native Julia output absent before bridge")
    prior = {key: value for key, value in current.items() if key != "julia"}
    active = tuple(name in prior for name in ("dotnet", "rust", _CANONICAL_SUITE, "cpp"))
    if (
        _bind_julia(
            repository_root,
            receipt_raw_binding(
                repository_root,
                active[0],
                active[1],
                active[2],
                extra_languages=("cpp",) if active[3] else (),
            ),
        )
        != current
    ):
        raise CoverageArtifactError("prior coverage output changed before bridge")
    return dict(
        sorted(
            {
                **current,
                "julia_reactant_bridge": raw_binding(repository_root, "julia_reactant_bridge"),
            }.items()
        )
    )


def updated_raw_binding(
    repository_root: Path,
    command_id: object,
    current: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    """Bind each raw report after its command; every later step requires the earlier ones unchanged.

    Bind the canonical suite's report first, then merged Python, .NET and Rust. Each binding
    includes the canonical-suite binding. Re-read all of them before binding the C++ export.
    """

    late = {
        CPP_COLLECTION_COMMAND_ID: _bind_cpp,
        JULIA_COLLECTION_COMMAND_ID: _bind_julia,
        JULIA_BRIDGE_COLLECTION_COMMAND_ID: _bind_julia_bridge,
    }
    if isinstance(command_id, str) and command_id in late:
        return late[command_id](repository_root, current)
    if command_id == PYTHON_CANONICAL_SUITE_COMMAND_ID:
        return _bind_canonical_suite(repository_root, current)
    canonical_suite_active = isinstance(current, dict) and _CANONICAL_SUITE in current
    if command_id == "python_coverage_json":
        return _bind_merged_python(repository_root, current, canonical_suite_active)
    if command_id == "rust_llvm_cov_json":
        return _bind_rust(repository_root, current, canonical_suite_active)
    if command_id != "dotnet_coverlet_tensorpack_json":
        return current
    python_bindings = receipt_raw_binding(
        repository_root, False, canonical_suite_active=canonical_suite_active
    )
    if current is None or python_bindings != current:
        raise CoverageArtifactError("Python coverage changed before .NET")
    return receipt_raw_binding(repository_root, True, canonical_suite_active=canonical_suite_active)


def _python_identity(
    path: str, retained_name: str, raw_bytes: bytes, semantic_sha256: str
) -> Mapping[str, object]:
    return {
        "adapter_version": PYTHON_COVERAGE_ADAPTER_VERSION,
        "path": path,
        "raw_sha256": sha256_bytes(raw_bytes),
        "retained_name": retained_name,
        "semantic_sha256": semantic_sha256,
    }


def normalized_raw_identities(
    python_raw_bytes: bytes,
    python_semantic_sha256: str,
    canonical_suite: tuple[bytes, str] | None = None,
) -> Mapping[str, object]:
    """Identify the merged Python report and, when retained, the canonical suite's own report.

    ``canonical_suite`` is the canonical-suite raw bytes and semantic SHA-256 under the same Python
    adapter projection as the merged report.
    """

    identities: dict[str, object] = {
        "python": _python_identity(
            PYTHON_RAW_PATH, PYTHON_RETAINED_NAME, python_raw_bytes, python_semantic_sha256
        )
    }
    if canonical_suite is not None:
        identities[_CANONICAL_SUITE] = _python_identity(
            PYTHON_CANONICAL_SUITE_RAW_PATH, PYTHON_CANONICAL_SUITE_RETAINED_NAME, *canonical_suite
        )
    return identities


def with_dotnet_raw_identity(
    identities: Mapping[str, object],
    raw_bytes: bytes,
    semantic_sha256: str,
    adapter_version: int,
    tool_version: str,
) -> Mapping[str, object]:
    return {
        **identities,
        "dotnet": {
            "adapter_version": adapter_version,
            "path": DOTNET_RAW_PATH,
            "raw_sha256": sha256_bytes(raw_bytes),
            "retained_name": DOTNET_RETAINED_NAME,
            "semantic_sha256": semantic_sha256,
            "tool_version": tool_version,
        },
    }


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise CoverageArtifactError(f"{label} is not an object")
    return cast(Mapping[str, object], value)


def observed_tool_versions(
    python_coverage_version: object, raw_report_identities: Mapping[str, object]
) -> Mapping[str, object]:
    observed: dict[str, object] = {
        "coverage": python_coverage_version,
        "pytest": metadata.version("pytest"),
        "python_implementation": platform.python_implementation(),
        "python": platform.python_version(),
        "rfc8785": metadata.version("rfc8785"),
    }
    if "dotnet" in raw_report_identities:
        dotnet = _object(raw_report_identities["dotnet"], ".NET raw identity")
        observed["coverlet_msbuild"] = dotnet.get("tool_version")
        observed["dotnet_coverage_adapter"] = dotnet.get("adapter_version")
    return observed


def normalized_semantic_projection(content: bytes) -> bytes:
    """Project a normalized report for semantic replay and cross-role equality."""

    try:
        document = loads_unique_json(content.decode("utf-8", errors="strict"))
    except (StrictJsonError, UnicodeError) as error:
        raise CoverageArtifactError("normalized report is invalid") from error
    normalized = dict(_object(document, "normalized report"))
    normalized.pop("local_attestations", None)
    execution = dict(_object(normalized.get("execution"), "normalized execution"))
    boundary = dict(_object(execution.get("self_verifying_command"), "verify command"))
    boundary.pop("observed_exit", None)
    execution["self_verifying_command"] = boundary
    normalized["execution"] = execution
    if "raw_reports" in normalized:
        raw_reports = dict(_object(normalized["raw_reports"], "normalized raw reports"))
        normalized["raw_reports"] = {
            language: {
                key: value
                for key, value in _object(identity, f"{language} raw identity").items()
                if key != "raw_sha256"
            }
            for language, identity in raw_reports.items()
        }
    if "integrity_receipts" in normalized:
        receipts = dict(_object(normalized["integrity_receipts"], "integrity receipts"))
        execution_receipt = dict(_object(receipts.get("execution"), "execution integrity receipt"))
        execution_document = dict(
            _object(execution_receipt.get("document"), "execution receipt document")
        )
        if "test_reuse_context" in execution_document:
            context = dict(_object(execution_document["test_reuse_context"], "reuse context"))
            context.pop("local_environment_sha256", None)
            execution_document["test_reuse_context"] = context
        raw_coverage = dict(
            _object(execution_document.get("raw_coverage"), "execution raw coverage")
        )
        execution_document["raw_coverage"] = {
            language: {
                key: value
                for key, value in _object(identity, f"{language} execution raw identity").items()
                if key != "raw_sha256"
            }
            for language, identity in raw_coverage.items()
        }
        execution_receipt["document"] = execution_document
        execution_receipt["sha256"] = sha256_bytes(rfc8785.dumps(cast(Any, execution_document)))
        receipts["execution"] = execution_receipt
        normalized["integrity_receipts"] = receipts
    return rfc8785.dumps(cast(Any, normalized))


def validate_output_root(repository_root: Path, output_root: Path) -> None:
    expected_root = repository_root / "build/coverage/results"
    if output_root != expected_root:
        raise CoverageArtifactError("coverage evidence output root differs")
    for relative in ("build", "build/coverage"):
        ancestor = repository_root / relative
        if ancestor.is_symlink() or (ancestor.exists() and not ancestor.is_dir()):
            raise CoverageArtifactError(f"unsafe evidence ancestor {relative}")
    if output_root.is_symlink() or (output_root.exists() and not output_root.is_dir()):
        raise CoverageArtifactError("unsafe coverage evidence root")


reuse_source_identity = _coverage_raw_reuse.reuse_source_identity
reuse_runtime_identity = _coverage_raw_reuse.reuse_runtime_identity
validate_generated_context = _coverage_raw_reuse.validate_generated_context
