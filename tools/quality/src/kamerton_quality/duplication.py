"""Shared CPD/jscpd development delta against an explicit Git merge base.

With ``--pre-push`` the gate instead checks the whole snapshot before the push.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from .coverage_execution.coverage_environment_hosts import selected_test_executable
from .duplication_rules.cpp_declaration_surface import declaration_groups
from .duplication_rules.duplication_comparison import (
    comparison_analysis,
    current_intervals,
    emit_comparison,
)
from .duplication_rules.duplication_filters import (
    cpp_jscpd_code_groups,
    import_block_groups,
    numeric_table_groups,
    production_groups_with_counts,
)
from .duplication_rules.duplication_parallel import (
    DEFAULT_WORKERS,
    SCANNER_THREADS,
    ScanTarget,
    assemble_scan,
    bounded_cpd_prefix,
    execute_language_tasks,
    target_tasks,
)
from .duplication_rules.duplication_reports import (
    DUPLICATION_GUIDANCE,
    EXCEPTIONS_PATH,
    CloneSite,
    DuplicationError,
    applicable_processing_errors,
    cpd_groups,
    detector_provenance,
    jscpd_groups,
    occurrence_entries,
    scanner_token_counts,
    union_groups,
)
from .duplication_rules.duplication_tools import (
    DuplicationTools,
    _directory,
    selected_tools,
)
from .duplication_rules.pre_push import emit_pre_push
from .duplication_rules.recorded_exceptions import read_recorded_rows
from .source_audit.source_audit_cpp import CONTROL_PATHS

OWNED_ROOTS = ("canonical-reference", "src", "tools", "tests/conformance")
EXCLUDED_ROOTS = ("vendor", "src/cpp/test/vendor", "build", "docs/evidence")
LANGUAGE_EXTENSIONS = {
    "python": ("py",),
    "cs": ("cs",),
    "rust": ("rs",),
    "cpp": ("c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx", "hip"),
    "julia": ("jl",),
    "mojo": ("mojo",),
}
SOURCE_FORMATS = {"cs": "csharp", "mojo": "python"}
# Named tool shortcomings, never file fingerprints. Remove entries once
# they no longer apply in the scanned tree.
CPD_PROCESSING_ERRORS = {
    "cs": frozenset(
        "src/dotnet/Kamerton." + relative
        for relative in (
            "Educational.Tests/Capability/CapabilityQueryTestContext.cs",
            "Educational.Tests/Configuration/ConfigurationCodecTests.cs",
            "Educational.Tests/Protocol/ProtocolJsonTests.cs",
            "Educational.Tests/Runner/RunnerPublicationTests.cs",
            "Educational.Tests/Runner/RunnerTests.cs",
            "Educational.Tests/Runner/RunnerVerbValidationTests.cs",
            "OptimizerSupport/OptimizerQ8Codebooks.cs",
            "Optimized.Tests/OptimizedRunnerOperationTests.cs",
        )
    ),
    "rust": frozenset(("src/rust/contracts/src/v1/canonical_json.rs",)),
}


def _git(root: Path, *arguments: str) -> bytes:
    git = selected_test_executable(root, "git")
    result = subprocess.run(
        (git, "--no-optional-locks", "--literal-pathspecs", *arguments),
        cwd=root,
        capture_output=True,
        check=False,
        shell=False,
        timeout=30,
    )
    if result.returncode:
        raise DuplicationError("tracked-source discovery failed: " + result.stderr.decode("utf-8"))
    return result.stdout


def _source_paths(payload: bytes) -> dict[str, tuple[str, ...]]:
    """Select maintained tracked sources per language.

    The copy check does not scan the C++ source audit's negative-control fixtures
    (`src/cpp/test/source_budget_control.cpp` and `src/cpp/test/control_statement_violation.cpp`,
    the audit's CONTROL_PATHS). They exist to break the source rules on purpose.
    """
    selected: dict[str, list[str]] = {language: [] for language in LANGUAGE_EXTENSIONS}
    extensions = {
        extension: language
        for language, values in LANGUAGE_EXTENSIONS.items()
        for extension in values
    }
    for raw in payload.split(b"\0"):
        if not raw:
            continue
        relative = raw.decode("utf-8")
        if relative in CONTROL_PATHS:
            continue
        path = Path(relative)
        language = extensions.get(path.suffix.removeprefix("."))
        if language is None or any(relative.startswith(prefix + "/") for prefix in EXCLUDED_ROOTS):
            continue
        if not any(relative.startswith(prefix + "/") for prefix in OWNED_ROOTS):
            raise DuplicationError(f"uncovered maintained source root: {relative}")
        if path.is_absolute() or ".." in path.parts or "\n" in relative or "," in relative:
            raise DuplicationError(f"source is not a regular canonical tracked input: {relative}")
        selected[language].append(relative)
    return {language: tuple(sorted(paths)) for language, paths in selected.items()}


def discover_sources(root: Path) -> dict[str, tuple[str, ...]]:
    """Actual tracked maintained sources; unknown owned roots never silently disappear."""
    selected = _source_paths(_git(root, "ls-files", "-z"))
    present: dict[str, list[str]] = {language: [] for language in selected}
    for language, paths in selected.items():
        for relative in paths:
            source = root / relative
            if not source.exists() and not source.is_symlink():
                continue  # An ordinary tracked deletion is absent from the current scan.
            if source.is_symlink() or not source.is_file() or source.resolve(strict=True) != source:
                raise DuplicationError(
                    f"source is not a regular canonical tracked input: {relative}"
                )
            source.read_text(encoding="utf-8")
            present[language].append(relative)
    return {language: tuple(paths) for language, paths in present.items()}


def comparison_snapshot(
    root: Path, output: Path, comparison_ref: str
) -> tuple[str, dict[str, tuple[str, ...]]]:
    """Materialize source bytes only; never import or execute historical implementations."""
    revision = _git(root, "rev-parse", "--verify", "--end-of-options", comparison_ref + "^{commit}")
    commit = (
        _git(root, "merge-base", "HEAD", revision.decode("ascii").strip()).decode("ascii").strip()
    )
    census = _source_paths(_git(root, "ls-tree", "-r", "--name-only", "-z", commit))
    expected = {path for paths in census.values() for path in paths}
    if not expected:
        raise DuplicationError("comparison merge base has no maintained source inputs")
    if output.is_symlink() or any(output.iterdir()):
        raise DuplicationError("comparison snapshot requires an empty regular directory")
    payload = _git(root, "archive", "--format=tar", commit, "--", *sorted(expected))
    retained: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or member.name not in expected or member.name in retained:
                raise DuplicationError("comparison archive differs from maintained regular inputs")
            stream = archive.extractfile(member)
            if stream is None:
                raise DuplicationError("comparison archive source bytes are missing")
            destination = output / member.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(stream.read())
            destination.read_text(encoding="utf-8")
            retained.add(member.name)
    if retained != expected:
        raise DuplicationError("comparison snapshot omitted maintained source inputs")
    return commit, census


def comparison_hunks(root: Path, comparison_commit: str) -> dict[str, tuple[tuple[int, ...], ...]]:
    """Both sides of ordinary zero-context Git diffs, without rename inference."""
    changed = _git(root, "diff", "--name-only", "-z", "--no-renames", comparison_commit, "--")
    selected = set().union(*map(set, _source_paths(changed).values()))
    result: dict[str, tuple[tuple[int, ...], ...]] = {}
    for path in sorted(selected):
        payload = _git(
            root,
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--text",
            "--unified=0",
            comparison_commit,
            "--",
            path,
        ).decode("utf-8")
        result[path] = tuple(
            tuple(int(part) if part is not None else 1 for part in match.groups())
            for match in re.finditer(
                r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", payload, re.MULTILINE
            )
        )
    return result


def changed_lines(root: Path, comparison_commit: str) -> dict[str, tuple[tuple[int, int], ...]]:
    return current_intervals(comparison_hunks(root, comparison_commit))


def _run(argv: tuple[str, ...], root: Path, accepted: set[int]) -> None:
    result = subprocess.run(argv, cwd=root, check=False, shell=False, timeout=300)
    if result.returncode not in accepted:
        raise DuplicationError(f"duplication scanner exited {result.returncode}: {argv[0]}")


def _cpd_inputs(root: Path, output: Path, paths: tuple[str, ...]) -> tuple[str, dict[str, str]]:
    """CPD's fixed C++ extension list omits HIP; mirror only the filename, never source bytes."""
    inputs = []
    aliases: dict[str, str] = {}
    for relative in paths:
        original = root / relative
        selected = original
        if original.suffix == ".hip":
            selected = output / "cpp-hip-inputs" / (relative + ".cpp")
            selected.parent.mkdir(parents=True, exist_ok=True)
            payload = original.read_bytes()
            selected.write_bytes(payload)
            if hashlib.sha256(selected.read_bytes()).digest() != hashlib.sha256(payload).digest():
                raise DuplicationError("HIP filename mirror differs from original source bytes")
            aliases[str(selected)] = str(original)
        inputs.append(str(selected))
    return "\n".join(inputs) + "\n", aliases


def _jscpd_command(
    root: Path, output: Path, tools: DuplicationTools, language: str, paths: tuple[str, ...]
) -> tuple[str, ...]:
    source_format = SOURCE_FORMATS.get(language, language)
    maximum = max((root / path).stat().st_size for path in paths) + 1
    return (
        str(tools.jscpd),
        "--config",
        str(output / f"{language}-jscpd.json"),
        "--absolute",
        "--no-gitignore",
        "--min-tokens",
        "75",
        "--min-lines",
        "1",
        "--kind",
        "exact",
        "--format",
        source_format,
        "--formats-exts",
        source_format + ":" + ",".join(LANGUAGE_EXTENSIONS[language]),
        "--max-size",
        str(maximum),
        "--reporters",
        "json",
        "--output",
        str(output / f"{language}-jscpd"),
        "--workers",
        str(SCANNER_THREADS),
        *(str(root / path) for path in paths),
    )


def _cpd_command(
    tools: DuplicationTools, language: str, file_list: Path, report: Path
) -> tuple[str, ...]:
    return (
        *bounded_cpd_prefix(tools.cpd),
        "cpd",
        "--language",
        language,
        "--minimum-tokens",
        "75",
        "--ignore-identifiers",
        "--ignore-literals",
        "--no-skip-blocks",
        "--no-fail-on-error",
        "--file-list",
        str(file_list),
        "--format",
        "xml",
        "--report-file",
        str(report),
    )


def scan_language(
    root: Path, output: Path, tools: DuplicationTools, language: str, paths: tuple[str, ...]
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
    source_format = SOURCE_FORMATS.get(language, language)
    expected = set(paths)
    reports: list[frozenset[CloneSite]] = []
    primary: tuple[frozenset[CloneSite], ...] = ()
    summary: dict[str, Any] = {
        "language": language,
        "selected_sources": len(paths),
        "production_clone_occurrences": 0,
        "test_clone_occurrences": 0,
        "import_block_occurrences": 0,
        "numeric_table_occurrences": 0,
    }
    if not paths:
        return (), {**summary, "cpd": "no_inputs", "jscpd": "no_inputs"}
    if language == "mojo":
        summary["cpd"] = "unsupported_language; no renamed-clone qualification"
    else:
        file_list = output / f"{language}-sources.txt"
        inputs, aliases = _cpd_inputs(root, output, paths)
        file_list.write_text(inputs, encoding="utf-8")
        report = output / f"{language}-cpd.xml"
        _run(_cpd_command(tools, language, file_list, report), root, {0, 4})
        known = CPD_PROCESSING_ERRORS.get(language, frozenset())
        allowed_errors = applicable_processing_errors(root, language, expected, known)
        primary = cpd_groups(report.read_bytes(), root, expected, aliases, allowed_errors)
        reports.extend(primary)
        summary["cpd"] = (
            "complete_selected_census_with_named_processing_errors"
            if allowed_errors
            else "complete_selected_census"
        )
        summary["cpd_processing_errors"] = sorted(allowed_errors)
        summary["cpd_inapplicable_error_paths"] = sorted(
            known.intersection(expected) - allowed_errors
        )
    config = output / f"{language}-jscpd.json"
    config.write_text("{}\n", encoding="utf-8")
    destination = output / f"{language}-jscpd"
    _run(_jscpd_command(root, output, tools, language, paths), root, {0})
    payload = (destination / "jscpd-report.json").read_bytes()
    secondary = jscpd_groups(payload, root, expected, source_format)
    reports.extend(secondary)
    document = json.loads(payload)
    summary["jscpd"] = "exact_source_format_only"
    summary["jscpd_eligible_sources"] = document["statistics"]["total"]["sources"]
    summary["jscpd_census_note"] = "tool statistics omit below-75-token inputs"
    groups, counts = production_groups_with_counts(root, language, union_groups(reports))
    if language == "cpp":
        groups = cpp_jscpd_code_groups(root, groups, primary)
    groups, summary["import_block_occurrences"] = import_block_groups(root, language, groups)
    groups, summary["numeric_table_occurrences"] = numeric_table_groups(root, language, groups)
    if language == "cpp":
        groups = declaration_groups(root, groups)
    summary["_detectors"] = detector_provenance(root, language, primary, secondary, groups)
    summary.update(counts)
    return occurrence_entries(root, language, groups, scanner_token_counts(reports)), summary


def _target_commit(target: ScanTarget) -> str:
    return target.source_commit or _git(target.root, "rev-parse", "HEAD").decode("ascii").strip()


def scan_target(
    target: ScanTarget,
    *,
    tools: DuplicationTools | None = None,
    max_workers: int = DEFAULT_WORKERS,
) -> dict[str, Any]:
    """Scan every language partition of one target with bounded parallelism."""
    resolved = tools or selected_tools(target.root)
    results = execute_language_tasks(
        target_tasks("scan", target), resolved, scan_language, max_workers=max_workers
    )
    return assemble_scan(
        target, results, tag="scan", commit=_target_commit(target), scope=OWNED_ROOTS
    )


def scan(
    root: Path,
    output: Path,
    *,
    tools: DuplicationTools | None = None,
    census: dict[str, tuple[str, ...]] | None = None,
    source_commit: str | None = None,
) -> dict[str, Any]:
    selected = census if census is not None else discover_sources(root)
    return scan_target(ScanTarget(root, output, selected, source_commit), tools=tools)


def scan_comparison(
    before: ScanTarget,
    current: ScanTarget,
    *,
    tools: DuplicationTools,
    max_workers: int = DEFAULT_WORKERS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Scan both merge-base and current trees across one bounded worker pool."""
    tasks = (*target_tasks("before", before), *target_tasks("current", current))
    results = execute_language_tasks(tasks, tools, scan_language, max_workers=max_workers)
    return (
        assemble_scan(
            before, results, tag="before", commit=_target_commit(before), scope=OWNED_ROOTS
        ),
        assemble_scan(
            current, results, tag="current", commit=_target_commit(current), scope=OWNED_ROOTS
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--comparison-ref",
        help="explicit reviewed branch or commit; uses its merge base with HEAD",
    )
    mode.add_argument(
        "--pre-push",
        action="store_true",
        help="whole-snapshot check before the push: every copy must be an approved exception",
    )
    parser.add_argument("--min-tokens", type=int, choices=(75,), required=True)
    arguments = parser.parse_args(argv)
    try:
        root = arguments.repository_root.resolve(strict=True)
        destination = _directory(root, "build/quality/duplication-reports")
        output = Path(tempfile.mkdtemp(prefix="scan-", dir=destination))
        current_output = output / "current"
        current_output.mkdir()
        if arguments.pre_push:
            current = scan(root, current_output)
            current["recorded_rows"] = read_recorded_rows(root, LANGUAGE_EXTENSIONS)
            return emit_pre_push(current, output)
        before_output = output / "before"
        before_output.mkdir()
        with tempfile.TemporaryDirectory(prefix="before-source-", dir=output) as temporary:
            before_root = Path(temporary)
            commit, before_census = comparison_snapshot(root, before_root, arguments.comparison_ref)
            current_census = discover_sources(root)
            tools = selected_tools(root)
            before, actual = scan_comparison(
                ScanTarget(before_root, before_output, before_census, commit),
                ScanTarget(root, current_output, current_census),
                tools=tools,
            )
        actual["recorded_rows"] = read_recorded_rows(root, LANGUAGE_EXTENSIONS)
        hunks = comparison_hunks(root, commit)
        intervals = current_intervals(hunks)
        analysis = comparison_analysis(actual, before, intervals, CPD_PROCESSING_ERRORS, hunks)
        summary = {
            "comparison_commit": commit,
            "before": before,
            "current": actual,
            "changed_lines": intervals,
            **analysis,
            "guidance": DUPLICATION_GUIDANCE,
            "exceptions_record": EXCEPTIONS_PATH,
            "whole_tree_acceptance": "not_claimed; the --pre-push check covers the whole tree",
        }
        return emit_comparison(summary, output)
    except (
        OSError,
        ValueError,
        RuntimeError,
        tarfile.TarError,
        subprocess.TimeoutExpired,
    ) as error:
        print(
            f"duplication gate failed: {error}. "
            "Why: an incomplete scan cannot establish whether copies were added. "
            "Fix: resolve the reported Git, source, tool or resource error and rerun the same "
            "command with its explicit comparison ref; do not change the threshold or filters. "
            f"Exception route: see {EXCEPTIONS_PATH}; an error is not a clean scan, and "
            "no-input statuses are not measurements.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
