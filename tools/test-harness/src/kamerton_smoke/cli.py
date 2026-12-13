"""CLI for the deliberately non-contract smoke runner and verifier."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from .diagnostic import DIAGNOSTIC_RULE_IDS
from .envelope import ENVELOPE_RULE_IDS, SmokeFailure, load_envelope
from .process import PROCESS_RULE_IDS
from .runner import run_smoke
from .verifier import VERIFIER_RULE_IDS, verify_smoke

CLI_HANDLER_NAMES = frozenset({"run", "verify", "selftest"})
ALL_RULE_IDS = ENVELOPE_RULE_IDS | PROCESS_RULE_IDS | DIAGNOSTIC_RULE_IDS | VERIFIER_RULE_IDS

_PARSE_NEGATIVES = {
    "duplicate-file-record": "SMOKE_FILE_RECORDS",
    "duplicate-json-key": "SMOKE_ENVELOPE_JSON",
    "invalid-json": "SMOKE_ENVELOPE_JSON",
    "missing-field": "SMOKE_ENVELOPE_FIELDS",
    "unknown-field": "SMOKE_ENVELOPE_FIELDS",
    "publishable-true": "SMOKE_PUBLISHABLE_FALSE",
    "empty-argv": "SMOKE_ARGV_LITERAL",
    "traversal-working-directory": "SMOKE_WORKING_DIRECTORY",
    "zero-timeout": "SMOKE_TIMEOUT_BOUND",
    "zero-output-bound": "SMOKE_OUTPUT_BOUND",
    "empty-files": "SMOKE_FILE_RECORDS",
    "file-traversal": "SMOKE_FILE_PATH",
    "negative-byte-count": "SMOKE_FILE_BYTE_COUNT",
    "uppercase-sha256": "SMOKE_FILE_SHA256",
    "unsorted-file-record": "SMOKE_FILE_RECORDS",
}
_RUNTIME_NEGATIVES = {
    "child-launch": "SMOKE_CHILD_LAUNCH",
    "child-nonzero": "SMOKE_CHILD_EXIT",
    "child-timeout": "SMOKE_CHILD_TIMEOUT",
    "output-overflow": "SMOKE_OUTPUT_COMPLETE",
    "missing-artifact": "SMOKE_COMPARISON_NONEMPTY",
    "unexpected-artifact": "SMOKE_FILE_SET",
    "wrong-byte-count": "SMOKE_FILE_BYTE_COUNT",
    "wrong-sha256": "SMOKE_FILE_SHA256",
    "symlink-artifact": "SMOKE_FILE_REGULAR",
}
_DIAGNOSTIC_MUTATIONS = {
    "diagnostic-fields": (
        b',"inventory_issues":[]',
        b"",
        "SMOKE_DIAGNOSTIC_FIELDS",
    ),
    "diagnostic-publishable": (
        b'"publishable":false',
        b'"publishable":true',
        "SMOKE_DIAGNOSTIC_PUBLISHABLE",
    ),
    "invocation-identity": (
        b'"argv_sha256":"',
        b'"argv_sha256":"0',
        "SMOKE_INVOCATION_IDENTITY",
    ),
    "environment-identity": (
        b'"LANG":"C.UTF-8"',
        b'"LANG":"broken"',
        "SMOKE_ENVIRONMENT_IDENTITY",
    ),
    "output-identity": (
        b'"decoded_text":"smoke-ok\\n"',
        b'"decoded_text":"tampered\\n"',
        "SMOKE_OUTPUT_IDENTITY",
    ),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Parse one tool-local command; argparse owns usage exit 2."""

    parser = _create_parser()
    arguments = parser.parse_args(argv)
    handler = _HANDLERS.get(arguments.command)
    if handler is None:
        parser.error("a subcommand is required")
    try:
        return handler(arguments)
    except SmokeFailure as caught_error:
        print(f"{caught_error.rule_id}: {caught_error}", file=sys.stderr)
        return 1


def _run_command(arguments: argparse.Namespace) -> int:
    run_smoke(arguments.repository_root, arguments.envelope, arguments.diagnostic)
    receipt = verify_smoke(arguments.repository_root, arguments.envelope, arguments.diagnostic)
    print(f"diagnostic={arguments.diagnostic}")
    print(f"compared_files={receipt.compared_file_count}")
    print("publishable=false")
    return 0


def _verify_command(arguments: argparse.Namespace) -> int:
    receipt = verify_smoke(arguments.repository_root, arguments.envelope, arguments.diagnostic)
    print(f"compared_files={receipt.compared_file_count}")
    print(f"stdout_bytes={receipt.stdout_byte_count}")
    print(f"stderr_bytes={receipt.stderr_byte_count}")
    print("publishable=false")
    return 0


def _selftest_command(arguments: argparse.Namespace) -> int:
    fixture_root: Path = arguments.fixture_root
    if arguments.case is not None:
        return _run_selftest_case(fixture_root, arguments.case)
    fired: set[str] = set()
    for fixture_name in ("positive", "literal-argv"):
        _expect_subprocess_case(fixture_root, fixture_name, None)
        print(f"control={fixture_name}:passed")
    for fixture_name, expected_rule in sorted(_PARSE_NEGATIVES.items()):
        _expect_subprocess_case(fixture_root, fixture_name, expected_rule)
        fired.add(expected_rule)
        print(f"mutation={fixture_name}:{expected_rule}")
        print(f"observed_exit={fixture_name}:1")
    for fixture_name, expected_rule in sorted(_RUNTIME_NEGATIVES.items()):
        _expect_subprocess_case(fixture_root, fixture_name, expected_rule)
        fired.add(expected_rule)
        print(f"mutation={fixture_name}:{expected_rule}")
        print(f"observed_exit={fixture_name}:1")
    for fixture_name, mutation in sorted(_DIAGNOSTIC_MUTATIONS.items()):
        _expect_subprocess_case(fixture_root, fixture_name, mutation[2])
        fired.add(mutation[2])
        print(f"mutation={fixture_name}:{mutation[2]}")
        print(f"observed_exit={fixture_name}:1")
    missing = sorted(ALL_RULE_IDS - fired)
    if missing:
        raise SmokeFailure(
            "SMOKE_DIAGNOSTIC_FIELDS",
            f"selftest did not fire every exported rule: {missing}",
        )
    print(f"rules_fired={len(fired)}")
    print("publishable=false")
    return 0


def _run_selftest_case(fixture_root: Path, case_name: str) -> int:
    if case_name in {"positive", "literal-argv"}:
        _execute_fixture(fixture_root / case_name / "envelope.json")
        print(f"control={case_name}:passed")
        return 0
    if case_name in _PARSE_NEGATIVES:
        load_envelope(fixture_root / case_name / "envelope.json")
        print(f"mutation_case={case_name}:unexpected_pass")
        return 0
    if case_name in _RUNTIME_NEGATIVES:
        _execute_fixture(fixture_root / case_name / "envelope.json")
        print(f"mutation_case={case_name}:unexpected_pass")
        return 0
    mutation = _DIAGNOSTIC_MUTATIONS.get(case_name)
    if mutation is not None:
        _execute_diagnostic_mutation(
            fixture_root / "positive" / "envelope.json",
            mutation,
        )
        print(f"mutation_case={case_name}:unexpected_pass")
        return 0
    raise SmokeFailure("SMOKE_DIAGNOSTIC_FIELDS", f"unknown selftest case: {case_name}")


def _execute_fixture(envelope_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="kamerton-smoke-selftest-") as temporary:
        repository_root = Path(temporary)
        (repository_root / "work").mkdir()
        copied_envelope = repository_root / "envelope.json"
        copied_envelope.write_bytes(envelope_path.read_bytes())
        diagnostic = repository_root / "diagnostic.json"
        run_smoke(repository_root, copied_envelope, diagnostic)
        verify_smoke(repository_root, copied_envelope, diagnostic)


def _execute_diagnostic_mutation(
    envelope_path: Path,
    mutation: tuple[bytes, bytes, str],
) -> None:
    before, after, expected_rule = mutation
    with tempfile.TemporaryDirectory(prefix="kamerton-smoke-diagnostic-") as temporary:
        repository_root = Path(temporary)
        (repository_root / "work").mkdir()
        copied_envelope = repository_root / "envelope.json"
        copied_envelope.write_bytes(envelope_path.read_bytes())
        diagnostic = repository_root / "diagnostic.json"
        run_smoke(repository_root, copied_envelope, diagnostic)
        serialized = diagnostic.read_bytes()
        if serialized.count(before) != 1:
            raise SmokeFailure(expected_rule, "diagnostic mutation target was not unique")
        diagnostic.write_bytes(serialized.replace(before, after, 1))
        verify_smoke(repository_root, copied_envelope, diagnostic)


def _expect_subprocess_case(
    fixture_root: Path,
    case_name: str,
    expected_rule: str | None,
) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_smoke",
            "selftest",
            "--fixture-root",
            str(fixture_root),
            "--case",
            case_name,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    expected_exit = 0 if expected_rule is None else 1
    if completed.returncode != expected_exit:
        raise SmokeFailure(
            expected_rule or "SMOKE_DIAGNOSTIC_FIELDS",
            f"case {case_name} exited {completed.returncode}, expected {expected_exit}",
        )
    if expected_rule is None:
        expected_stdout = f"control={case_name}:passed\n"
        if completed.stdout != expected_stdout or completed.stderr:
            raise SmokeFailure(
                "SMOKE_DIAGNOSTIC_FIELDS",
                f"control {case_name} emitted an unexpected receipt",
            )
        return
    error_lines = completed.stderr.splitlines()
    if (
        len(error_lines) != 1
        or not error_lines[0].startswith(f"{expected_rule}:")
        or completed.stdout
    ):
        raise SmokeFailure(
            expected_rule,
            f"case {case_name} did not report only {expected_rule}",
        )


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    run_parser = commands.add_parser("run", help="run one direct child and verify its diagnostic")
    _add_run_paths(run_parser)
    verify_parser = commands.add_parser(
        "verify", help="independently verify retained diagnostic bytes"
    )
    _add_run_paths(verify_parser)
    selftest_parser = commands.add_parser(
        "selftest", help="execute controls and every firing mutation"
    )
    selftest_parser.add_argument("--fixture-root", type=Path, required=True)
    selftest_parser.add_argument("--case")
    return parser


def _add_run_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--envelope", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)


_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "run": _run_command,
    "verify": _verify_command,
    "selftest": _selftest_command,
}

__all__ = ["ALL_RULE_IDS", "CLI_HANDLER_NAMES", "main"]
