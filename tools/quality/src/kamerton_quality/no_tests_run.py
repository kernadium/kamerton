"""A test command that collects or runs no tests has not passed.

Each test runner reports "nothing to run" differently: pytest exits 5, while `dotnet test`,
cargo, CTest, Julia and a Make loop over test files can all exit 0 after running nothing,
for example when a project or a test name no longer exists. The recognisers below read the
runner's own summary lines from the command's saved standard output.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

NO_TESTS_EXIT = 5
_PYTEST_NO_TESTS_EXIT = 5
_TRUNCATION_MARK = "[command log bound reached"
_TRUNCATED = "the retained stdout was truncated; test execution could not be verified"

# The one-line summary of the default logger, and the multi-line one of a normal-verbosity
# logger, which a launched `dotnet test` uses to print per-test times.
_DOTNET_SUMMARY = re.compile(
    r"(?:Passed|Failed)!\s+-\s+Failed:\s*(\d+),\s*Passed:\s*(\d+),"
    r"\s*Skipped:\s*\d+,\s*Total:\s*\d+"
)
_DOTNET_NORMAL = re.compile(
    r"^Test Run (?:Successful|Failed)\.\r?\n[ \t]*Total tests:[ \t]*\d+"
    r"((?:\r?\n[ \t]*(?:Passed|Failed|Skipped):[ \t]*\d+)*)",
    re.MULTILINE,
)
_CARGO_RESULT = re.compile(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;")
_CTEST_SUMMARY = re.compile(r"tests passed, \d+ tests failed out of (\d+)")
_CTEST_NOT_RUN_HEADER = "The following tests did not run:"
_CTEST_NOT_RUN_LINE = re.compile(r"^[ \t]+\d+\s+-\s+.+\(([^()]+)\)\s*$")
_JULIA_SUMMARY_HEADER = "Test Summary:"
_MOJO_FILE_MARK = "==> "


def _dotnet(output: str) -> str | None:
    compact = _DOTNET_SUMMARY.findall(output)
    normal = _DOTNET_NORMAL.findall(output)
    if not compact and not normal:
        return "`dotnet test` printed no test summary (no test project or no test discovered)"
    executed = sum(int(failed) + int(passed) for failed, passed in compact)
    executed += sum(
        int(count) for block in normal for count in re.findall(r"(?:Passed|Failed):\s*(\d+)", block)
    )
    return None if executed else "`dotnet test` reported zero passed or failed tests"


def _cargo(output: str) -> str | None:
    counts = [tuple(map(int, row)) for row in _CARGO_RESULT.findall(output)]
    if not counts:
        return "`cargo test` printed no `test result:` line (its summary format may have changed)"
    if sum(passed + failed for passed, failed, _ignored in counts):
        return None
    ignored = sum(ignored for _passed, _failed, ignored in counts)
    return f"`cargo test` ran 0 tests (0 passed, 0 failed, {ignored} ignored)"


def _ctest_skipped_count(output: str) -> int:
    skipped = 0
    for section in output.split(_CTEST_NOT_RUN_HEADER)[1:]:
        for line in section.splitlines()[1:]:
            match = _CTEST_NOT_RUN_LINE.match(line)
            if match is None:
                break
            if match.group(1) == "Skipped":
                skipped += 1
    return skipped


def _ctest(output: str) -> str | None:
    if "No tests were found" in output:
        return "CTest found no tests"
    total = sum(int(count) for count in _CTEST_SUMMARY.findall(output))
    if not total:
        return "CTest ran 0 tests"
    skipped = _ctest_skipped_count(output)
    if total - skipped <= 0:
        return f"CTest ran 0 tests ({skipped} skipped)"
    return None


def _julia(output: str) -> str | None:
    if _JULIA_SUMMARY_HEADER not in output:
        return "Julia printed no `Test Summary:` (no top-level @testset ran)"
    return (
        None
        if any(_julia_executed(block) for block in output.split(_JULIA_SUMMARY_HEADER)[1:])
        else "Julia's `Test Summary:` counts no passed, failed or errored assertions"
    )


def _julia_executed(block: str) -> bool:
    """The Julia summary right-aligns values under labels and leaves zero counts blank."""
    header_line, _, rest = block.partition("\n")
    first_row = rest.partition("\n")[0]
    if "|" not in header_line or "|" not in first_row:
        return False
    header = header_line.partition("|")[2]
    values = first_row.partition("|")[2]
    start = 0
    for column in re.finditer(r"\S+", header):
        value = values[start : column.end()].strip()
        if column.group() in {"Pass", "Fail", "Error"} and value.isdigit() and int(value) > 0:
            return True
        start = column.end()
    return False


def _mojo(output: str) -> str | None:
    if any(line.startswith(_MOJO_FILE_MARK) for line in output.splitlines()):
        return None
    return "the Mojo test target ran no test file (no `==> <file>` line)"


def judges(argv: Sequence[str]) -> bool:
    """Whether a test row of this command line is checked for an empty run: pytest (its exit
    status 5), cargo, dotnet, ctest, julia and the Mojo test target (their output)."""
    return "pytest" in argv or _runner(argv) is not None


def _runner(argv: Sequence[str]) -> Callable[[str], str | None] | None:
    """The recogniser for this command line, or None when the runner reports its own failure."""
    tokens = list(argv)
    after = {
        "cargo": tokens[tokens.index("cargo") + 1 :] if "cargo" in tokens else [],
        "dotnet": tokens[tokens.index("dotnet") + 1 :] if "dotnet" in tokens else [],
    }
    if "test" in after["cargo"] and "--doc" not in tokens and "--no-run" not in tokens:
        return _cargo
    if "test" in after["dotnet"][:1]:
        return _dotnet
    if "ctest" in tokens:
        return _ctest
    if "julia" in tokens and any(token.endswith(".jl") for token in tokens):
        return _julia
    if "make" in tokens and any(token.startswith("test-mojo") for token in tokens):
        return _mojo
    return None


def no_tests_reason(argv: Sequence[str], exit_code: int, output: str) -> str | None:
    """Why this finished test command ran nothing, or None when it ran something or is unknown."""
    if "pytest" in argv and exit_code == _PYTEST_NO_TESTS_EXIT:
        return "pytest collected no tests (exit status 5)"
    if exit_code != 0:
        return None
    recogniser = _runner(argv)
    if recogniser is not None and _TRUNCATION_MARK in output:
        return _TRUNCATED
    return None if recogniser is None else recogniser(output)


def judged_exit(gate: str, argv: Sequence[str], exit_code: int, log_stem: Path) -> int:
    """The exit status to record: NO_TESTS_EXIT, with a message, when a test gate ran no tests."""
    if gate != "test":
        return exit_code
    log = log_stem.with_name(f"{log_stem.name}.stdout.log")
    try:
        output = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return exit_code
    reason = no_tests_reason(argv, exit_code, output)
    if reason is None:
        return exit_code
    verdict = "did not verify test execution" if reason == _TRUNCATED else "ran no tests"
    print(f"{log_stem.name} {verdict}: {reason}.", file=sys.stderr)
    return NO_TESTS_EXIT
