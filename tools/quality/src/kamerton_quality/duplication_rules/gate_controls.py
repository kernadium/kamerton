"""The duplicate-code gate's registered control and its four adjacent mutations.

Each runs the real gate, with its pinned scanners, on a small fixture repository whose base commit
holds two Python packages and no copy. In the control's current commit both packages share an
import block of more than 75 tokens, a function recorded as a permanent exception, whose two
copies then moved to new folders inside their packages, and a function recorded as debt. The
ordinary gate must pass, report the recorded exception and the recorded debt, and drop both
import-block occurrences. Each mutation changes one thing beside the control, and the gate must
report it:

- DUPLICATION_COPIED_CODE: a copied function directly after the shared import block;
- DUPLICATION_EXCEPTION_NEW_PACKAGE: the recorded function copied into a third package;
- DUPLICATION_EXCEPTION_EDITED: both recorded copies edited the same way;
- DUPLICATION_DEBT_BEFORE_PUSH: the control's own tree checked before the push, where the
  recorded debt fails and only the exception passes.

The fixture sources live in tools/quality/tests/duplication/fixtures.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kamerton_build import shared_tools

from .. import duplication
from ..coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
    stage_test_git_executable,
)
from .duplication_reports import EXCEPTIONS_PATH, MIN_OCCURRENCES, CloneSite, fingerprint
from .duplication_tools import TOOLS_ROOT
from .recorded_exceptions import DEBT_SECTION, SECTION, TABLE_COLUMNS

CHECKER_ID = "duplication"
CONTROL_ID = "DUPLICATION_CONTROL"
_FIXTURES = Path("tools/quality/tests/duplication/fixtures")
_LOCKS = Path("requirements/duplication-tools")
_PACKAGES = ("first", "second")
_EDIT = ("len(values), 6)", "len(values), 8)")
_IDENTITY = ("user.name=Duplicate-code control", "user.email=control@example.invalid")


@dataclass(frozen=True, slots=True)
class _Fixture:
    """A fixture repository, the checkout that supplies its tools and sources, and its base."""

    checkout: Path
    root: Path
    git: str
    base: str
    recorded: str
    debt: str


def _module(package: str, name: str) -> str:
    return f"src/python/{package}/src/{package}_package/{name}"


def _write(root: Path, relative: str, text: str) -> None:
    (root / relative).parent.mkdir(parents=True, exist_ok=True)
    (root / relative).write_text(text, encoding="utf-8")


def _source(checkout: Path, name: str) -> str:
    return (checkout / _FIXTURES / name).read_text(encoding="utf-8")


def _git(root: Path, git: str, *arguments: str) -> str:
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    result = subprocess.run(
        (git, "-C", str(root), "-c", _IDENTITY[0], "-c", _IDENTITY[1], *arguments),
        capture_output=True,
        check=True,
        env=environment,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


def _commit(root: Path, git: str, message: str) -> None:
    _git(root, git, "add", "--all")
    _git(root, git, "commit", "--allow-empty", "-qm", message)


def _table(heading: str, text: str, reason: str) -> tuple[str, ...]:
    """One recorded row for a function copied once into each package."""
    packages = ", ".join(f"`src/python/{package}`" for package in _PACKAGES)
    return (
        heading,
        "",
        "| " + " | ".join(TABLE_COLUMNS) + " |",
        "| " + " | ".join("---" for _column in TABLE_COLUMNS) + " |",
        f"| python | `{text}` | {packages} | {reason} |",
        "",
    )


def _record(root: Path, recorded: str, debt: str) -> None:
    """The fixture's record: one approved exception and one function owed as debt."""
    lines = (
        "# Copy checker exceptions",
        "",
        *_table(SECTION, recorded, "approved for this control"),
        *_table(DEBT_SECTION, debt, "owed before the push in this control"),
    )
    _write(root, EXCEPTIONS_PATH, "\n".join(lines))


def _identity(root: Path, name: str, source: str) -> str:
    """The duplicated-text identity of a whole fixture file copied into each package."""
    whole = CloneSite(_module(_PACKAGES[0], name), 1, len(source.splitlines()))
    return fingerprint(root, "python", whole)


def _repository(checkout: Path, root: Path) -> str:
    """An empty fixture repository that finds git and the pinned scanners as the checkout does."""
    git = selected_test_executable(checkout, "git")
    root.mkdir(parents=True)
    _git(root, git, "init", "-q", "-b", "control")
    stage_test_git_executable(root, {"PATH": str(Path(git).parent)})
    with (root / ".git/info/exclude").open("a", encoding="utf-8") as exclude:
        exclude.write("/build/\n")  # The gate's own reports are never committed source.
    shutil.copytree(checkout / _LOCKS, root / _LOCKS)
    shared_tools.link(root, TOOLS_ROOT, (checkout / TOOLS_ROOT).readlink())
    return git


def _build(checkout: Path, root: Path) -> _Fixture:
    git = _repository(checkout, root)
    for package in _PACKAGES:
        _write(root, _module(package, "own/marker.py"), f"def {package}():\n    return 1\n")
    _commit(root, git, "two packages without a copy")
    base = _git(root, git, "rev-parse", "HEAD")
    imports = _source(checkout, "shared-imports.py.txt")
    recorded = _source(checkout, "recorded-function.py.txt")
    owed = _source(checkout, "debt-function.py.txt")
    for package in _PACKAGES:
        _write(root, _module(package, "imports.py"), imports)
        _write(root, _module(package, "calculation.py"), recorded)
        _write(root, _module(package, "histogram.py"), owed)
    text = _identity(root, "calculation.py", recorded)
    debt = _identity(root, "histogram.py", owed)
    _record(root, text, debt)
    _commit(root, git, "one copy of each function in each package, recorded")
    for package in _PACKAGES:
        (root / _module(package, "moved")).mkdir()
        _git(root, git, "mv", _module(package, "calculation.py"), _module(package, "moved/"))
    _commit(root, git, "the recorded copies move within their packages")
    return _Fixture(checkout, root, git, base, text, debt)


@contextmanager
def _quiet(log: Path) -> Iterator[None]:
    """Send this process's and the scanners' output to a log, so a probe's stderr stays exact."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    try:
        with log.open("ab") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                yield
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
    finally:
        os.close(saved[0])
        os.close(saved[1])


def _gate(fixture: _Fixture, *, pre_push: bool = False) -> tuple[int, Mapping[str, Any]]:
    log = fixture.root.parent / "gate-output.log"
    mode = ("--pre-push",) if pre_push else ("--comparison-ref", fixture.base)
    with _quiet(log):
        status = duplication.main(
            ["--repository-root", str(fixture.root), *mode, "--min-tokens", "75"]
        )
    reports = list((fixture.root / "build/quality/duplication-reports").glob("scan-*/summary.json"))
    if len(reports) != 1:
        tail = log.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise ValueError(f"duplicate-code fixture wrote {len(reports)} reports, not one: {tail}")
    summary: Mapping[str, Any] = json.loads(reports[0].read_text(encoding="utf-8"))
    return status, summary


def run_control(repository_root: Path) -> str:
    """The import block, the moved exception and the recorded debt pass; none is vacuous."""
    with tempfile.TemporaryDirectory(prefix="kamerton-duplication-control-") as temporary:
        fixture = _build(repository_root.resolve(), Path(temporary) / "repository")
        status, summary = _gate(fixture)
    scans = summary["current"]["scans"]
    imports = sum(int(scan.get("import_block_occurrences", 0)) for scan in scans)
    recorded = [row["fingerprint"] for row in summary["recorded_exceptions"]]
    owed = [row["fingerprint"] for row in summary["recorded_debt"]]
    if (
        status
        or summary["findings"]
        or (recorded, owed) != ([fixture.recorded], [fixture.debt])
        or imports < MIN_OCCURRENCES
    ):
        raise ValueError(
            f"duplicate-code clean control failed: exit {status}, findings "
            f"{summary['findings'][:1]}, recorded {recorded}, debt {owed}, "
            f"import-block occurrences {imports}"
        )
    return CONTROL_ID


def _copy_code(fixture: _Fixture) -> None:
    code = _source(fixture.checkout, "copied-function.py.txt")
    for package in _PACKAGES:
        path = fixture.root / _module(package, "imports.py")
        path.write_text(path.read_text(encoding="utf-8") + "\n\n" + code, encoding="utf-8")


def _copy_to_new_package(fixture: _Fixture) -> None:
    text = _source(fixture.checkout, "recorded-function.py.txt")
    _write(fixture.root, _module("third", "calculation.py"), text)


def _edit_recorded(fixture: _Fixture) -> None:
    for package in _PACKAGES:
        path = fixture.root / _module(package, "moved/calculation.py")
        text = path.read_text(encoding="utf-8")
        if _EDIT[0] not in text:
            raise ValueError("the recorded fixture function lost the line its edit changes")
        path.write_text(text.replace(*_EDIT), encoding="utf-8")


def _unchanged(_fixture: _Fixture) -> None:
    """The control's own tree: only the check before the push differs."""


Reported = Callable[[set[str], _Fixture, list[str]], bool]
# Each mutation's change, the report it needs (found IDs, the fixture, matched exception rows)
# and whether the gate checks the whole snapshot before the push.
_MUTATIONS: Mapping[str, tuple[Callable[[_Fixture], None], Reported, bool]] = {
    "DUPLICATION_COPIED_CODE": (
        _copy_code,
        lambda found, fixture, matched: (
            bool(found) and fixture.recorded not in found and matched == [fixture.recorded]
        ),
        False,
    ),
    "DUPLICATION_EXCEPTION_NEW_PACKAGE": (
        _copy_to_new_package,
        lambda found, fixture, matched: fixture.recorded in found and not matched,
        False,
    ),
    "DUPLICATION_EXCEPTION_EDITED": (
        _edit_recorded,
        lambda found, fixture, matched: (
            bool(found) and fixture.recorded not in found and not matched
        ),
        False,
    ),
    "DUPLICATION_DEBT_BEFORE_PUSH": (
        _unchanged,
        lambda found, fixture, matched: found == {fixture.debt} and matched == [fixture.recorded],
        True,
    ),
}
MUTATION_IDS = frozenset(_MUTATIONS)


def run_mutation(repository_root: Path, mutation_id: str, fixture_root: Path) -> str:
    """Build the control beside one change; return the mutation ID only if the gate reports it."""
    if mutation_id not in _MUTATIONS:
        return "NOT_REJECTED"
    change, reported, pre_push = _MUTATIONS[mutation_id]
    fixture = _build(repository_root.resolve(), fixture_root.resolve() / "repository")
    change(fixture)
    _commit(fixture.root, fixture.git, mutation_id)
    status, summary = _gate(fixture, pre_push=pre_push)
    found = {finding.split()[1].rstrip(":") for finding in summary["findings"]}
    matched = [row["fingerprint"] for row in summary["recorded_exceptions"]]
    rejected = status == 1 and reported(found, fixture, matched)
    return mutation_id if rejected else "NOT_REJECTED"
