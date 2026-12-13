"""GNU make dry-run target tracing and fail-closed refusal controls for unrun_tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.gate_registry import RegistryError
from kamerton_quality.unrun_tests import unrun_mojo
from kamerton_quality.unrun_tests.make_targets import build_target_runs_file, trace_make_targets

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _write_makefile(root: Path, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_should_trace_evaluated_and_recursive_targets_when_make_runs_dry(
    tmp_path: Path,
) -> None:
    # Given: a Makefile using include, recursive `=` with filter-out, ifeq, a side-effecting
    # recipe containing $(MAKE), a static for-loop $(MAKE), and an unfiltered pytest call.
    _write_makefile(
        tmp_path,
        "sub/gates.mk",
        """\
LOAD_PWN := $(shell touch load_pwned)
ALL_TESTS = tests/kept_tests.mojo tests/dropped_tests.mojo
ACTIVE_TESTS = $(filter-out tests/dropped_tests.mojo,$(ALL_TESTS))
USE_EXTRA ?= no
ifeq ($(USE_EXTRA),yes)
EXTRA_TEST := tests/cond_taken_tests.mojo
else
EXTRA_TEST := tests/cond_untaken_tests.mojo
endif
test-entry:
\t@touch pwned && $(MAKE) --no-print-directory -f sub/Makefile -j 1 test-a
\t@for t in test-b; do \\
\t\t$(MAKE) --no-print-directory -f sub/Makefile -j 1 "$$t"; \\
\tdone
test-a:
\t@FLAG=1 $(MAKE) --no-print-directory -f sub/Makefile test-leaf
test-leaf:
\t@echo $(ACTIVE_TESTS) $(EXTRA_TEST)
test-b:
\t@python -m pytest -q -p no:cacheprovider tests/test_via_make.py
\t@python -m pytest -k filtered tests/test_filtered_out.py
unreached:
\t@echo tests/unreached_tests.mojo
""",
    )
    _write_makefile(tmp_path, "sub/Makefile", "include sub/gates.mk\n")
    # When: trace_make_targets inspects test-entry using top-level flags and a variable override.
    result = trace_make_targets(
        tmp_path,
        [["make", "--file=sub/Makefile", "-j", "1", "USE_EXTRA=yes", "test-entry"]],
    )
    # Then: active evaluated and recursively invoked targets are traced, neither load-time
    # $(shell) nor recipe side effects execute, and filtered, untaken, or unreached targets drop.
    assert not (tmp_path / "load_pwned").exists()
    assert not (tmp_path / "pwned").exists()
    assert "tests/kept_tests.mojo" in result.text
    assert "tests/cond_taken_tests.mojo" in result.text
    assert "tests/dropped_tests.mojo" not in result.text
    assert "tests/cond_untaken_tests.mojo" not in result.text
    assert "tests/unreached_tests.mojo" not in result.text
    assert result.pytest_files == frozenset({"tests/test_via_make.py"})


def test_should_trace_redirected_and_backgrounded_recursive_make_when_overrides_are_static(
    tmp_path: Path,
) -> None:
    # Given: a Makefile whose backgrounded recursive $(MAKE) passes static variable overrides
    # and shell output redirections inside a for-loop.
    _write_makefile(
        tmp_path,
        "sub/Makefile",
        """\
all:
\t@bash -u -c ' \\
\t\tlog_dir="$$(mktemp -d)"; \\
\t\tfor target in heavy light; do \\
\t\t\t"$(MAKE)" --no-print-directory -f sub/Makefile -j 1 \\
\t\t\t\tMOJO_BUILD_JOBS=1 MOJO_TEST_JOBS=2 "$$target" \\
\t\t\t\t>"$$log_dir/$$target.log" 2>&1 & \\
\t\t\tpid_last=$$!; \\
\t\tdone; \\
\t\twait'
heavy:
\t@echo tests/heavy_tests.mojo
light:
\t@echo tests/light_tests.mojo
""",
    )
    # When: trace_make_targets traces the backgrounded recursive $(MAKE) loop.
    result = trace_make_targets(tmp_path, [["make", "-f", "sub/Makefile", "all"]])
    # Then: both static targets are traced cleanly without treating redirections as targets.
    assert "tests/heavy_tests.mojo" in result.text
    assert "tests/light_tests.mojo" in result.text


@pytest.mark.parametrize(
    ("makefile_body", "command_tail", "match"),
    [
        pytest.param(
            "$(error broken_makefile)\n",
            ["-f", "sub/Makefile", "all"],
            "target inspection failed",
            id="error",
        ),
        pytest.param(
            "other:\n\t@true\n",
            ["-f", "sub/Makefile", "missing"],
            "No rule to make target",
            id="missing-primary-goal",
        ),
        pytest.param(
            "other:\n\t@true\n",
            ["-f", "sub/Makefile", "other", "missing"],
            "No rule to make target",
            id="missing-second-goal",
        ),
        pytest.param(
            "all:\n\t@$(MAKE) -f sub/Makefile ghost\n",
            ["-f", "sub/Makefile", "all"],
            "No rule to make target",
            id="missing-recursive",
        ),
        pytest.param(
            "all:\n\t@$(MAKE) -f sub/Other.mk child\n",
            ["-f", "sub/Makefile", "all"],
            "targets another makefile",
            id="different-makefile",
        ),
        pytest.param(
            "all:\n\t@$(MAKE) --file=sub/Other.mk child\n",
            ["-f", "sub/Makefile", "all"],
            "targets another makefile",
            id="different-makefile-eq",
        ),
        pytest.param(
            "all:\n\t@$(MAKE) -C sub child\n",
            ["-f", "sub/Makefile", "all"],
            "changes directory",
            id="change-directory",
        ),
        pytest.param(
            "all:\n\t@true\n",
            ["-C", "sub", "-f", "Makefile", "all"],
            "changes directory",
            id="top-level-change-directory",
        ),
        pytest.param(
            "all:\n\t@$(MAKE) -f sub/Makefile $$DYNAMIC_TARGET\n",
            ["-f", "sub/Makefile", "all"],
            "dynamic make target",
            id="dynamic-target",
        ),
        pytest.param(
            'all:\n\t@for t in $$(echo child); do $(MAKE) -f sub/Makefile "$$t"; done\n',
            ["-f", "sub/Makefile", "all"],
            "dynamic for-loop target list",
            id="dynamic-for-loop",
        ),
        pytest.param(
            'all:\n\t@for t in "unterminated; do $(MAKE) -f sub/Makefile "$$t"; done\n',
            ["-f", "sub/Makefile", "all"],
            "cannot parse for-loop target list",
            id="unparseable-for-loop",
        ),
        pytest.param(
            'all:\n\t@python -m pytest "unterminated\n',
            ["-f", "sub/Makefile", "all"],
            "cannot parse pytest invocation",
            id="unparseable-pytest",
        ),
        pytest.param(
            "all:\n\t@$(MAKE) -f sub/Makefile\n",
            ["-f", "sub/Makefile", "all"],
            "without explicit targets",
            id="no-recursive-target",
        ),
        pytest.param(
            'all:\n\t@$(MAKE) -f sub/Makefile MOJO_TEST_JOBS="$$sub_test" child\nchild:\n\t@true\n',
            ["-f", "sub/Makefile", "all"],
            "dynamic make variable override",
            id="dynamic-override",
        ),
    ],
)
def test_should_fail_closed_when_makefile_or_recursive_call_is_untraceable(
    tmp_path: Path, makefile_body: str, command_tail: list[str], match: str
) -> None:
    # Given: a Makefile or invocation containing a failing evaluation or untraceable command.
    _write_makefile(tmp_path, "sub/Makefile", makefile_body)
    # When: trace_make_targets inspects the registered command.
    # Then: it raises RegistryError naming the exact refusal reason instead of guessing.
    with pytest.raises(RegistryError, match=match):
        trace_make_targets(tmp_path, [["make", *command_tail]])


def test_should_fail_closed_when_make_dry_run_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a valid Makefile whose GNU make dry-run subprocess exceeds the timeout.
    _write_makefile(tmp_path, "sub/Makefile", "all:\n\t@true\n")

    def _raise_timeout(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd=["make"], timeout=30.0)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    # When: trace_make_targets runs dry-run inspection.
    # Then: it raises RegistryError naming the timeout and makefile path.
    with pytest.raises(RegistryError, match="timed out for sub/Makefile"):
        trace_make_targets(tmp_path, [["make", "-f", "sub/Makefile", "all"]])


def test_should_reach_every_live_repository_mojo_test_file_when_quality_gates_are_traced() -> None:
    # Given: the live repository tracked files, registered test rows, and exceptions list.
    listing = subprocess.run(
        [str(fixture_executable("git")), "-C", str(_REPOSITORY_ROOT), "ls-files", "-z"],
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    files = [name for name in listing.split("\0") if name and not name.startswith("vendor/")]
    gates_document = cast(
        dict[str, Any],
        json.loads((_REPOSITORY_ROOT / "spec/quality-gates.json").read_text(encoding="utf-8")),
    )
    commands = [
        list(command)
        for component in cast(list[dict[str, Any]], gates_document["components"])
        for command in component["gates"].get("test", [])
    ]
    exceptions_document = cast(
        dict[str, Any],
        json.loads(
            (_REPOSITORY_ROOT / "spec/unrun-test-exceptions.json").read_text(encoding="utf-8")
        ),
    )
    excepted_mojo = sorted(
        row["path"]
        for row in cast(list[dict[str, str]], exceptions_document["exceptions"])
        if row["path"].startswith("src/mojo/tests/")
    )
    # When: GNU make dry-run tracing runs over the live repository test and build commands.
    make_trace = trace_make_targets(_REPOSITORY_ROOT, commands)
    missing = unrun_mojo(_REPOSITORY_ROOT, files, make_trace)
    build_commands = [
        list(command)
        for component in cast(list[dict[str, Any]], gates_document["components"])
        for command in component["gates"].get("build", [])
    ]
    build_trace = trace_make_targets(_REPOSITORY_ROOT, build_commands)
    # Then: unrun Mojo test files match the exceptions list exactly, pytest files are traced,
    # and every build_target-backed exception is reached, compiled, and executed by build gates.
    assert missing == excepted_mojo
    assert "src/mojo/tests/calibrated/test_calibrated_comparisons.py" in make_trace.pytest_files
    for row in cast(list[dict[str, str]], exceptions_document["exceptions"]):
        if "build_target" in row:
            assert build_target_runs_file(build_trace, row["build_target"], row["path"]) is None
