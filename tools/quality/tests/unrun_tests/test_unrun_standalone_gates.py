"""Standalone CPU test-row tracing in unrun_tests (Make ifeq reachability and planted removals)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality import unrun_tests

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

_DUAL_MODE_MAKEFILE = """\
MOJO_STANDALONE_CPU ?= 0
.PHONY: test-native-process test-mojo-cpu-only-gates
test-native-process:
\tmojo build src/mojo/tests/ordinary_tests.mojo -o build/ordinary_tests
ifeq ($(MOJO_STANDALONE_CPU),1)
\tmojo build src/mojo/tests/standalone_only_tests.mojo -o build/standalone_only_tests
endif
test-mojo-cpu-only-gates:
\t$(MAKE) -f src/mojo/Makefile MOJO_STANDALONE_CPU=1 test-native-process
"""


def _build_dual_mode_repo(
    tmp_path: Path,
    *,
    standalone_gates: dict[str, list[list[str]]] | None,
    include_orphan: bool = False,
) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    files: dict[str, str] = {
        "src/mojo/Makefile": _DUAL_MODE_MAKEFILE,
        "src/mojo/tests/ordinary_tests.mojo": "def main():\n    pass\n",
        "src/mojo/tests/standalone_only_tests.mojo": "def main():\n    pass\n",
    }
    if include_orphan:
        files["src/mojo/tests/orphan_tests.mojo"] = "def main():\n    pass\n"
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    component: dict[str, Any] = {
        "component_id": "mojo",
        "gates": {
            "build": [],
            "test": [["make", "-f", "src/mojo/Makefile", "test-native-process"]],
        },
    }
    if standalone_gates is not None:
        component["development"] = {"standalone_cpu_gates": standalone_gates}
    (root / "spec").mkdir(exist_ok=True)
    (root / "spec/quality-gates.json").write_text(
        json.dumps({"components": [component]}), encoding="utf-8"
    )
    (root / unrun_tests.EXCEPTIONS_PATH).write_text(
        json.dumps({"schema": "unrun-test-exceptions-v1", "exceptions": []}), encoding="utf-8"
    )
    git_bin = str(fixture_executable("git"))
    subprocess.run([git_bin, "init", "-q"], cwd=root, check=True)
    subprocess.run([git_bin, "add", "."], cwd=root, check=True)
    stage_fixture_git(root)
    return root


def _empty_pytest(_root: Path, _command: Sequence[str]) -> set[str]:
    return set()


@pytest.mark.parametrize(
    ("standalone_gates", "include_orphan", "expected_findings"),
    [
        pytest.param(
            {"test": [["make", "-f", "src/mojo/Makefile", "test-mojo-cpu-only-gates"]]},
            False,
            [],
            id="standalone-only-file-reached-by-standalone-test-row",
        ),
        pytest.param(
            {"test": [["make", "-f", "src/mojo/Makefile", "test-mojo-cpu-only-gates"]]},
            True,
            ["UNRUN_TEST_FILE src/mojo/tests/orphan_tests.mojo"],
            id="unreached-orphan-file-still-reported",
        ),
        pytest.param(
            None,
            False,
            ["UNRUN_TEST_FILE src/mojo/tests/standalone_only_tests.mojo"],
            id="removing-standalone-test-row-reports-file-unrun",
        ),
        pytest.param(
            {"build": [["make", "-f", "src/mojo/Makefile", "test-mojo-cpu-only-gates"]]},
            False,
            ["UNRUN_TEST_FILE src/mojo/tests/standalone_only_tests.mojo"],
            id="moving-standalone-row-to-build-reports-file-unrun",
        ),
    ],
)
def test_should_trace_only_standalone_test_rows_when_dual_mode_make_ifeq_runs(
    tmp_path: Path,
    standalone_gates: dict[str, list[list[str]]] | None,
    include_orphan: bool,
    expected_findings: list[str],
) -> None:
    # Given: a dual-mode Make fixture with an ordinary test row and a Make ifeq standalone branch.
    root = _build_dual_mode_repo(
        tmp_path, standalone_gates=standalone_gates, include_orphan=include_orphan
    )
    # When: unrun_tests traces registered ordinary and standalone test rows.
    findings = unrun_tests.find_findings(root, _empty_pytest)
    # Then: standalone-only files pass only when reached by a standalone test row.
    assert findings == expected_findings
